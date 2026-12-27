"""Resume the installed deterministic res_multistep sampler, without forking it.

The original sampler rebuilds its numerical history from the original noise.
Cache only the expensive model evaluations, keyed by their exact tensor inputs.
The same positive-only H3 conditioning and weights are required for all calls.
"""
import hashlib
import json
from pathlib import Path
import pickle
import re
import shutil
import time

PAUSED = 75
PAUSE_REQUEST = ".h3-pause"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(*tensors):
    import torch
    result = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().contiguous().cpu()
        result.update(str((value.shape, value.dtype)).encode("ascii"))
        result.update(memoryview(value.reshape(-1).view(torch.uint8).numpy()))
    return result.hexdigest()


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def step_paths(out, key, step):
    if not re.fullmatch(r"[0-9a-f]{64}", key) or not 1 <= step <= 20:
        raise ValueError("Invalid sampling checkpoint")
    folder = out / ".h3-steps"
    if folder.is_symlink() or folder.resolve().parent != out.resolve():
        raise ValueError("Invalid sampling directory")
    base = folder / f"{key}-{step:02d}"
    return base.with_suffix(".pt"), base.with_suffix(".json")


def release_steps(out, key, steps):
    """Only remove our own ephemeral tensors after latent.pt is committed."""
    for i in range(1, steps + 1):
        for path in step_paths(out, key, i):
            for item in (path, path.with_name(path.name + ".tmp")):
                item.unlink(missing_ok=True)
    try:
        (out / ".h3-steps").rmdir()
    except OSError:
        pass


class StepState:
    def __init__(self, out, key, steps, resume=False, pause_after=0, first=None):
        self.out = Path(out)
        self.key = key
        self.steps = steps
        self.replaying = bool(key and resume)
        self.saving = bool(key)
        self.step = 0
        self.reused = 0
        self.prior_seconds = 0.0
        self.durations = []
        self.sparse = {}
        self.sparse_calls = 0
        self.layer_count = 0
        self.pause_after = pause_after
        self.first = first if key and steps == 4 and first else {}
        self.shared_first = False
        self.sparse_start = None

    def install(self, sampler, blocks):
        """Attach after Comfy has built the sampler. Only the model call is wrapped."""
        current = sampler.sampler_function
        if getattr(current, "__name__", "") != "sample_res_multistep":
            print("当前采样器不支持断点，继续正常采样。", flush=True)
            return
        self.layer_count = len(blocks)
        for i, layer in enumerate(blocks, 1):
            if i == 1 or i % 5 == 0 or i == self.layer_count:
                layer.register_forward_hook(self._hook(i))

        def run(model, *args, **kwargs):
            return current(_ModelProxy(model, self), *args, **kwargs)

        sampler.sampler_function = run

    def _hook(self, layer):
        def update(_mod, _inp, _out):
            self.progress(layer)
        return update

    def progress(self, layer):
        print(f"H3 block {self.step}/{self.steps} {layer}/{self.layer_count}", flush=True)

    def _load(self, tensor, input_hash):
        import torch
        data, info = step_paths(self.out, self.key, self.step)
        if not info.is_file() or not data.is_file() or info.is_symlink() or data.is_symlink():
            return None
        try:
            meta = json.loads(info.read_text(encoding="utf8"))
            if (meta["key"] != self.key or meta["step"] != self.step or meta["input"] != input_hash
                    or file_hash(data) != meta["sha256"]):
                return None
            cached = torch.load(data, map_location="cpu", weights_only=True)
            prediction = cached["prediction"]
            if not isinstance(prediction, torch.Tensor) or prediction.shape != tensor.shape:
                return None
            states = cached["sparse"]
            if not isinstance(states, dict):
                return None
            for idx, pair in states.items():
                if (not isinstance(idx, int) or not 0 <= idx < self.layer_count or len(pair) != 2
                        or any(not isinstance(t, torch.Tensor) or t.ndim != 2 for t in pair)):
                    return None
            seconds = float(meta.get("model_seconds", 0))
            if not 0 <= seconds < 10**8:
                return None
        except (OSError, RuntimeError, KeyError, ValueError, TypeError, EOFError, pickle.UnpicklingError):
            return None
        self.sparse = states
        self.prior_seconds += seconds
        return prediction.to(tensor.device)

    def _store(self, prediction, input_hash, model_seconds):
        import torch
        data, info = step_paths(self.out, self.key, self.step)
        data.parent.mkdir(exist_ok=True)
        if shutil.disk_usage(data.parent).free < 1024**3 + prediction.numel() * prediction.element_size():
            raise OSError("磁盘剩余不足，已保留之前的断点")
        tmp = data.with_name(data.name + ".tmp")
        sparse = {i: (k.detach().cpu(), v.detach().cpu()) for i, (k, v) in self.sparse.items()}
        payload = {"prediction": prediction.detach().cpu().contiguous(), "sparse": sparse}
        dense_key = None
        if self.step == 1 and self.first and not self.sparse_calls and not sparse:
            dense_key = self.first["key"]
            payload.update(dense_key=dense_key, input=input_hash)
        torch.save(payload, tmp)
        checksum = file_hash(tmp)
        tmp.replace(data)
        write_json(info, dict(key=self.key, step=self.step, input=input_hash, sha256=checksum, dense_key=dense_key,
                              model_seconds=round(model_seconds, 3)))

    def _borrow_first(self, x, sigma, input_hash):
        """Only the identical, fully dense first evaluation can cross profiles."""
        if not self.first.get("path") or self.step != 1:
            return None
        import torch
        # SOL must still be inactive for this exact sigma on the target job.
        if self.sparse_start is not None and not bool((sigma > self.sparse_start).all()):
            return None
        try:
            src = Path(self.first["path"])
            if src.is_symlink() or file_hash(src) != self.first["sha256"]:
                return None
            data = torch.load(src, map_location="cpu", weights_only=True)
            if (data["dense_key"] != self.first["key"] or data["input"] != input_hash
                    or data["sparse"] != {}):
                return None
            result = data["prediction"]
            if (not isinstance(result, torch.Tensor) or result.shape != x.shape
                    or result.dtype != x.dtype or not torch.isfinite(result).all()):
                return None
        except (OSError, RuntimeError, KeyError, ValueError, TypeError, EOFError, pickle.UnpicklingError):
            return None
        return result.to(x.device)

    def evaluate(self, model, x, sigma, **kwargs):
        self.step += 1
        started = time.monotonic()
        input_hash = fingerprint(x, sigma) if self.saving or self.replaying else None
        result = self._load(x, input_hash) if self.replaying else None
        if result is not None:
            self.reused += 1
            print(f"H3 restored {self.step}/{self.steps}", flush=True)
            self.progress(self.layer_count)
        else:
            # Do not replay a later step after encountering a missing or stale one.
            self.replaying = False
            result = self._borrow_first(x, sigma, input_hash)
            if result is None:
                result = model(x, sigma, **kwargs)
            else:
                self.shared_first = True
                print("H3 first step cache hit · 已复用完整注意力的第一步", flush=True)
                self.progress(self.layer_count)
            if self.saving:
                try:
                    self._store(result, input_hash, time.monotonic() - started)
                    if self.step < self.steps and ((self.pause_after == self.step
                            and not (self.step == 1 and self.shared_first))
                            or (self.out / PAUSE_REQUEST).is_file()):
                        print(f"H3 paused {self.step}/{self.steps}", flush=True)
                        raise SystemExit(PAUSED)
                except (OSError, RuntimeError) as exc:
                    self.saving = False
                    print(f"断点保存失败，继续生成。{exc}", flush=True)
        self.durations.append(round(time.monotonic() - started, 3))
        return result

    def metrics(self):
        return {"steps_reused": self.reused, "model_step_seconds": self.durations,
                "prior_model_seconds": round(self.prior_seconds, 3),
                "shared_first": self.shared_first, "sparse_calls": self.sparse_calls}


class _ModelProxy:
    def __init__(self, model, state):
        self.model = model
        self.state = state

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, x, sigma, **kwargs):
        return self.state.evaluate(self.model, x, sigma, **kwargs)

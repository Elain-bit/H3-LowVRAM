"""Private stage entry point. All ComfyUI changes live only in this process."""
import concurrent.futures as cf
import ctypes as ct
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import safetensors
from render_options import RECIPES, canvas
from video_export import ffmpeg_args, frame_sink

sys.path.insert(0, os.getcwd())
stage, output, model_dir = sys.argv[1:4]
del sys.argv[1:4]
out = Path(output)
models = Path(model_dir)
job = json.loads((out / "job.json").read_text(encoding="utf8"))
width, height, count = canvas(job["size"])
recipe = RECIPES[job.get("profile", "standard")]
paths = {key: (models / value["path"]).resolve() for key, value in job["weights"].items()}
original_open = safetensors.safe_open
BLOCK_RANGES = {}
STAGE_METRICS = {}


class _MemoryRange(ct.Structure):
    _fields_ = [("addr", ct.c_void_p), ("length", ct.c_size_t)]


def _make_win32_mem_ops():
    if sys.platform != "win32":
        return None, None
    try:
        kernel32 = ct.windll.kernel32
        kernel32.GetCurrentProcess.restype = ct.c_void_p
        proc = kernel32.GetCurrentProcess()
        unlock = kernel32.VirtualUnlock
        unlock.argtypes = [ct.c_void_p, ct.c_size_t]
        unlock.restype = ct.c_int
        prefetch_fn = kernel32.PrefetchVirtualMemory
        prefetch_fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(_MemoryRange), ct.c_ulong]
        prefetch_fn.restype = ct.c_int

        def prefetch_ranges(ranges):
            if not ranges:
                return
            arr = (_MemoryRange * len(ranges))(*(_MemoryRange(p, n) for p, n in ranges))
            prefetch_fn(proc, len(ranges), arr, 0)

        return unlock, prefetch_ranges
    except (AttributeError, OSError):
        return None, None


WIN32_UNLOCK, WIN32_PREFETCH = _make_win32_mem_ops()


class MappedWeights:
    """Read-only views of trusted H3 tensors. Never modify these buffers in place."""

    def __init__(self, path):
        import comfy.utils
        self.path = Path(path).resolve()
        with open(path, "rb") as f:
            self.data = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        self.offset = 8 + int.from_bytes(self.data[:8], "little")
        if not 8 < self.offset <= min(len(self.data), 100000008):
            raise ValueError("Invalid tensor header")
        self.table = json.loads(bytes(self.data[8:self.offset]))
        self.meta = self.table.pop("__metadata__", {})

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass  # torch.frombuffer retains its own view until its tensor is freed.

    def keys(self):
        return self.table.keys()

    def metadata(self):
        return self.meta

    def get_tensor(self, key):
        import comfy.utils
        spec = self.table[key]
        a, b = spec["data_offsets"]
        if not 0 <= a <= b <= len(self.data) - self.offset:
            raise ValueError("Invalid tensor offsets")
        dtype = comfy.utils._TYPES[spec["dtype"]]
        if a == b:
            return torch.empty(spec["shape"], dtype=dtype)
        view = self.data[self.offset + a:self.offset + b]
        tensor = torch.frombuffer(view, dtype=dtype).view(spec["shape"])
        if (b - a) >= 1048576:
            if stage == "sample" and self.path in (paths["diffusion_models"], paths["loras"]):
                hit = re.search(r"(?:^|[.])blocks[.](\d+)[.]", key)
                if hit and "refiner" not in key:
                    BLOCK_RANGES.setdefault(int(hit.group(1)), []).append((tensor.data_ptr(), b - a))
            elif stage == "encode" and self.path == paths["text_encoders"]:
                hit = re.search(r"(?:^|[.])layers[.](\d+)[.]", key)
                if hit:
                    BLOCK_RANGES.setdefault(int(hit.group(1)), []).append((tensor.data_ptr(), b - a))
        return tensor


def mapped_open(path, *args, **kwargs):
    if kwargs.get("device") == "cpu" and Path(path).resolve() in paths.values():
        return MappedWeights(path)
    return original_open(path, *args, **kwargs)


safetensors.safe_open = mapped_open
import comfy.options
comfy.options.enable_args_parsing()
import torch
import comfy.model_management
import folder_paths
import nodes

if WIN32_PREFETCH is not None:
    _orig_cast_to = comfy.model_management.cast_to

    def _prefetch_before_cast_to(weight, dtype=None, device=None, non_blocking=False, copy=False, stream=None, r=None):
        if device is not None and torch.device(device).type == "cuda":
            raw = getattr(weight, "_qdata", weight)
            if isinstance(raw, torch.Tensor) and raw.device.type == "cpu" and raw.is_contiguous():
                nbytes = raw.numel() * raw.element_size()
                if nbytes >= 1048576:
                    WIN32_PREFETCH(((raw.data_ptr(), nbytes),))
        return _orig_cast_to(weight, dtype=dtype, device=device, non_blocking=non_blocking, copy=copy, stream=stream, r=r)

    comfy.model_management.cast_to = _prefetch_before_cast_to

torch.set_num_threads(min(8, os.cpu_count() or 4))
for key, path in paths.items():
    if stage in ("decode", "keyframes") and key != "vae":
        continue
    folder_paths.add_model_folder_path(key, str(path.parent), is_default=True)
    if Path(folder_paths.get_full_path_or_raise(key, path.name)).resolve() != path:
        raise RuntimeError(f"Model path conflict: {path}")


def save_tensor(value, filename):
    tmp = out / (filename + ".tmp")
    torch.save(value, tmp)
    tmp.replace(out / filename)


def input_images():
    import hashlib
    import numpy as np
    from PIL import Image, ImageOps

    images = []
    for path, expected in zip(json.loads(os.environ.get("H3_INPUTS", "[]")),
                              job.get("images", []), strict=True):
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Input image changed during generation")
            f.seek(0)
            with Image.open(f) as raw:
                rgb = ImageOps.exif_transpose(raw).convert("RGB")
                fitted = ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS)
                images.append(torch.from_numpy(np.array(fitted)).float().div_(255).unsqueeze(0))
    return images


def keyframes():
    vae = nodes.VAELoader().load_vae(paths["vae"].name)[0]
    frames = []
    for index, image in zip((0, count - 1), input_images()):
        latent = vae.encode(image).cpu()
        if not torch.isfinite(latent).all():
            raise ValueError("Invalid keyframe latent")
        frames.append({"resolved_frame_index": index, "latent": latent})
    save_tensor(frames, "keyframes.pt")


def _attach_block_memory_hooks(blocks, lookahead=False, wrap=False):
    if not BLOCK_RANGES or (WIN32_UNLOCK is None and not lookahead):
        return None
    pool = cf.ThreadPoolExecutor(1) if (lookahead and WIN32_PREFETCH is not None) else None
    pending = [None]
    total = len(blocks)

    def _make_pre(next_ranges):
        def _pre(_mod, _inp):
            if pending[0] is None or pending[0].done():
                pending[0] = pool.submit(WIN32_PREFETCH, next_ranges)
        return _pre

    def _make_post(ranges):
        def _post(_mod, _inp, _out):
            for ptr, length in ranges:
                WIN32_UNLOCK(ptr, length)
        return _post

    for idx, block in enumerate(blocks):
        if pool is not None:
            next_idx = (idx + 1) % total if wrap else idx + 1
            next_ranges = BLOCK_RANGES.get(next_idx)
            if next_ranges:
                block.register_forward_pre_hook(_make_pre(next_ranges))
        if WIN32_UNLOCK is not None:
            ranges = BLOCK_RANGES.get(idx)
            if ranges:
                block.register_forward_hook(_make_post(ranges))
    return pool


def encode():
    device = "default" if job.get("encode_device", "cpu") == "gpu" else "cpu"
    clip = nodes.CLIPLoader().load_clip(paths["text_encoders"].name, "minimax", device)[0]
    pool = None
    try:
        lm = getattr(getattr(getattr(clip.cond_stage_model, "qwen3vl_32b", None), "transformer", None), "model", None)
        if lm is not None and hasattr(lm, "layers"):
            pool = _attach_block_memory_hooks(lm.layers, lookahead=(device == "default"))
        tokens = clip.tokenize(job["prompt"], images=input_images())
        save_tensor(clip.encode_from_tokens_scheduled(tokens), "conditioning.pt")
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def sample():
    from h3_memory import prepare_model
    from step_state import StepState
    from comfy_extras import nodes_custom_sampler as cs, nodes_minimax_h3 as h3
    cond = torch.load(out / "conditioning.pt", map_location="cpu", weights_only=True)
    if job.get("images"):
        import node_helpers
        frames = torch.load(out / "keyframes.pt", map_location="cpu", weights_only=True)
        cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": frames})
    latent = h3._empty_av_latent(width, height, count)[0]
    model = nodes.UNETLoader().load_unet(paths["diffusion_models"].name, "default")[0]
    if recipe.lora:
        model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, paths["loras"].name, recipe.lora)[0]
    state = StepState(out, os.environ.get("H3_STEP_KEY"), recipe.steps,
                      resume=os.environ.get("H3_RESUME") == "1",
                      pause_after=int(os.environ.get("H3_PAUSE_AFTER", "0")),
                      first=json.loads(os.environ.get("H3_FIRST", "{}")))
    model = prepare_model(model, recipe, width, height, count, state)
    pool = None
    try:
        if hasattr(model.model.diffusion_model, "blocks"):
            pool = _attach_block_memory_hooks(model.model.diffusion_model.blocks, lookahead=True, wrap=True)
        guide = cs.BasicGuider.execute(model, cond)[0]
        sigmas = cs.BasicScheduler.execute(model, "simple", recipe.steps, 1.0)[0]
        noise = cs.RandomNoise.execute(job["seed"])[0]
        sampler = cs.KSamplerSelect.execute("res_multistep")[0]
        state.install(sampler, model.model.diffusion_model.blocks)
        result = cs.SamplerCustomAdvanced.execute(noise, guide, sampler, sigmas, latent)[0]
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    video = result["samples"].unbind()[0].cpu().clone()
    if not torch.isfinite(video).all():
        raise ValueError("Non-finite latent")
    save_tensor(video, "latent.pt")
    STAGE_METRICS.update(state.metrics())


def decode():
    video = torch.load(out / "latent.pt", map_location="cpu", weights_only=True)
    vae = nodes.VAELoader().load_vae(paths["vae"].name)[0]
    frames = nodes.VAEDecode().decode(vae, {"samples": video})[0]
    if tuple(frames.shape) != (count, height, width, 3):
        raise ValueError(f"Unexpected frame shape: {frames.shape}")
    tmp = out / "pending.mp4"
    with frame_sink(os.environ.get("H3_FRAME_SPOOL")) as cache_frame, \
            subprocess.Popen(ffmpeg_args(job, tmp), stdin=subprocess.PIPE) as process:
        for frame in frames:
            if not torch.isfinite(frame).all():
                raise ValueError("Non-finite pixels")
            rgb = (frame.clamp(0, 1) * 255).byte().cpu().contiguous().numpy()
            pixels = memoryview(rgb).cast("B")
            process.stdin.write(pixels)
            cache_frame(pixels)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg encoding failed")
    tmp.replace(out / "video.mp4")


with torch.inference_mode():
    started = time.monotonic()
    {"encode": encode, "keyframes": keyframes, "sample": sample, "decode": decode}[stage]()
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_initialized() else 0
    elapsed = round(time.monotonic() - started, 2)
    metrics = {"worker_seconds": elapsed, "torch_peak_mib": round(peak), **STAGE_METRICS}
    (out / f"{stage}.metrics.json").write_text(json.dumps(metrics), encoding="utf8")
    print(f"H3 metrics {stage} elapsed={elapsed:.2f}s peak_torch={peak:.0f} MiB", flush=True)

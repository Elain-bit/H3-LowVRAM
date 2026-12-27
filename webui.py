"""Minimal local Web UI for H3-LowVRAM. Uses Python stdlib only and delegates all GPU work to run.py."""
import argparse
import base64
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser

import run as h3_run
from comparison import history_viewer
from render_options import RECIPES, default_prompt, export_size, render_flags

HERE = Path(__file__).resolve().parent
LOCAL_CFG = HERE / "webui.local.json"
RUNS_DIR = HERE / "runs"
MAX_IMAGE_BYTES = 32 * 1024 * 1024
ALLOWED_FRAMES = (5, 22, 39, 56, 73, 90, 107, 124)
STAGE_LABELS = {
    "encode": "1. 图文编码",
    "keyframes": "2. 关键帧 VAE",
    "sample": "3. 主模型采样",
    "decode": "4. 解码导出",
}
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
TQDM_RE = re.compile(r"(\d+)%\|.*?\|\s*(\d+)/(\d+)")


BLOCK_PROGRESS = re.compile(r"H3 block (\d+)/(\d+) (\d+)/(\d+)")


def update_sample_progress(state, text):
    # tqdm flushes with carriage returns and may share a line with worker output.
    block = BLOCK_PROGRESS.search(text)
    if block:
        step, total, layer, depth = map(int, block.groups())
        if not (1 <= step <= total and 1 <= layer <= depth):
            return False
        percent = ((step - 1) * depth + layer) * 100 // (total * depth)
        state["sample_progress"] = dict(step=step, total=total, block=layer, blocks=depth,
                                        percent=percent)
    else:
        m = TQDM_RE.search(text)
        if not m:
            return False
        pct, step, total = map(int, m.groups())
        if state.get("stage") != "sample":
            return True
        if pct < (state.get("sample_progress") or {}).get("percent", 0):
            return True
        state["sample_progress"] = dict(percent=pct, step=step, total=total)
    logs = state["logs"]
    if logs and ("%|" in logs[-1] or "H3 block " in logs[-1]):
        logs[-1] = text
    else:
        logs.append(text)
    return True


def load_local_config():
    if LOCAL_CFG.is_file():
        try:
            data = json.loads(LOCAL_CFG.read_text(encoding="utf8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def save_local_config(comfy, models):
    tmp = LOCAL_CFG.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"comfy": comfy, "models": models}, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(LOCAL_CFG)


def validate_paths(comfy_str, models_str, *, decode_only=False):
    comfy = Path(comfy_str).expanduser().resolve()
    models = Path(models_str).expanduser().resolve()
    if not (comfy / "nodes.py").is_file() or not (comfy / "comfy_extras" / "nodes_minimax_h3.py").is_file():
        raise ValueError("ComfyUI 目录无效（缺少 nodes.py 或 native MiniMax H3 节点）")
    missing = []
    for name, item in h3_run.FILES.items():
        if decode_only and name != "vae":
            continue
        p = models / item["path"]
        if not p.is_file() or p.stat().st_size != item["size"]:
            missing.append(item["path"])
    if missing:
        raise ValueError("模型文件缺失或大小不匹配: " + ", ".join(missing))
    return comfy, models


def resolve_export(runs_dir, request):
    """Limit the Web UI and MCP to verified local history, never arbitrary paths."""
    sources = [key for key in ("recover_run", "from_run", "variant_of") if key in request]
    if not sources:
        return request, None
    if len(sources) != 1:
        raise ValueError("请选择一种历史任务操作")
    recover = sources[0] == "recover_run"
    variant = sources[0] == "variant_of"
    if recover and any(k in request for k in ("from_run", "out_name", "crf", "upscale")):
        raise ValueError("续跑时不能指定新的导出选项或任务目录")
    name = request[sources[0]]
    if not isinstance(name, str) or not SAFE_NAME_RE.fullmatch(name) or name.startswith("."):
        raise ValueError("请选择历史记录中的任务")
    source = (runs_dir / name).resolve()
    if source.parent != runs_dir.resolve() or source.name != name:
        raise ValueError("历史任务目录无效")
    locked = ("prompt", "first_frame", "last_frame", "width", "height", "frames", "encode_device")
    if not variant:
        locked += ("seed", "profile", "takes")
    if any(k in request for k in locked):
        raise ValueError("此操作不能改变原来的场景和输入设置")
    if variant:
        cfg, _ = h3_run.input_source(source)
    elif recover:
        if (source / "video.mp4").exists():
            raise ValueError("任务已有成片，可选择重新导出")
        cfg = h3_run.recovery_source(source)
    else:
        cfg, _ = h3_run.export_source(source)
    w, h, n = cfg["size"]
    updated = dict(request, width=w, height=h, frames=n, prompt=cfg["prompt"],
                   encode_device=cfg.get("encode_device", "gpu"))
    updated.setdefault("seed", cfg["seed"])
    updated.setdefault("profile", cfg.get("profile", "standard"))
    updated.setdefault("upscale", bool(cfg.get("upscale")))
    if updated.get("crf") is None:
        updated["crf"] = cfg.get("crf")
    return updated, source


def interrupted_runs(runs_dir, limit=20):
    """Read tiny sidecars only. The supervisor checks the actual tensors on resume."""
    if not runs_dir.is_dir():
        return []
    items = []
    for folder in runs_dir.iterdir():
        if not SAFE_NAME_RE.fullmatch(folder.name) or folder.name.startswith("."):
            continue
        manifest = folder / "recovery.json"
        if (not manifest.is_file() or (folder / "video.mp4").exists()
                or folder.resolve().parent != runs_dir.resolve()):
            continue
        try:
            cfg = json.loads((folder / "job.json").read_text(encoding="utf8"))
            key = json.loads(manifest.read_text(encoding="utf8"))["key"]
            recipe = RECIPES[cfg.get("profile", "standard")]
            if not re.fullmatch("[0-9a-f]{64}", key):
                continue
            ready = all((folder / f).is_file() for f in ("sample.json", "latent.pt"))
            saved = 0
            for i in range(1, recipe.steps + 1):
                stem = folder / ".h3-steps" / f"{key}-{i:02d}"
                if not stem.with_suffix(".pt").exists() or not stem.with_suffix(".json").exists():
                    break
                saved += 1
            items.append(dict(name=folder.name, size=cfg["size"], recipe=recipe.title, saved=saved,
                              total=recipe.steps, sampled=ready, mtime=int(manifest.stat().st_mtime)))
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            continue
    return sorted(items, key=lambda item: item["mtime"], reverse=True)[:limit]


def decode_data_url(data_url, dest_stem):
    if not data_url:
        return None
    if "," not in data_url:
        raise ValueError("图片数据格式无效")
    header, b64 = data_url.split(",", 1)
    if ";base64" not in header:
        raise ValueError("仅支持 base64 图片上传")
    raw = base64.b64decode(b64, validate=True)
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("图片大小超出限制（最大 32 MB）")
    from PIL import Image
    import io
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as im:
            if getattr(im, "is_animated", False):
                raise ValueError("请上传静态图片（不支持动图）")
            fmt = (im.format or "PNG").lower()
            im.verify()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"图片校验失败: {exc}") from exc
    ext = {"jpeg": ".jpg", "png": ".png", "webp": ".webp"}.get(fmt, ".png")
    dest = dest_stem.with_suffix(ext)
    dest.write_bytes(raw)
    return dest


def scan_history(runs_dir=RUNS_DIR, limit=30, *, only=None):
    items = []
    if not runs_dir.is_dir():
        return items
    entries = []
    for child in runs_dir.iterdir():
        if only is not None and child.name not in only:
            continue
        if not child.is_dir() or not SAFE_NAME_RE.fullmatch(child.name) or child.name.startswith("."):
            continue
        video = (child / "video.mp4").resolve()
        if (not child.is_symlink() and video.parent == runs_dir.resolve() / child.name
                and video.name == "video.mp4" and video.is_file()):
            try:
                entries.append((video.stat().st_mtime, child, video))
            except OSError:
                continue
    entries.sort(key=lambda x: x[0], reverse=True)
    for mtime, folder, video in entries[:limit]:
        job = {}
        job_file = folder / "job.json"
        if job_file.is_file():
            try:
                parsed = json.loads(job_file.read_text(encoding="utf8"))
                if isinstance(parsed, dict):
                    job = parsed
            except (OSError, json.JSONDecodeError):
                pass
        total_sec = 0.0
        stages = {}
        for st in ("encode", "keyframes", "sample", "decode"):
            sf = folder / f"{st}.json"
            if sf.is_file():
                try:
                    info = json.loads(sf.read_text(encoding="utf8"))
                    sec = float(info.get("seconds", 0.0))
                    total_sec += sec
                    stages[st] = {"seconds": round(sec, 2), "cached": bool(info.get("cached", False)),
                                  "steps_reused": info.get("steps_reused", 0),
                                  "shared_first": bool(info.get("shared_first")),
                                  "prior_model_seconds": info.get("prior_model_seconds", 0),
                                  "reused_frames": bool(info.get("reused_frames")),
                                  "torch_peak_mib": info.get("torch_peak_mib")}
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
        imgs = job.get("images") if isinstance(job.get("images"), list) else []
        feature_files = ["job.json", "conditioning.pt", "encode.json"]
        if imgs:
            feature_files += ["keyframes.pt", "keyframes.json"]
        profile = str(job.get("profile", "standard"))
        recipe = RECIPES.get(profile, RECIPES["standard"])
        try:
            delivery = list(export_size(job["size"], job.get("upscale", False)))
        except (ValueError, KeyError, TypeError):
            delivery = []
        mode = "首尾双图" if len(imgs) >= 2 else ("单首图" if len(imgs) == 1 else "文生视频")
        items.append({
            "name": folder.name,
            "can_export": all((folder / f).is_file() for f in ("latent.pt", "sample.json", "job.json")),
            "can_variant": all((folder / f).is_file() for f in feature_files),
            "export_only": bool(job.get("source_latent")),
            "url": f"/api/video/{urllib.parse.quote(folder.name)}",
            "thumbnail": f"/api/thumbnail/{urllib.parse.quote(folder.name)}",
            "size": job.get("size", []),
            "delivery": delivery,
            "profile": profile, "recipe": recipe.title,
            "upscale": bool(job.get("upscale")), "crf": job.get("crf", recipe.crf),
            "seed_text": str(job.get("seed", "")),
            "seed": job.get("seed"),
            "prompt": job.get("prompt", ""),
            "encode_device": job.get("encode_device", "gpu"),
            "mode": mode,
            "seconds": round(total_sec, 1) if total_sec else None,
            "stages": stages,
            "mtime": int(mtime),
            "bytes": video.stat().st_size,
        })
    return items


class JobManager:
    def __init__(self, comfy="", models="", runs_dir=RUNS_DIR):
        self.lock = threading.Lock()
        self.launch_lock = threading.Lock()
        self.stopping = threading.Event()
        self.comfy = comfy
        self.models = models
        self.runs_dir = runs_dir
        self.proc = None
        self.state = {
            "status": "idle",  # idle | running | done | error | cancelled
            "run_name": None,
            "video_url": None,
            "stage": None,
            "stage_label": "",
            "stages": [],
            "completed_stages": {},
            "sample_progress": None,
            "started_at": None,
            "elapsed": 0.0,
            "error": None,
            "logs": [],
            "job_params": None,
        }

    def snapshot(self):
        with self.lock:
            snap = dict(self.state)
            snap["logs"] = list(self.state["logs"][-120:])
            snap["completed_stages"] = dict(self.state["completed_stages"])
            if snap["status"] == "running" and snap["started_at"] is not None:
                snap["elapsed"] = round(time.monotonic() - snap["started_at"], 1)
            snap["comfy"] = self.comfy
            snap["models"] = self.models
            return snap

    def _append_log(self, line):
        text = line.rstrip("\r\n")
        if not text:
            return
        with self.lock:
            if update_sample_progress(self.state, text):
                return
            self.state["logs"].append(text)
            if len(self.state["logs"]) > 400:
                self.state["logs"] = self.state["logs"][-400:]
            if text.startswith("Running "):
                st = text.split(None, 1)[1].strip()
                if st in STAGE_LABELS:
                    self.state["stage"] = st
                    self.state["stage_label"] = STAGE_LABELS[st]
                    if st == "sample":
                        self.state["sample_progress"] = {"percent": 0, "step": 0, "total": self.state.get("steps", 4)}
            elif text.startswith("Cache hit "):
                parts = text.split(None, 3)
                if len(parts) >= 3 and parts[2] in STAGE_LABELS:
                    self.state["completed_stages"][parts[2]] = {"cached": True}
            elif text.startswith("Reusing ") and text[8:] in STAGE_LABELS:
                self.state["completed_stages"][text[8:]] = {"cached": True}
            else:
                first = text.split(None, 1)[0]
                if first in STAGE_LABELS and "seconds" in text:
                    sec_m = re.search(r"'seconds':\s*([0-9.]+)", text)
                    sec = float(sec_m.group(1)) if sec_m else None
                    self.state["completed_stages"][first] = {"seconds": sec, "cached": False}

    def start(self, payload):
        with self.launch_lock:
            return self._start(payload)

    def _start(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("请求格式无效")
        for key in ("prompt", "comfy", "models", "first_frame", "last_frame", "profile"):
            if key in payload and not isinstance(payload[key], str):
                raise ValueError(f"{key} 必须是文本")
        with self.lock:
            if self.state["status"] == "running":
                raise RuntimeError("当前已有任务正在生成，为避免 16 GB 内存溢出，请等待完成或先停止当前任务。")

        comfy_str = (payload.get("comfy") or self.comfy or "").strip()
        models_str = (payload.get("models") or self.models or "").strip()
        if not comfy_str or not models_str:
            raise ValueError("请先填写有效的 ComfyUI 目录和模型目录")
        payload, source = resolve_export(self.runs_dir, payload)
        recover = bool(payload.get("recover_run"))
        comfy, models = validate_paths(comfy_str, models_str, decode_only=bool(payload.get("from_run")))

        w = int(payload.get("width", 1344))
        h = int(payload.get("height", 768))
        n = int(payload.get("frames", 124))
        size_str = f"{w}x{h}x{n}"
        try:
            h3_run.parse_size(size_str)
        except argparse.ArgumentTypeError as exc:
            raise ValueError(str(exc)) from exc

        seed = int(payload.get("seed", 31))
        takes = int(payload.get("takes", 1))
        if not 1 <= takes <= 4:
            raise ValueError("每批可生成 1 到 4 个版本")
        if not 0 <= seed <= 2**64 - takes:
            raise ValueError("种子必须为 0 到 2^64-1 之间的整数")
        flags = render_flags(payload)
        profile = payload.get("profile", "standard")

        encode_device = payload.get("encode_device", "gpu")
        if encode_device not in ("gpu", "cpu"):
            raise ValueError("编码设备仅支持 gpu 或 cpu")
        use_cache = bool(payload.get("use_cache", True))

        first_data = payload.get("first_frame") or ""
        last_data = payload.get("last_frame") or ""
        if last_data and not first_data:
            raise ValueError("指定尾帧时必须同时提供首帧图片")

        prompt = (payload.get("prompt") or "").strip()
        if not prompt:
            prompt = default_prompt(int(bool(first_data)) + int(bool(last_data)))

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        run_name = time.strftime("ui_%Y%m%d_%H%M%S")
        out_dir = self.runs_dir / run_name
        suffix = 1
        while (out_dir.exists() or (self.runs_dir / ".ui_uploads" / run_name).exists()
               or any((self.runs_dir / f"{run_name}_v{i}").exists() for i in range(2, takes+1))):
            run_name = time.strftime("ui_%Y%m%d_%H%M%S") + f"_{suffix}"
            out_dir = self.runs_dir / run_name
            suffix += 1
        if recover:
            run_name, out_dir = source.name, source

        # Stage uploaded images in a separate temp folder outside out_dir (run.py requires empty out_dir)
        upload_dir = self.runs_dir / ".ui_uploads" / run_name
        if first_data:
            upload_dir.mkdir(parents=True, exist_ok=False)
        try:
            first_path = decode_data_url(first_data, upload_dir / "first") if first_data else None
            last_path = decode_data_url(last_data, upload_dir / "last") if last_data else None
        except Exception:
            for p in upload_dir.glob("*"):
                p.unlink(missing_ok=True)
            try:
                upload_dir.rmdir()
            except OSError:
                pass
            raise

        self.comfy = str(comfy)
        self.models = str(models)
        try:
            save_local_config(self.comfy, self.models)
        except OSError:
            pass

        cmd = [
            sys.executable, "-u", str(HERE / "run.py"),
            "--comfy", str(comfy),
            "--models", str(models),
            "--out", str(out_dir),
            *flags,
        ]
        if recover:
            cmd.extend(["--recover-run", str(source)])
        elif payload.get("variant_of"):
            cmd.extend(["--variant-of", str(source), "--seed", str(seed)])
        elif source:
            cmd.extend(["--from-run", str(source)])
        else:
            cmd.extend(["--size", size_str, "--seed", str(seed), "--prompt", prompt,
                        "--encode-device", encode_device])
        if not use_cache:
            cmd.append("--no-cache")
        if first_path:
            cmd.extend(["--first-frame", str(first_path)])
        if last_path:
            cmd.extend(["--last-frame", str(last_path)])

        stages = ["encode", "keyframes", "sample", "decode"] if first_path else ["encode", "sample", "decode"]
        if source:
            stages = ["sample", "decode"]
        with self.lock:
            self.stopping.clear()
            self.state = {
                "status": "running",
                "take": 1, "takes": takes, "steps": RECIPES[profile].steps,
                "run_name": run_name,
                "video_url": None,
                "stage": stages[0],
                "stage_label": STAGE_LABELS[stages[0]],
                "stages": stages,
                "completed_stages": {},
                "sample_progress": None,
                "started_at": time.monotonic(),
                "elapsed": 0.0,
                "error": None,
                "logs": [f"启动任务 {run_name} ({size_str}, seed={seed}, encode={encode_device}, cache={'on' if use_cache else 'off'})"],
                "job_params": {
                    "width": w, "height": h, "frames": n, "seed": seed,
                    "prompt": prompt, "encode_device": encode_device, "use_cache": use_cache,
                    "profile": profile, "upscale": bool(payload.get("upscale")),
                },
            }

        t = threading.Thread(target=self._run_batch, args=(cmd, run_name, takes, seed), daemon=True)
        t.start()
        return run_name

    def _run_batch(self, cmd, base_name, takes, seed):
        try:
            for index in range(takes):
                name = base_name if index == 0 else f"{base_name}_v{index + 1}"
                folder = self.runs_dir / name
                args = cmd.copy()
                args[args.index("--out") + 1] = str(folder)
                if "--seed" in args:
                    args[args.index("--seed") + 1] = str(seed + index)
                with self.lock:
                    if self.stopping.is_set():
                        self.state["status"] = "cancelled"
                        return
                    st = self.state["stages"][0]
                    self.state.update(run_name=name, take=index + 1, stage=st,
                                      stage_label=STAGE_LABELS[st], completed_stages={}, sample_progress=None,
                                      pause_pending=False)
                    self.state["logs"].append(f"正在生成第 {index + 1}/{takes} 版，种子 {seed + index}")
                if not self._run_worker(args, name, folder, index + 1 == takes):
                    break
        except Exception as exc:
            with self.lock:
                self.proc = None
                self.state.update(status="error", error=str(exc))

    def _run_worker(self, cmd, run_name, out_dir, final):
        try:
            env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
            proc = subprocess.Popen(
                cmd,
                cwd=str(HERE),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            with self.lock:
                self.proc = proc
                stop_now = self.stopping.is_set()
            if stop_now:
                self._terminate(proc)
            assert proc.stdout is not None
            buf = ""
            while True:
                ch = proc.stdout.read(1)
                if not ch:
                    if buf:
                        self._append_log(buf)
                    break
                if ch in ("\n", "\r"):
                    if buf:
                        self._append_log(buf)
                        buf = ""
                else:
                    buf += ch
            rc = proc.wait()
            with self.lock:
                cancelled = self.stopping.is_set()
                self.proc = None
                elapsed = round(time.monotonic() - self.state["started_at"], 1)
                self.state["elapsed"] = elapsed
                if cancelled:
                    self.state["status"] = "cancelled"
                    self.state["logs"].append("任务已手动停止。")
                elif rc == h3_run.PAUSED and (out_dir / "recovery.json").is_file():
                    self.state.update(status="paused", stage_label="已暂停", pause_pending=False)
                    self.state["logs"].append("已写入断点。可在历史记录中继续本版，后续版本未启动。")
                elif rc == 0 and (out_dir / "video.mp4").is_file():
                    self.state["status"] = "done" if final else "running"
                    self.state["stage"] = None
                    self.state["stage_label"] = "已完成"
                    self.state["video_url"] = f"/api/video/{urllib.parse.quote(run_name)}"
                    self.state["logs"].append(f"生成完成，总耗时 {elapsed:.1f}s -> {out_dir / 'video.mp4'}")
                    return True
                else:
                    self.state["status"] = "error"
                    self.state["error"] = f"生成进程异常退出（代码 {rc}），请查看下方日志。"
        except Exception as exc:
            with self.lock:
                self.proc = None
                if self.state["status"] != "cancelled":
                    self.state["status"] = "error"
                    self.state["error"] = str(exc)

    def pause(self, run_name):
        """Request a checkpoint at the end of the current model evaluation."""
        with self.lock:
            if (self.state["status"] != "running" or self.state.get("run_name") != run_name
                    or self.state.get("stage") != "sample" or not self.state.get("sample_progress")
                    or self.stopping.is_set() or self.state.get("pause_pending")):
                return False
            if not SAFE_NAME_RE.fullmatch(run_name) or run_name.startswith("."):
                return False
            folder = (self.runs_dir / run_name).resolve()
            if folder.parent != self.runs_dir.resolve() or not (folder / "recovery.json").is_file():
                return False
            try:
                (folder / h3_run.PAUSE_REQUEST).touch(exist_ok=False)
            except OSError:
                return False
            self.state.update(pause_pending=True, stage_label="正在等待本步完成并保存")
            return True

    def cancel(self):
        with self.lock:
            proc = self.proc
            if self.state["status"] != "running" or self.stopping.is_set():
                return False
            self.stopping.set()
            self.state["stage_label"] = "正在停止..."
        if proc is not None:
            self._terminate(proc)
        return True

    @staticmethod
    def _terminate(proc):
        pid = proc.pid
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            proc.terminate()


HTML_PAGE = (HERE / "index.html").read_text(encoding="utf8")
EXAMPLE = HERE / "examples" / "leaf.mp4"
_PREVIEW_LOCK = threading.Lock()


@lru_cache(maxsize=36)
def _thumbnail(path, version, frames, width):
    """Read one middle frame. Include the file version in the in-memory cache key."""
    timecode = (frames // 2) / 24
    scale = f"scale={width}:{width * 9 // 16}:force_original_aspect_ratio=decrease:force_divisible_by=2"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-filter_threads", "1",
           "-protocol_whitelist", "file", "-f", "mov", "-ss", str(timecode), "-i", str(path),
           "-map", "0:v:0", "-frames:v", "1", "-vf", scale, "-threads", "1", "-an",
           "-c:v", "mjpeg", "-q:v", "4", "-f", "image2pipe", "pipe:1"]
    return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=12)


def thumbnail(path, *, example=False):
    """Serialize CPU decoders to avoid contention with the local H3 worker."""
    frames = 124 if example else 1
    if not example:
        try:
            meta = path.parent / "job.json"
            if not meta.is_symlink():
                count = int(json.loads(meta.read_text(encoding="utf8"))["size"][2])
                if count in ALLOWED_FRAMES:
                    frames = count
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            pass
    stat = path.stat()
    with _PREVIEW_LOCK:
        return _thumbnail(path, (stat.st_mtime_ns, stat.st_size), frames, 960 if example else 384)


def make_handler(manager):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # keep terminal clean

        def _check_host(self):
            host = (self.headers.get("Host") or "").split(":")[0].lower()
            if host not in ("127.0.0.1", "localhost"):
                self.send_error(HTTPStatus.FORBIDDEN, "Localhost access only")
                return False
            origin = self.headers.get("Origin")
            if origin and origin.lower() != "http://" + self.headers["Host"].lower():
                self.send_error(HTTPStatus.FORBIDDEN, "Cross-origin request blocked")
                return False
            return True

        def _send_json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._check_host():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html", "/compare"):
                html = HTML_PAGE
                if path == "/compare":
                    try:
                        query = urllib.parse.parse_qs(parsed.query, max_num_fields=2, strict_parsing=True)
                        names = [query[k][0] for k in ("a", "b")]
                    except (ValueError, KeyError):
                        self.send_error(HTTPStatus.BAD_REQUEST, "Choose two different videos")
                        return
                    if (names[0] == names[1] or
                            any(not SAFE_NAME_RE.fullmatch(n) or n.startswith(".") for n in names)):
                        self.send_error(HTTPStatus.BAD_REQUEST, "Invalid comparison")
                        return
                    items = {it["name"]: it for it in scan_history(manager.runs_dir, only=names)}
                    if len(items) != 2:
                        self.send_error(HTTPStatus.NOT_FOUND, "Video no longer available")
                        return
                    html = history_viewer(*(items[n] for n in names))
                body = html.encode("utf8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "private, no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, manager.snapshot())
                return
            if path == "/api/history":
                self._send_json(HTTPStatus.OK, scan_history(manager.runs_dir))
                return
            if path == "/api/interrupted":
                current = manager.snapshot()
                active = current["run_name"] if current["status"] == "running" else None
                self._send_json(HTTPStatus.OK, [item for item in interrupted_runs(manager.runs_dir)
                                                if item["name"] != active])
                return
            if path in ("/api/example", "/api/example.jpg"):
                if EXAMPLE.is_symlink() or not EXAMPLE.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                elif path.endswith(".jpg"):
                    self._serve_thumbnail(EXAMPLE, example=True)
                else:
                    self._serve_file_with_range(EXAMPLE)
                return
            if path.startswith(("/api/video/", "/api/thumbnail/")):
                run_name = urllib.parse.unquote(path.split("/", 3)[-1])
                if not SAFE_NAME_RE.fullmatch(run_name) or run_name.startswith("."):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid run name")
                    return
                video = (manager.runs_dir / run_name / "video.mp4").resolve()
                if video != manager.runs_dir.resolve() / run_name / "video.mp4":
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                if not video.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if path.startswith("/api/thumbnail/"):
                    self._serve_thumbnail(video)
                    return
                self._serve_file_with_range(video)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def _serve_thumbnail(self, path, *, example=False):
            try:
                buf = thumbnail(path, example=example)
            except (OSError, subprocess.SubprocessError):
                buf = b""
            if not buf:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(buf)))
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            self.wfile.write(buf)

        def _serve_file_with_range(self, file_path):
            size = file_path.stat().st_size
            ctype = mimetypes.guess_type(str(file_path))[0] or "video/mp4"
            range_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            status = HTTPStatus.OK
            # Browsers may request the MP4 tail before seeking. Serve suffixes
            # from EOF. Ignore unsupported multi-range headers as a whole.
            match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", range_hdr or "", re.I)
            if match and any(match.groups()):
                left, right = match.groups()
                if left:
                    start = int(left)
                    if right:
                        end = min(int(right), size - 1)
                else:
                    start = max(0, size - int(right))
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with file_path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return  # The player may seek or close while receiving an earlier range.
                    remaining -= len(chunk)

        def do_POST(self):
            if not self._check_host():
                return
            path = urllib.parse.urlparse(self.path).path
            if path == "/api/start":
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    if clen <= 0 or clen > 96 * 1024 * 1024:
                        raise ValueError("请求体过大或为空")
                    payload = json.loads(self.rfile.read(clen).decode("utf8"))
                    run_name = manager.start(payload)
                    self._send_json(HTTPStatus.OK, {"ok": True, "run_name": run_name})
                except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            if path == "/api/cancel":
                stopped = manager.cancel()
                self._send_json(HTTPStatus.OK, {"ok": True, "stopped": stopped})
                return
            if path.startswith("/api/pause/"):
                name = urllib.parse.unquote(path[len("/api/pause/"):])
                paused = manager.pause(name)
                self._send_json(HTTPStatus.OK if paused else HTTPStatus.CONFLICT, {"ok": paused})
                return
            if path == "/api/open-runs":
                manager.runs_dir.mkdir(parents=True, exist_ok=True)
                if sys.platform == "win32":
                    os.startfile(str(manager.runs_dir))
                self._send_json(HTTPStatus.OK, {"ok": True})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def pick_port(preferred):
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No available localhost port")


def main():
    saved = load_local_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", default=os.environ.get("H3_COMFY") or saved.get("comfy", ""))
    p.add_argument("--models", default=os.environ.get("H3_MODELS") or saved.get("models", ""))
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    port = pick_port(args.port)
    manager = JobManager(comfy=args.comfy, models=args.models, runs_dir=RUNS_DIR)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(manager))
    url = f"http://127.0.0.1:{port}"
    print(f"H3-LowVRAM WebUI running at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.cancel()
        server.server_close()


if __name__ == "__main__":
    main()

"""Minimal local Web UI for H3-LowVRAM. Uses Python stdlib only and delegates all GPU work to run.py."""
import argparse
import base64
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


def validate_paths(comfy_str, models_str):
    comfy = Path(comfy_str).expanduser().resolve()
    models = Path(models_str).expanduser().resolve()
    if not (comfy / "nodes.py").is_file() or not (comfy / "comfy_extras" / "nodes_minimax_h3.py").is_file():
        raise ValueError("ComfyUI 目录无效（缺少 nodes.py 或 native MiniMax H3 节点）")
    missing = []
    for item in h3_run.FILES.values():
        p = models / item["path"]
        if not p.is_file() or p.stat().st_size != item["size"]:
            missing.append(item["path"])
    if missing:
        raise ValueError("模型文件缺失或大小不匹配: " + ", ".join(missing))
    return comfy, models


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


def scan_history(runs_dir=RUNS_DIR, limit=30):
    items = []
    if not runs_dir.is_dir():
        return items
    entries = []
    for child in runs_dir.iterdir():
        if not child.is_dir() or not SAFE_NAME_RE.match(child.name):
            continue
        video = child / "video.mp4"
        if video.is_file():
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
                job = json.loads(job_file.read_text(encoding="utf8"))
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
                    stages[st] = {"seconds": round(sec, 2), "cached": bool(info.get("cached", False))}
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
        imgs = job.get("images") or []
        mode = "首尾双图" if len(imgs) >= 2 else ("单首图" if len(imgs) == 1 else "文生视频")
        items.append({
            "name": folder.name,
            "url": f"/api/video/{urllib.parse.quote(folder.name)}",
            "size": job.get("size", []),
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
            m = TQDM_RE.search(text)
            if m:
                self.state["sample_progress"] = {
                    "percent": int(m.group(1)),
                    "step": int(m.group(2)),
                    "total": int(m.group(3)),
                }
                if self.state["logs"] and "%|" in self.state["logs"][-1]:
                    self.state["logs"][-1] = text
                else:
                    self.state["logs"].append(text)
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
                        self.state["sample_progress"] = {"percent": 0, "step": 0, "total": 4}
            elif text.startswith("Cache hit "):
                parts = text.split(None, 3)
                if len(parts) >= 3 and parts[2] in STAGE_LABELS:
                    self.state["completed_stages"][parts[2]] = {"cached": True}
            else:
                first = text.split(None, 1)[0]
                if first in STAGE_LABELS and "seconds" in text:
                    sec_m = re.search(r"'seconds':\s*([0-9.]+)", text)
                    sec = float(sec_m.group(1)) if sec_m else None
                    self.state["completed_stages"][first] = {"seconds": sec, "cached": False}

    def start(self, payload):
        with self.lock:
            if self.state["status"] == "running":
                raise RuntimeError("当前已有任务正在生成，为避免 16 GB 内存溢出，请等待完成或先停止当前任务。")

        comfy_str = (payload.get("comfy") or self.comfy or "").strip()
        models_str = (payload.get("models") or self.models or "").strip()
        if not comfy_str or not models_str:
            raise ValueError("请先填写有效的 ComfyUI 目录和模型目录")
        comfy, models = validate_paths(comfy_str, models_str)

        w = int(payload.get("width", 1344))
        h = int(payload.get("height", 768))
        n = int(payload.get("frames", 124))
        size_str = f"{w}x{h}x{n}"
        try:
            h3_run.parse_size(size_str)
        except argparse.ArgumentTypeError as exc:
            raise ValueError(str(exc)) from exc

        seed = int(payload.get("seed", 31))
        if not 0 <= seed < 2**64:
            raise ValueError("种子必须为 0 到 2^64-1 之间的整数")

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
            prompt = "Smooth natural motion. Steady camera." if first_data else h3_run.PROMPT

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        run_name = time.strftime("ui_%Y%m%d_%H%M%S")
        out_dir = self.runs_dir / run_name
        suffix = 1
        while out_dir.exists():
            run_name = time.strftime("ui_%Y%m%d_%H%M%S") + f"_{suffix}"
            out_dir = self.runs_dir / run_name
            suffix += 1

        # Stage uploaded images in a separate temp folder outside out_dir (run.py requires empty out_dir)
        upload_dir = self.runs_dir / ".ui_uploads" / run_name
        upload_dir.mkdir(parents=True, exist_ok=True)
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
            "--size", size_str,
            "--seed", str(seed),
            "--prompt", prompt,
            "--encode-device", encode_device,
        ]
        if not use_cache:
            cmd.append("--no-cache")
        if first_path:
            cmd.extend(["--first-frame", str(first_path)])
        if last_path:
            cmd.extend(["--last-frame", str(last_path)])

        stages = ["encode", "keyframes", "sample", "decode"] if first_path else ["encode", "sample", "decode"]
        with self.lock:
            self.state = {
                "status": "running",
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
                },
            }

        t = threading.Thread(target=self._run_worker, args=(cmd, run_name, out_dir), daemon=True)
        t.start()
        return run_name

    def _run_worker(self, cmd, run_name, out_dir):
        cancelled = False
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
                cancelled = self.state["status"] == "cancelled"
                self.proc = None
                elapsed = round(time.monotonic() - self.state["started_at"], 1)
                self.state["elapsed"] = elapsed
                if cancelled:
                    self.state["logs"].append("任务已手动停止。")
                elif rc == 0 and (out_dir / "video.mp4").is_file():
                    self.state["status"] = "done"
                    self.state["stage"] = None
                    self.state["stage_label"] = "已完成"
                    self.state["video_url"] = f"/api/video/{urllib.parse.quote(run_name)}"
                    self.state["logs"].append(f"生成完成，总耗时 {elapsed:.1f}s -> {out_dir / 'video.mp4'}")
                else:
                    self.state["status"] = "error"
                    self.state["error"] = f"生成进程异常退出（代码 {rc}），请查看下方日志。"
        except Exception as exc:
            with self.lock:
                self.proc = None
                if self.state["status"] != "cancelled":
                    self.state["status"] = "error"
                    self.state["error"] = str(exc)

    def cancel(self):
        with self.lock:
            proc = self.proc
            if self.state["status"] != "running" or proc is None:
                return False
            self.state["status"] = "cancelled"
            self.state["stage_label"] = "正在停止..."
            pid = proc.pid
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            proc.terminate()
        return True


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>H3-LowVRAM 本地工作台</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --panel2: #192233;
    --border: #253247;
    --text: #e8eef8;
    --muted: #8fa3bf;
    --accent: #38bdf8;
    --accent2: #22c55e;
    --danger: #ef4444;
    --warn: #f59e0b;
    --radius: 14px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: radial-gradient(circle at top left, #132035 0%, var(--bg) 52%);
    color: var(--text);
    font-family: "Segoe UI", "Microsoft YaHei UI", system-ui, -apple-system, sans-serif;
    min-height: 100vh;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 26px;
    border-bottom: 1px solid var(--border);
    background: rgba(11, 15, 23, 0.85);
    backdrop-filter: blur(10px);
    position: sticky;
    top: 0;
    z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: .3px; }
  .badge {
    font-size: 12px; padding: 3px 9px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.14); color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.3);
  }
  .status-pill {
    font-size: 12px; padding: 5px 12px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
  }
  .status-pill.running { color: var(--accent); border-color: rgba(56,189,248,.5); }
  .status-pill.done { color: var(--accent2); border-color: rgba(34,197,94,.5); }
  .status-pill.error { color: var(--danger); border-color: rgba(239,68,68,.5); }

  main {
    max-width: 1380px;
    margin: 0 auto;
    padding: 20px 24px 40px;
    display: grid;
    grid-template-columns: 460px 1fr;
    gap: 20px;
  }
  @media (max-width: 1024px) {
    main { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
  }
  .card h2 {
    margin: 0 0 14px; font-size: 14px; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: .6px;
  }
  .drop-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }
  .dropzone {
    position: relative;
    border: 1.5px dashed #334663;
    border-radius: 12px;
    background: var(--panel2);
    min-height: 150px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    text-align: center; padding: 12px; cursor: pointer;
    transition: border-color .15s, background .15s;
    overflow: hidden;
  }
  .dropzone:hover, .dropzone.dragover { border-color: var(--accent); background: #1c2a40; }
  .dropzone.disabled { opacity: .45; cursor: not-allowed; }
  .dropzone img {
    position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover;
  }
  .dropzone .placeholder { font-size: 13px; color: var(--muted); line-height: 1.5; }
  .dropzone .placeholder strong { display: block; color: var(--text); margin-bottom: 4px; }
  .dropzone .clear-btn {
    position: absolute; top: 8px; right: 8px; z-index: 2;
    background: rgba(11,15,23,.82); color: #fff; border: 1px solid rgba(255,255,255,.2);
    border-radius: 8px; padding: 3px 8px; font-size: 12px; cursor: pointer;
    display: none;
  }
  .dropzone.has-img .clear-btn { display: block; }
  .dropzone.has-img .placeholder { display: none; }
  .dropzone input[type=file] { display: none; }

  label.field { display: block; font-size: 12px; color: var(--muted); margin: 12px 0 6px; }
  textarea, input[type=text], input[type=number], select {
    width: 100%; background: var(--panel2); color: var(--text);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 11px; font-size: 13px; outline: none; font-family: inherit;
  }
  textarea:focus, input:focus, select:focus { border-color: var(--accent); }
  textarea { resize: vertical; min-height: 82px; line-height: 1.5; }

  .presets { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .chip {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 9px; font-size: 12px; cursor: pointer;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); }
  .chip.active { background: rgba(56,189,248,.16); border-color: var(--accent); color: var(--accent); }

  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .seed-wrap { display: flex; gap: 6px; }
  .seed-wrap button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 0 11px; cursor: pointer; font-size: 15px;
  }
  .seed-wrap button:hover { border-color: var(--accent); }

  details {
    margin-top: 14px; border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; background: rgba(25,34,51,.45);
  }
  summary { cursor: pointer; font-size: 13px; color: var(--muted); user-select: none; }
  .checkbox-row {
    display: flex; align-items: center; gap: 8px; margin-top: 10px; font-size: 13px;
  }
  .checkbox-row input { width: auto; }

  .actions { display: flex; gap: 10px; margin-top: 16px; }
  .btn-primary {
    flex: 1; background: linear-gradient(135deg, #0ea5e9, #2563eb);
    color: #fff; border: none; border-radius: 10px; padding: 12px 16px;
    font-size: 14px; font-weight: 600; cursor: pointer;
  }
  .btn-primary:disabled { opacity: .45; cursor: not-allowed; }
  .btn-danger {
    background: rgba(239,68,68,.15); color: #fca5a5; border: 1px solid rgba(239,68,68,.4);
    border-radius: 10px; padding: 12px 16px; font-size: 14px; cursor: pointer;
    display: none;
  }
  .btn-danger.show { display: inline-block; }
  .hint { font-size: 12px; color: var(--muted); margin-top: 8px; line-height: 1.5; }
  .err-box {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px;
    background: rgba(239,68,68,.12); border: 1px solid rgba(239,68,68,.4);
    color: #fecaca; font-size: 13px; display: none;
  }

  .right-col { display: flex; flex-direction: column; gap: 18px; }
  .video-box {
    background: #06090f; border: 1px solid var(--border); border-radius: 12px;
    aspect-ratio: 16 / 9; display: flex; align-items: center; justify-content: center;
    overflow: hidden; position: relative;
  }
  .video-box video { width: 100%; height: 100%; object-fit: contain; display: none; }
  .video-empty { color: var(--muted); font-size: 14px; text-align: center; padding: 20px; }
  .video-bar {
    display: flex; align-items: center; justify-content: space-between;
    margin-top: 10px; font-size: 13px; color: var(--muted); gap: 10px; flex-wrap: wrap;
  }
  .video-bar a, .video-bar button {
    color: var(--accent); text-decoration: none; background: var(--panel2);
    border: 1px solid var(--border); border-radius: 8px; padding: 5px 11px;
    font-size: 12px; cursor: pointer;
  }

  .stages {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px;
  }
  .stage-item {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 10px; font-size: 12px;
  }
  .stage-item .st-name { color: var(--muted); display: block; margin-bottom: 4px; }
  .stage-item .st-val { font-weight: 600; color: var(--text); }
  .stage-item.active { border-color: var(--accent); background: rgba(56,189,248,.12); }
  .stage-item.done { border-color: rgba(34,197,94,.45); }
  .stage-item.done .st-val { color: var(--accent2); }
  .progress-track {
    height: 7px; background: var(--panel2); border-radius: 999px; overflow: hidden; margin-bottom: 10px;
  }
  .progress-fill {
    height: 100%; width: 0%; background: linear-gradient(90deg, #0ea5e9, #22c55e);
    transition: width .3s ease;
  }
  pre.logs {
    margin: 0; background: #070b12; border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; height: 170px; overflow: auto;
    font-size: 12px; line-height: 1.45; color: #b9c9df;
    font-family: Consolas, "Cascadia Code", monospace;
  }

  .history-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: 10px; max-height: 260px; overflow: auto;
  }
  .hist-item {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px; cursor: pointer; transition: border-color .15s;
  }
  .hist-item:hover { border-color: var(--accent); }
  .hist-item .h-top { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }
  .hist-item .h-name { font-weight: 600; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .hist-item .h-meta { font-size: 11px; color: var(--muted); }
  .hist-item .h-prompt {
    font-size: 11px; color: #9db2ce; margin-top: 5px;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>H3-LowVRAM 本地视频工作台</h1>
    <span class="badge">8GB 显存 · 四进程隔离</span>
  </div>
  <div id="topStatus" class="status-pill">空闲 · 就绪</div>
</header>

<main>
  <section class="card">
    <h2>1. 输入素材与参数</h2>
    <div class="drop-grid">
      <div id="firstZone" class="dropzone" onclick="document.getElementById('firstFile').click()">
        <input id="firstFile" type="file" accept="image/png,image/jpeg,image/webp">
        <button type="button" class="clear-btn" onclick="clearImg(event,'first')">清除</button>
        <img id="firstPreview" alt="">
        <div class="placeholder"><strong>首帧图片（可选）</strong>拖拽或点击选择<br>不选则纯文生视频</div>
      </div>
      <div id="lastZone" class="dropzone disabled" onclick="if(!this.classList.contains('disabled')) document.getElementById('lastFile').click()">
        <input id="lastFile" type="file" accept="image/png,image/jpeg,image/webp">
        <button type="button" class="clear-btn" onclick="clearImg(event,'last')">清除</button>
        <img id="lastPreview" alt="">
        <div class="placeholder"><strong>尾帧图片（可选）</strong>需先选首帧<br>用于首尾帧衔接</div>
      </div>
    </div>

    <label class="field" for="prompt">提示词（描述画面动作、运镜与变化，建议英文）</label>
    <textarea id="prompt" placeholder="例如：A green leaf falls onto the clear pond, sending circular ripples across the surface. Fixed camera."></textarea>

    <label class="field">快捷尺寸预设</label>
    <div class="presets" id="presets">
      <button type="button" class="chip" data-w="512" data-h="288" data-n="39">快速预览 512×288·39帧</button>
      <button type="button" class="chip active" data-w="1344" data-h="768" data-n="124">高清横屏 1344×768·124帧</button>
      <button type="button" class="chip" data-w="768" data-h="1344" data-n="124">高清竖屏 768×1344·124帧</button>
      <button type="button" class="chip" data-w="960" data-h="544" data-n="124">中清横屏 960×544·124帧</button>
      <button type="button" class="chip" data-w="320" data-h="192" data-n="5">极速连通 320×192·5帧</button>
    </div>

    <div class="row3">
      <div>
        <label class="field" for="width">宽（32倍数）</label>
        <input id="width" type="number" step="32" min="32" max="1344" value="1344">
      </div>
      <div>
        <label class="field" for="height">高（32倍数）</label>
        <input id="height" type="number" step="32" min="32" max="1344" value="768">
      </div>
      <div>
        <label class="field" for="frames">帧数（24fps）</label>
        <select id="frames">
          <option value="5">5 帧 (0.2s)</option>
          <option value="22">22 帧 (0.9s)</option>
          <option value="39">39 帧 (1.6s)</option>
          <option value="56">56 帧 (2.3s)</option>
          <option value="73">73 帧 (3.0s)</option>
          <option value="90">90 帧 (3.8s)</option>
          <option value="107">107 帧 (4.5s)</option>
          <option value="124" selected>124 帧 (5.17s)</option>
        </select>
      </div>
    </div>

    <div class="row2">
      <div>
        <label class="field" for="seed">随机种子</label>
        <div class="seed-wrap">
          <input id="seed" type="number" min="0" value="31">
          <button type="button" title="随机种子" onclick="randomSeed()">🎲</button>
        </div>
      </div>
      <div>
        <label class="field" for="encodeDevice">图文编码设备</label>
        <select id="encodeDevice">
          <option value="gpu" selected>GPU 分层（推荐，快11×）</option>
          <option value="cpu">CPU 回退（极省显存）</option>
        </select>
      </div>
    </div>

    <label class="checkbox-row">
      <input id="useCache" type="checkbox" checked>
      <span>启用跨任务缓存（同图同词换种子自动秒跳编码）</span>
    </label>

    <details>
      <summary>环境与模型路径设置（已自动读取）</summary>
      <label class="field" for="comfyPath">ComfyUI 目录（含 nodes.py）</label>
      <input id="comfyPath" type="text" placeholder="例如 D:\ComfyUI">
      <label class="field" for="modelsPath">H3 模型根目录（含 4 个权重子目录）</label>
      <input id="modelsPath" type="text" placeholder="例如 D:\H3\models">
    </details>

    <div id="errBox" class="err-box"></div>
    <div class="actions">
      <button id="startBtn" type="button" class="btn-primary" onclick="startJob()">开始生成视频</button>
      <button id="stopBtn" type="button" class="btn-danger" onclick="stopJob()">停止任务</button>
    </div>
    <p class="hint">提示：768p 高清运行约需 8–9 分钟，请尽量关闭 ComfyUI 桌面端和其他耗显存程序，避免并发。输入图片会自动按比例居中裁切。</p>
  </section>

  <section class="right-col">
    <div class="card">
      <h2>2. 视频预览</h2>
      <div class="video-box">
        <video id="player" controls loop playsinline></video>
        <div id="videoEmpty" class="video-empty">生成完成后将在此自动播放预览<br>也可以点击下方历史记录查看以往成片</div>
      </div>
      <div class="video-bar">
        <span id="videoMeta">尚未选择视频</span>
        <div style="display:flex;gap:8px;">
          <a id="downloadLink" style="display:none;" download>下载 MP4</a>
          <button type="button" onclick="openRunsFolder()">打开 runs 文件夹</button>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>3. 实时进度与日志 <span id="elapsedLabel" style="float:right;color:var(--accent);font-weight:500;"></span></h2>
      <div class="stages" id="stageCards">
        <div class="stage-item" data-stage="encode"><span class="st-name">1. 图文编码</span><span class="st-val">等待</span></div>
        <div class="stage-item" data-stage="keyframes"><span class="st-name">2. 关键帧 VAE</span><span class="st-val">按需</span></div>
        <div class="stage-item" data-stage="sample"><span class="st-name">3. 主模型采样</span><span class="st-val">等待</span></div>
        <div class="stage-item" data-stage="decode"><span class="st-name">4. 解码导出</span><span class="st-val">等待</span></div>
      </div>
      <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>
      <pre id="logs" class="logs">工作台已就绪，点击左侧「开始生成视频」启动任务。</pre>
    </div>

    <div class="card">
      <h2>4. 历史成片（runs/） <button type="button" class="chip" style="float:right;margin-top:-4px;" onclick="loadHistory()">刷新</button></h2>
      <div id="historyGrid" class="history-grid"></div>
    </div>
  </section>
</main>

<script>
const state = { firstData: "", lastData: "", lastDoneRun: null };

function showError(msg) {
  const el = document.getElementById("errBox");
  if (!msg) { el.style.display = "none"; el.textContent = ""; return; }
  el.textContent = msg; el.style.display = "block";
}

function randomSeed() {
  document.getElementById("seed").value = Math.floor(Math.random() * 1000000000);
}

function updateLastZoneState() {
  const lz = document.getElementById("lastZone");
  if (state.firstData) {
    lz.classList.remove("disabled");
  } else {
    lz.classList.add("disabled");
    state.lastData = "";
    lz.classList.remove("has-img");
    document.getElementById("lastPreview").removeAttribute("src");
    document.getElementById("lastFile").value = "";
  }
}

function loadImageFile(file, which) {
  if (!file) return;
  if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
    showError("仅支持静态 PNG / JPEG / WebP 图片");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    showError("");
    if (which === "first") {
      state.firstData = reader.result;
      document.getElementById("firstPreview").src = reader.result;
      document.getElementById("firstZone").classList.add("has-img");
    } else {
      state.lastData = reader.result;
      document.getElementById("lastPreview").src = reader.result;
      document.getElementById("lastZone").classList.add("has-img");
    }
    updateLastZoneState();
  };
  reader.readAsDataURL(file);
}

function clearImg(ev, which) {
  ev.stopPropagation();
  if (which === "first") {
    state.firstData = "";
    document.getElementById("firstPreview").removeAttribute("src");
    document.getElementById("firstZone").classList.remove("has-img");
    document.getElementById("firstFile").value = "";
  } else {
    state.lastData = "";
    document.getElementById("lastPreview").removeAttribute("src");
    document.getElementById("lastZone").classList.remove("has-img");
    document.getElementById("lastFile").value = "";
  }
  updateLastZoneState();
}

["first", "last"].forEach(which => {
  const input = document.getElementById(which + "File");
  const zone = document.getElementById(which + "Zone");
  input.addEventListener("change", () => loadImageFile(input.files[0], which));
  zone.addEventListener("dragover", e => {
    e.preventDefault();
    if (!zone.classList.contains("disabled")) zone.classList.add("dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", e => {
    e.preventDefault();
    zone.classList.remove("dragover");
    if (!zone.classList.contains("disabled") && e.dataTransfer.files[0]) {
      loadImageFile(e.dataTransfer.files[0], which);
    }
  });
});

document.querySelectorAll("#presets .chip").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#presets .chip").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("width").value = btn.dataset.w;
    document.getElementById("height").value = btn.dataset.h;
    document.getElementById("frames").value = btn.dataset.n;
  });
});

function playVideo(url, label) {
  const player = document.getElementById("player");
  const empty = document.getElementById("videoEmpty");
  const dl = document.getElementById("downloadLink");
  player.src = url + "?t=" + Date.now();
  player.style.display = "block";
  empty.style.display = "none";
  player.play().catch(() => {});
  document.getElementById("videoMeta").textContent = label || url;
  dl.href = url;
  dl.style.display = "inline-block";
}

async function startJob() {
  showError("");
  const w = Number(document.getElementById("width").value);
  const h = Number(document.getElementById("height").value);
  const n = Number(document.getElementById("frames").value);
  if (w % 32 !== 0 || h % 32 !== 0 || w * h > 1344 * 768 || w < 32 || h < 32) {
    showError("宽高必须是 32 的倍数，且总面积不超过 1344×768");
    return;
  }
  const payload = {
    comfy: document.getElementById("comfyPath").value.trim(),
    models: document.getElementById("modelsPath").value.trim(),
    width: w, height: h, frames: n,
    seed: Number(document.getElementById("seed").value || 31),
    prompt: document.getElementById("prompt").value,
    encode_device: document.getElementById("encodeDevice").value,
    use_cache: document.getElementById("useCache").checked,
    first_frame: state.firstData,
    last_frame: state.lastData,
  };
  document.getElementById("startBtn").disabled = true;
  try {
    const res = await fetch("/api/start", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "启动失败");
      document.getElementById("startBtn").disabled = false;
      return;
    }
    pollStatus();
  } catch (e) {
    showError("请求失败：" + e.message);
    document.getElementById("startBtn").disabled = false;
  }
}

async function stopJob() {
  if (!confirm("确认强制停止当前正在生成的任务？")) return;
  await fetch("/api/cancel", { method: "POST" });
  pollStatus();
}

async function openRunsFolder() {
  await fetch("/api/open-runs", { method: "POST" });
}

function fmtSec(s) {
  if (s == null) return "";
  const m = Math.floor(s / 60);
  const r = Math.round(s % 60);
  return m > 0 ? `${m}分${r}秒` : `${s.toFixed(1)}秒`;
}

function renderStatus(d) {
  const pill = document.getElementById("topStatus");
  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  pill.className = "status-pill " + d.status;
  if (d.status === "running") {
    pill.textContent = "生成中 · " + (d.stage_label || "");
    startBtn.disabled = true;
    stopBtn.classList.add("show");
  } else if (d.status === "done") {
    pill.textContent = "已完成 · " + fmtSec(d.elapsed);
    startBtn.disabled = false;
    stopBtn.classList.remove("show");
  } else if (d.status === "error") {
    pill.textContent = "执行出错";
    startBtn.disabled = false;
    stopBtn.classList.remove("show");
    showError(d.error || "执行失败");
  } else if (d.status === "cancelled") {
    pill.textContent = "已停止";
    startBtn.disabled = false;
    stopBtn.classList.remove("show");
  } else {
    pill.textContent = "空闲 · 就绪";
    startBtn.disabled = false;
    stopBtn.classList.remove("show");
  }

  document.getElementById("elapsedLabel").textContent = d.elapsed ? "已耗时 " + fmtSec(d.elapsed) : "";

  const activeStages = d.stages || [];
  let pct = 0;
  document.querySelectorAll("#stageCards .stage-item").forEach(card => {
    const st = card.dataset.stage;
    card.classList.remove("active", "done");
    const val = card.querySelector(".st-val");
    if (d.completed_stages && d.completed_stages[st]) {
      card.classList.add("done");
      const info = d.completed_stages[st];
      val.textContent = info.cached ? "缓存秒命中" : (info.seconds != null ? info.seconds + "s" : "完成");
    } else if (d.status === "running" && d.stage === st) {
      card.classList.add("active");
      if (st === "sample" && d.sample_progress) {
        val.textContent = `步 ${d.sample_progress.step}/${d.sample_progress.total} (${d.sample_progress.percent}%)`;
      } else {
        val.textContent = "运行中...";
      }
    } else if (activeStages.length && !activeStages.includes(st)) {
      val.textContent = "跳过";
    } else {
      val.textContent = d.status === "done" ? "完成" : "等待";
    }
  });

  if (d.status === "done") {
    pct = 100;
  } else if (d.status === "running") {
    const comp = d.completed_stages || {};
    if (comp.decode) pct = 100;
    else if (d.stage === "decode") pct = 92;
    else if (d.stage === "sample") {
      const sp = d.sample_progress ? d.sample_progress.percent : 0;
      pct = 15 + Math.round(sp * 0.75);
    } else if (d.stage === "keyframes") pct = 12;
    else pct = 5;
  }
  document.getElementById("progressFill").style.width = pct + "%";

  if (d.logs && d.logs.length) {
    const pre = document.getElementById("logs");
    const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    pre.textContent = d.logs.join("\n");
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  }

  if (d.status === "done" && d.video_url && state.lastDoneRun !== d.run_name) {
    state.lastDoneRun = d.run_name;
    playVideo(d.video_url, `${d.run_name} · 总耗时 ${fmtSec(d.elapsed)}`);
    loadHistory();
  }
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const cp = document.getElementById("comfyPath");
    const mp = document.getElementById("modelsPath");
    if (!cp.value && data.comfy) cp.value = data.comfy;
    if (!mp.value && data.models) mp.value = data.models;
    renderStatus(data);
  } catch (_) {}
}

async function loadHistory() {
  try {
    const res = await fetch("/api/history");
    const items = await res.json();
    const grid = document.getElementById("historyGrid");
    if (!items.length) {
      grid.innerHTML = '<div style="color:var(--muted);font-size:13px;">暂无已生成的视频</div>';
      return;
    }
    grid.innerHTML = "";
    items.forEach(it => {
      const div = document.createElement("div");
      div.className = "hist-item";
      const sz = it.size && it.size.length === 3 ? `${it.size[0]}×${it.size[1]}·${it.size[2]}帧` : "";
      const sec = it.seconds ? fmtSec(it.seconds) : "";
      div.innerHTML = `
        <div class="h-top"><span class="h-name">${it.name}</span><span style="color:var(--accent)">${it.mode}</span></div>
        <div class="h-meta">${sz} ${sec ? "· " + sec : ""}</div>
        <div class="h-prompt"></div>
      `;
      div.querySelector(".h-prompt").textContent = it.prompt || "";
      div.addEventListener("click", () => {
        playVideo(it.url, `${it.name} · ${it.mode} · ${sz} ${sec ? "· " + sec : ""}`);
        if (it.prompt) document.getElementById("prompt").value = it.prompt;
        if (it.seed != null) document.getElementById("seed").value = it.seed;
      });
      grid.appendChild(div);
    });
  } catch (_) {}
}

pollStatus();
loadHistory();
setInterval(pollStatus, 1200);
</script>
</body>
</html>
"""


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
            if origin:
                orig_host = (urllib.parse.urlparse(origin).hostname or "").lower()
                if orig_host not in ("127.0.0.1", "localhost"):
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
            if path == "/" or path == "/index.html":
                body = HTML_PAGE.encode("utf8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, manager.snapshot())
                return
            if path == "/api/history":
                self._send_json(HTTPStatus.OK, scan_history(manager.runs_dir))
                return
            if path.startswith("/api/video/"):
                run_name = urllib.parse.unquote(path[len("/api/video/"):])
                if not SAFE_NAME_RE.match(run_name):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid run name")
                    return
                video = (manager.runs_dir / run_name / "video.mp4").resolve()
                try:
                    video.relative_to(manager.runs_dir.resolve())
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                if not video.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._serve_file_with_range(video)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def _serve_file_with_range(self, file_path):
            size = file_path.stat().st_size
            ctype = mimetypes.guess_type(str(file_path))[0] or "video/mp4"
            range_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            status = HTTPStatus.OK
            if range_hdr and range_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
                if m:
                    if m.group(1):
                        start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                    if start <= end < size:
                        status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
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
                    self.wfile.write(chunk)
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
                except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            if path == "/api/cancel":
                stopped = manager.cancel()
                self._send_json(HTTPStatus.OK, {"ok": True, "stopped": stopped})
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

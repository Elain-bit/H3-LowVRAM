"""Local stdio MCP server for H3-LowVRAM. Uses Python stdlib only and delegates GPU stages to run.py."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import run as h3_run
import webui as h3_web
from render_options import RECIPES, default_prompt, render_flags

HERE = Path(__file__).resolve().parent
SERVER_NAME = "h3-lowvram"
SERVER_VERSION = "0.2.0"
SUPPORTED_PROTOCOLS = ("2025-03-26", "2024-11-05")
LOCK_FILE = h3_web.RUNS_DIR / ".active_job.lock"


def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        handle = ct.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ct.c_ulong()
            if ct.windll.kernel32.GetExitCodeProcess(handle, ct.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return False
        finally:
            ct.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_active_lock(lock_file=LOCK_FILE):
    if not lock_file.is_file():
        return None
    try:
        data = json.loads(lock_file.read_text(encoding="utf8"))
        if _pid_alive(data.get("pid")):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    try:
        lock_file.unlink(missing_ok=True)
    except OSError:
        pass
    return None


def _write_active_lock(pid, run_name, lock_file=LOCK_FILE):
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = lock_file.with_suffix(".lock.tmp")
    tmp.write_text(json.dumps({"pid": pid, "run_name": run_name, "started": int(time.time())}), encoding="utf8")
    tmp.replace(lock_file)


def _clear_active_lock(pid, lock_file=LOCK_FILE):
    try:
        if lock_file.is_file():
            data = json.loads(lock_file.read_text(encoding="utf8"))
            if data.get("pid") == pid:
                lock_file.unlink(missing_ok=True)
    except (OSError, json.JSONDecodeError):
        pass


class MCPJobRunner:
    """Single-job async runner for MCP tool calls, mirroring webui.JobManager with local file paths."""

    def __init__(self, comfy="", models="", runs_dir=None):
        self.lock = threading.Lock()
        self.comfy = comfy
        self.models = models
        self.runs_dir = Path(runs_dir) if runs_dir else h3_web.RUNS_DIR
        self.lock_file = self.runs_dir / ".active_job.lock"
        self.proc = None
        self.done_event = threading.Event()
        self.done_event.set()
        self.state = {
            "status": "idle",
            "run_name": None,
            "output_dir": None,
            "video_path": None,
            "stage": None,
            "stages": [],
            "completed_stages": {},
            "sample_progress": None,
            "started_at": None,
            "elapsed_seconds": 0.0,
            "error": None,
            "logs": [],
        }

    def snapshot(self):
        with self.lock:
            snap = dict(self.state)
            snap["logs"] = list(self.state["logs"][-60:])
            snap["completed_stages"] = dict(self.state["completed_stages"])
            if snap["status"] == "running" and snap["started_at"] is not None:
                snap["elapsed_seconds"] = round(time.monotonic() - snap["started_at"], 1)
            snap.pop("started_at", None)
            if snap["status"] != "running":
                ext = _read_active_lock(self.lock_file)
                if ext:
                    snap["external_active_job"] = ext
            return snap

    def _append_log(self, line):
        text = line.rstrip("\r\n")
        if not text:
            return
        with self.lock:
            if h3_web.update_sample_progress(self.state, text):
                return
            self.state["logs"].append(text)
            if len(self.state["logs"]) > 200:
                self.state["logs"] = self.state["logs"][-200:]
            if text.startswith("Running "):
                st = text.split(None, 1)[1].strip()
                if st in h3_web.STAGE_LABELS:
                    self.state["stage"] = st
                    if st == "sample":
                        self.state["sample_progress"] = {"percent": 0, "step": 0, "total": RECIPES[self.state.get("profile", "standard")].steps}
            elif text.startswith("Cache hit "):
                parts = text.split(None, 3)
                if len(parts) >= 3 and parts[2] in h3_web.STAGE_LABELS:
                    self.state["completed_stages"][parts[2]] = {"cached": True}
            else:
                first = text.split(None, 1)[0]
                if first in h3_web.STAGE_LABELS and "seconds" in text:
                    sec_m = re.search(r"'seconds':\s*([0-9.]+)", text)
                    sec = float(sec_m.group(1)) if sec_m else None
                    self.state["completed_stages"][first] = {"seconds": sec, "cached": False}

    def check_environment(self, verify=False):
        if not self.comfy or not self.models:
            raise ValueError("ComfyUI or models directory is not configured (set webui.local.json or H3_COMFY/H3_MODELS)")
        comfy, models = h3_web.validate_paths(self.comfy, self.models)
        cmd = [sys.executable, "-u", str(HERE / "run.py"), "--comfy", str(comfy), "--models", str(models), "--check"]
        if verify:
            cmd.append("--verify")
        out = subprocess.check_output(cmd, cwd=str(HERE), stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace")
        return {
            "ok": True,
            "comfy": str(comfy),
            "models": str(models),
            "runs_dir": str(self.runs_dir),
            "runtime": out.strip(),
            "active_job": self.snapshot()["status"] == "running" or (_read_active_lock(self.lock_file) is not None),
        }

    def start(self, args):
        with self.lock:
            if self.state["status"] == "running":
                raise RuntimeError(f"Another job is already running ({self.state['run_name']}). Wait or cancel it first to avoid OOM.")
        ext = _read_active_lock(self.lock_file)
        if ext:
            raise RuntimeError(f"Another H3-LowVRAM job is running in PID {ext['pid']} ({ext.get('run_name')}). Wait for it to finish.")

        if not self.comfy or not self.models:
            raise ValueError("ComfyUI or models directory is not configured")
        args, source = h3_web.resolve_export(self.runs_dir, args)
        recover = bool(args.get("recover_run"))
        comfy, models = h3_web.validate_paths(self.comfy, self.models, decode_only=bool(args.get("from_run")))

        width = int(args.get("width", 1344))
        height = int(args.get("height", 768))
        frames = int(args.get("frames", 124))
        size_str = f"{width}x{height}x{frames}"
        try:
            h3_run.parse_size(size_str)
        except argparse.ArgumentTypeError as exc:
            raise ValueError(str(exc)) from exc

        seed = int(args.get("seed", 31))
        if not 0 <= seed < 2**64:
            raise ValueError("seed must be uint64 (0 <= seed < 2^64)")

        encode_device = args.get("encode_device", "gpu")
        if encode_device not in ("gpu", "cpu"):
            raise ValueError("encode_device must be 'gpu' or 'cpu'")
        use_cache = bool(args.get("use_cache", True))

        first_str = (args.get("first_frame") or "").strip()
        last_str = (args.get("last_frame") or "").strip()
        if last_str and not first_str:
            raise ValueError("last_frame requires first_frame")
        first_path = None
        last_path = None
        for label, raw_p in (("first_frame", first_str), ("last_frame", last_str)):
            if not raw_p:
                continue
            p = Path(raw_p).expanduser().resolve()
            if not p.is_file():
                raise ValueError(f"{label} file not found: {p}")
            from PIL import Image
            try:
                with Image.open(p, formats=["PNG", "JPEG", "WEBP"]) as im:
                    if getattr(im, "is_animated", False):
                        raise ValueError(f"{label} must be a still image")
                    im.verify()
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                raise ValueError(f"Invalid {label} image: {exc}") from exc
            if label == "first_frame":
                first_path = p
            else:
                last_path = p

        prompt = (args.get("prompt") or "").strip()
        if not prompt:
            prompt = default_prompt(int(bool(first_path)) + int(bool(last_path)))
        flags = render_flags(args)

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        req_name = (args.get("out_name") or "").strip()
        if recover:
            run_name, out_dir = source.name, source
        elif req_name:
            if not h3_web.SAFE_NAME_RE.match(req_name):
                raise ValueError("out_name may only contain letters, digits, dot, underscore, hyphen")
            run_name = req_name
            out_dir = self.runs_dir / run_name
            if out_dir.exists() and any(out_dir.iterdir()):
                raise ValueError(f"Output directory already exists and is non-empty: {out_dir}")
        else:
            run_name = time.strftime("mcp_%Y%m%d_%H%M%S")
            out_dir = self.runs_dir / run_name
            suffix = 1
            while out_dir.exists():
                run_name = time.strftime("mcp_%Y%m%d_%H%M%S") + f"_{suffix}"
                out_dir = self.runs_dir / run_name
                suffix += 1

        cmd = [
            sys.executable, "-u", str(HERE / "run.py"),
            "--comfy", str(comfy),
            "--models", str(models),
            "--out", str(out_dir),
            *flags,
        ]
        if recover:
            cmd.extend(["--recover-run", str(source)])
        elif args.get("variant_of"):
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
        self.done_event.clear()
        with self.lock:
            self.state = {
                "status": "running",
                "run_name": run_name,
                "output_dir": str(out_dir),
                "profile": args.get("profile", "standard"),
                "video_path": None,
                "stage": stages[0],
                "stages": stages,
                "completed_stages": {},
                "sample_progress": None,
                "started_at": time.monotonic(),
                "elapsed_seconds": 0.0,
                "error": None,
                "logs": [f"Started {run_name} ({size_str}, seed={seed}, encode={encode_device}, cache={'on' if use_cache else 'off'})"],
            }

        t = threading.Thread(target=self._worker, args=(cmd, run_name, out_dir), daemon=True)
        t.start()

        wait_sec = max(0.0, min(float(args.get("wait_seconds", 0) or 0), 300.0))
        if wait_sec > 0:
            self.done_event.wait(timeout=wait_sec)

        snap = self.snapshot()
        snap["expected_video_path"] = str(out_dir / "video.mp4")
        return snap

    def _worker(self, cmd, run_name, out_dir):
        pid = None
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
            pid = proc.pid
            _write_active_lock(pid, run_name, self.lock_file)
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
                self.state["elapsed_seconds"] = elapsed
                if cancelled:
                    self.state["logs"].append("Job cancelled.")
                elif rc == 0 and (out_dir / "video.mp4").is_file():
                    self.state["status"] = "done"
                    self.state["stage"] = None
                    self.state["video_path"] = str(out_dir / "video.mp4")
                    self.state["logs"].append(f"Done in {elapsed:.1f}s -> {out_dir / 'video.mp4'}")
                else:
                    self.state["status"] = "error"
                    self.state["error"] = f"run.py exited with code {rc}"
        except Exception as exc:
            with self.lock:
                self.proc = None
                if self.state["status"] != "cancelled":
                    self.state["status"] = "error"
                    self.state["error"] = str(exc)
        finally:
            if pid is not None:
                _clear_active_lock(pid, self.lock_file)
            self.done_event.set()

    def wait_status(self, wait_seconds=0):
        w = max(0.0, min(float(wait_seconds or 0), 60.0))
        if w > 0:
            self.done_event.wait(timeout=w)
        return self.snapshot()

    def cancel(self):
        with self.lock:
            proc = self.proc
            if self.state["status"] != "running" or proc is None:
                return {"stopped": False, "status": self.state["status"]}
            self.state["status"] = "cancelled"
            pid = proc.pid
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            proc.terminate()
        _clear_active_lock(pid, self.lock_file)
        return {"stopped": True, "pid": pid}

    def list_videos(self, limit=20):
        lim = max(1, min(int(limit or 20), 100))
        items = h3_web.scan_history(self.runs_dir, limit=lim)
        out = []
        for it in items:
            out.append({
                "name": it["name"],
                "video_path": str((self.runs_dir / it["name"] / "video.mp4").resolve()),
                "mode": it["mode"],
                "size": it["size"],
                "delivery": it["delivery"],
                "profile": it["profile"],
                "can_export": it["can_export"],
                "can_variant": it["can_variant"],
                "crf": it["crf"],
                "upscale": it["upscale"],
                "seed": it["seed"],
                "prompt": it["prompt"],
                "seconds": it["seconds"],
                "stages": it["stages"],
                "bytes": it["bytes"],
            })
        return out


TOOLS = [
    {
        "name": "h3_check_environment",
        "description": "Verify local MiniMax H3-LowVRAM ComfyUI path, 4 pinned model weights, CUDA GPU availability, and whether any generation job is currently running.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "verify": {
                    "type": "boolean",
                    "description": "If true, compute SHA-256 across all 41.43 GB model weights (slow). Default false checks file sizes.",
                    "default": False,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_start_generation",
        "description": (
            "Start a local MiniMax H3 silent MP4 generation job on an 8 GB VRAM / 16 GB RAM machine "
            "(supports text-to-video, single first-frame I2V, and first+last frame I2V). "
            "Runs asynchronously in isolated subprocesses. Chinese prompts are supported locally. "
            "Poll progress with h3_job_status. Only one job may run at a time."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "可直接输入中文，描述主体、动作、运镜与光线。"},
                "profile": {"type": "string", "enum": list(RECIPES), "default": "standard",
                            "description": "标准 4 步、实验快速、精细 6 步或原版 20 步。"},
                "upscale": {"type": "boolean", "default": False, "description": "将 768p 等比放大并裁切到 1080p。"},
                "crf": {"type": "integer", "minimum": 10, "maximum": 23, "description": "编码压缩程度，数值越小压缩越少。"},
                "first_frame": {"type": "string", "description": "Optional local path to starting still image (PNG/JPEG/WebP)."},
                "last_frame": {"type": "string", "description": "Optional local path to ending still image (PNG/JPEG/WebP). Requires first_frame."},
                "width": {"type": "integer", "description": "Video width, multiple of 32 up to 1344x768 area or 1920x1080 / 1080x1920.", "default": 1344},
                "height": {"type": "integer", "description": "Video height, multiple of 32 up to 1344x768 area or 1920x1080 / 1080x1920.", "default": 768},
                "frames": {
                    "type": "integer",
                    "description": "Frame count at 24 fps. Must be one of 5, 22, 39, 56, 73, 90, 107, 124 (124 = 5.17s).",
                    "enum": [5, 22, 39, 56, 73, 90, 107, 124],
                    "default": 124,
                },
                "seed": {"type": "integer", "description": "Random uint64 seed.", "default": 31},
                "encode_device": {"type": "string", "enum": ["gpu", "cpu"], "description": "Text/vision encoder device. Default 'gpu' (~11x faster).", "default": "gpu"},
                "use_cache": {"type": "boolean", "description": "Reuse matching stages including MP4. Change seed for variations.", "default": True},
                "cache_frames": {"type": "boolean", "description": "Keep up to 1 GiB of recent raw frames for lossless re-export.", "default": True},
                "from_run": {"type": "string", "description": "Name of a local run to re-export. Omit all input, size, seed and profile fields. Only export options can change."},
                "recover_run": {"type": "string", "description": "Resume an interrupted run in place by name from h3_list_videos. Do not supply generation or export parameters."},
                "variant_of": {"type": "string", "description": "Reuse the original prompt and image features from a local run. Change seed or profile without uploading images. Omit prompt, images, size and encode_device."},
                "out_name": {"type": "string", "description": "Optional safe folder name under runs/ (auto-generated if omitted)."},
                "wait_seconds": {"type": "number", "description": "Optional seconds (0..300) to wait before returning initial status. Default 0 (return immediately).", "default": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_job_status",
        "description": "Check the status, active stage, sampling step progress, elapsed seconds, recent logs, and output video_path of the current or most recent H3-LowVRAM job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "wait_seconds": {"type": "number", "description": "Optional seconds (0..60) to wait for job completion before returning status.", "default": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_cancel_job",
        "description": "Force-stop the currently running H3-LowVRAM generation job and its child worker process.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_list_videos",
        "description": "List completed MP4 videos in the local H3-LowVRAM runs/ directory with paths, sizes, prompts, seeds, and stage timings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Max number of recent videos to return (1..100).", "default": 20},
            },
            "additionalProperties": False,
        },
    },
]


class MCPServer:
    def __init__(self, runner):
        self.runner = runner

    def handle_message(self, msg):
        if not isinstance(msg, dict):
            return self._error(None, -32600, "Invalid Request")
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # Notifications have no id and require no response
        if req_id is None:
            return None

        if method == "initialize":
            req_ver = params.get("protocolVersion")
            proto = req_ver if req_ver in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0]
            return self._result(req_id, {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            })
        if method == "ping":
            return self._result(req_id, {})
        if method == "tools/list":
            return self._result(req_id, {"tools": TOOLS})
        if method == "resources/list":
            return self._result(req_id, {"resources": []})
        if method == "prompts/list":
            return self._result(req_id, {"prompts": []})
        if method == "tools/call":
            return self._call_tool(req_id, params)
        return self._error(req_id, -32601, f"Method not found: {method}")

    def _call_tool(self, req_id, params):
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "h3_check_environment":
                data = self.runner.check_environment(verify=bool(args.get("verify", False)))
            elif name == "h3_start_generation":
                data = self.runner.start(args)
            elif name == "h3_job_status":
                data = self.runner.wait_status(args.get("wait_seconds", 0))
            elif name == "h3_cancel_job":
                data = self.runner.cancel()
            elif name == "h3_list_videos":
                data = {"videos": self.runner.list_videos(args.get("limit", 20)),
                        "interrupted": h3_web.interrupted_runs(self.runner.runs_dir)}
            else:
                return self._error(req_id, -32602, f"Unknown tool: {name}")
            return self._result(req_id, {
                "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
                "isError": False,
            })
        except Exception as exc:
            return self._result(req_id, {
                "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                "isError": True,
            })

    @staticmethod
    def _result(req_id, result):
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id, code, message):
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _read_message(stream):
    while True:
        line = stream.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf8")), True
        return json.loads(stripped.decode("utf8")), False


def _write_message(stream, obj, use_header=False):
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    if use_header:
        stream.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(server, stdin=None, stdout=None):
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    while True:
        try:
            msg, use_header = _read_message(in_stream)
        except json.JSONDecodeError as exc:
            _write_message(out_stream, MCPServer._error(None, -32700, f"Parse error: {exc}"), False)
            continue
        if msg is None:
            break
        resp = server.handle_message(msg)
        if resp is not None:
            _write_message(out_stream, resp, use_header=use_header)


def main():
    saved = h3_web.load_local_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", default=os.environ.get("H3_COMFY") or saved.get("comfy", ""))
    p.add_argument("--models", default=os.environ.get("H3_MODELS") or saved.get("models", ""))
    args = p.parse_args()

    runner = MCPJobRunner(comfy=args.comfy, models=args.models, runs_dir=h3_web.RUNS_DIR)
    server = MCPServer(runner)
    try:
        serve_stdio(server)
    finally:
        runner.cancel()


if __name__ == "__main__":
    main()

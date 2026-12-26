"""The same RGB24 -> H.264 pipeline for live VAE frames and lossless re-exports."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile

from render_options import RECIPES, canvas, video_filters


def frame_bytes(job):
    width, height, count = canvas(job["size"])
    return width * height * count * 3


def ffmpeg_args(job, output, source="pipe:0"):
    width, height, count = canvas(job["size"])
    recipe = RECIPES[job.get("profile", "standard")]
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-framerate", "24", "-i", str(source)]
    filters = video_filters(job["size"], job.get("upscale", False))
    if filters:
        cmd += ["-vf", filters]
    return cmd + ["-frames:v", str(count), "-an", "-c:v", "libx264", "-crf",
                  str(job.get("crf", recipe.crf)), "-pix_fmt", "yuv420p", "-movflags",
                  "+faststart", str(output)]


def export_cached(job, frames, output):
    if frames.stat().st_size != frame_bytes(job):
        raise ValueError("原始帧缓存与画布尺寸不符")
    pending = output.with_name("pending.mp4")
    try:
        subprocess.run(ffmpeg_args(job, pending, frames), check=True)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def frame_spool(cache, job):
    """Reserve a unique temporary name. Never make a render depend on caching."""
    path = None
    if cache:
        try:
            folder = cache / "frames"
            folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(folder).free > frame_bytes(job) + 2 * 1024**3:
                with tempfile.NamedTemporaryFile(dir=folder, prefix=".h3-", suffix=".rgb",
                                                 delete=False) as f:
                    path = Path(f.name)
            else:
                print("可用空间较少，本次不保存原始帧缓存。", flush=True)
        except OSError as exc:
            print(f"原始帧缓存不可用，继续导出。{exc}", flush=True)
    try:
        yield path
    finally:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


@contextmanager
def frame_sink(path):
    """Write exactly the same bytes as the FFmpeg pipe, in a single pass."""
    stream = None
    try:
        if path:
            try:
                stream = open(path, "wb", buffering=0)
            except OSError as exc:
                print(f"跳过本次原始帧缓存。{exc}", flush=True)

        def write(pixels):
            nonlocal stream
            if stream is None:
                return
            try:
                if stream.write(pixels) != pixels.nbytes:
                    raise OSError("incomplete RGB frame")
            except OSError as exc:
                print(f"原始帧未完整写入，继续导出视频。{exc}", flush=True)
                stream.close()
                stream = None
        yield write
    finally:
        if stream is not None:
            stream.close()

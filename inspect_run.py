"""Read-only audit for H3 runs. No model, network access, or GPU required."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageOps

from render_options import RECIPES, canvas, export_size
from run import digest, video_check


def _reference(image_path, size, target):
    w, h, _ = canvas(size)
    with Image.open(image_path) as img:
        frame = ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), (w, h),
                             method=Image.Resampling.LANCZOS)
    return np.asarray(ImageOps.fit(frame, target, method=Image.Resampling.LANCZOS), dtype=np.float32)


def inspect(folder, references=()):
    """Measure at most 124 frames at 320 pixels on the long side.

    Only use endpoint error to compare runs with the same source and aspect.
    Consecutive-frame differences describe motion, including any flicker.
    """
    job = json.loads((folder / "job.json").read_text(encoding="utf8"))
    size = job["size"]
    w, h, n = export_size(size, job.get("upscale", False))
    path = folder / "video.mp4"
    video_check(path, (w, h, n))
    if not (0 < w <= 1920 and 0 < h <= 1920 and 1 <= n <= 124):
        raise ValueError("Unsupported output dimensions")
    scale = min(1, 320 / max(w, h))
    tw, th = max(1, round(w * scale)), max(1, round(h * scale))
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", str(path),
        "-map", "0:v:0", "-frames:v", str(n + 1), "-vf", f"scale={tw}:{th}:flags=lanczos",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(n, th, tw, 3)
    delta = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
    result = dict(run=folder.name, profile=job.get("profile", "standard"),
                  canvas=canvas(size), delivery=(w, h, n), upscale=bool(job.get("upscale")),
                  crf=job.get("crf", RECIPES[job.get("profile", "standard")].crf),
                  video_sha256=digest(path), bytes=path.stat().st_size,
                  measured_at=(tw, th), mean_delta=round(float(delta.mean()), 3),
                  max_delta=round(float(delta.max()), 3), identical_pairs=int((delta == 0).sum()),
                  stages={}, reused=[])
    for i, source in enumerate(references):
        if i >= len(job.get("images", [])) or digest(source) != job["images"][i]:
            raise ValueError(f"Reference {i+1} does not match job.json")
        expected = _reference(source, size, (tw, th))
        diff = frames[0 if i == 0 else -1] - expected
        result["first_mae" if i == 0 else "last_mae"] = round(float(np.abs(diff).mean()), 3)
    for stage in ("encode", "keyframes", "sample", "decode"):
        stats = folder / f"{stage}.json"
        if stats.is_file():
            data = json.loads(stats.read_text(encoding="utf8"))
            result["stages"][stage] = data["seconds"]
            if data.get("cached"):
                result["reused"].append(stage)
            if stage == "decode" and result["video_sha256"] != data["sha256"]:
                raise ValueError("Video does not match decode.json")
    result["stage_seconds"] = round(sum(result["stages"].values()), 2)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--first-frame", type=Path)
    p.add_argument("--last-frame", type=Path)
    args = p.parse_args()
    if args.last_frame and not args.first_frame:
        p.error("--last-frame requires --first-frame")
    refs = [x for x in (args.first_frame, args.last_frame) if x]
    print(json.dumps([inspect(folder, refs) for folder in args.runs], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

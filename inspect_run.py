"""Read-only audit for H3 runs. No model, network access, or GPU required."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageOps

from comparison import TEMPLATE, render_viewer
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
                  stages={}, reused=[], peak_mib={}, export_only=bool(job.get("source_latent")))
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
            if "torch_peak_mib" in data:
                result["peak_mib"][stage] = data["torch_peak_mib"]
            if stage == "sample":
                for key in ("steps_reused", "prior_model_seconds", "model_step_seconds", "sparse_calls"):
                    if key in data:
                        result[key] = data[key]
                if data.get("shared_first"):
                    result["reused"].append("dense_first")
            if stage == "decode" and data.get("reused_frames"):
                result["reused"].append("frames")
            if stage == "decode" and result["video_sha256"] != data["sha256"]:
                raise ValueError("Video does not match decode.json")
    result["stage_seconds"] = round(sum(result["stages"].values()), 2)
    return result


def compare(folders, reports):
    """Compare decoded YUV samples at full resolution, using one frame at a time."""
    left, right = reports
    w, h, count = left["delivery"]
    if (w, h, count) != tuple(right["delivery"]):
        raise ValueError("选择相同输出尺寸和帧数的两份视频")
    configs = [json.loads((p / "job.json").read_text(encoding="utf8")) for p in folders]
    changed = [key for key in ("prompt", "images", "seed", "size", "encode_device")
               if configs[0].get(key) != configs[1].get(key)]
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-nostdin"]
    for folder in folders:
        cmd += ["-threads", "2", "-i", str(folder / "video.mp4")]
    cmd += ["-filter_complex_threads", "2", "-filter_complex",
            "[0:v:0][1:v:0]blend=all_mode=difference", "-frames:v", str(count),
            "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"]
    total = squared = different = 0
    luma = w * h
    length = luma * 3 // 2
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for _ in range(count):
            frame = proc.stdout.read(length)
            if len(frame) != length:
                raise ValueError("未能完整解码对照视频")
            diff = np.frombuffer(frame, dtype=np.uint8)
            different += int(diff.any())
            values = diff[:luma]
            total += int(values.sum())
            squared += int(np.square(values, dtype=np.uint16).sum())
        if proc.wait():
            raise ValueError("FFmpeg 逐帧对照失败")
    mse = squared / (count * luma)
    result = dict(input_changes=changed, same_mp4=left["video_sha256"] == right["video_sha256"],
                  different_yuv_frames=different, luma_mae=round(total / (count*luma), 6),
                  luma_psnr_db=round(10 * math.log10(255**2 / mse), 3) if mse else None)
    if not changed and all(r["stages"].get("sample", 0) > 0 and not {"sample", "dense_first"}.intersection(r["reused"])
                           and not r.get("steps_reused") and not r["export_only"] for r in reports):
        ratio = right["stages"]["sample"] / left["stages"]["sample"]
        result["sampling_time_change_percent"] = round(100 * (ratio - 1), 2)
    return result


def viewer_clip(folder, target, name, info):
    """Link local videos relative to the HTML file, without embedding absolute paths."""
    try:
        src = Path(os.path.relpath(folder.resolve() / "video.mp4", target.resolve().parent))
    except ValueError as exc:
        raise ValueError("对照页与视频需在同一盘符下才能使用相对路径") from exc
    return {"name": name, "url": quote(src.as_posix(), safe="/.-_"), "info": info}


def viewer_pair(folders, reports, metrics, target):
    clips = []
    for folder, report in zip(folders, reports):
        name = RECIPES[report["profile"]].title + " · " + folder.name
        label = "等比放大" if report["upscale"] else "直接生成"
        clips.append(viewer_clip(folder, target, name, f'{label} · CRF {report["crf"]}'))
    facts = {"文件摘要": "相同" if metrics["same_mp4"] else "不同",
             "不同帧数": f'{metrics["different_yuv_frames"]} / {reports[0]["delivery"][2]}',
             "亮度平均绝对差": str(metrics["luma_mae"])}
    if "sampling_time_change_percent" in metrics:
        facts["B 采样耗时变化"] = f'{metrics["sampling_time_change_percent"]:+.2f}%'
    note = "统计来自全分辨率解码，亮度差按 0–255 计算。数值用于衡量差异，画面好坏请结合实际运动判断。"
    if metrics["input_changes"]:
        note += " 两版输入设置不同。"
    return dict(title="生成结果对比", a=clips[0], b=clips[1], facts=facts, note=note)


def write_viewer(target, pairs):
    """Write a self-contained player with relative media links and no prompt data."""
    if target.suffix.lower() != ".html" or target.is_symlink() or target.resolve() == TEMPLATE.resolve():
        raise ValueError("请指定新的 .html 对照页文件，保留原模板")
    page = render_viewer(pairs)
    with target.open("x", encoding="utf8", newline="\n") as output:
        output.write(page)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--first-frame", type=Path)
    p.add_argument("--last-frame", type=Path)
    p.add_argument("--compare", action="store_true",
                   help="Compare two runs in order at full resolution, including every frame")
    p.add_argument("--viewer", type=Path, help="同时生成可本地打开的双视频对照页，例如 compare01.html")
    args = p.parse_args()
    if args.viewer:
        args.compare = True
    if args.last_frame and not args.first_frame:
        p.error("--last-frame requires --first-frame")
    refs = [x for x in (args.first_frame, args.last_frame) if x]
    if args.compare and len(args.runs) != 2:
        p.error("--compare requires exactly two run directories")
    reports = [inspect(folder, refs) for folder in args.runs]
    output = dict(runs=reports, comparison=compare(args.runs, reports)) if args.compare else reports
    if args.viewer:
        try:
            write_viewer(args.viewer, [viewer_pair(args.runs, reports, output["comparison"], args.viewer)])
        except (ValueError, OSError) as exc:
            p.error(str(exc))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

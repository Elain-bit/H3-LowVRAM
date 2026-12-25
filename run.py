"""Stage supervisor. Run with the same Python environment as ComfyUI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
FILES = json.loads((HERE / "models.json").read_text())
PROMPT = "A tiny green leaf floating on clear water in sunlight. Silent."
STAGES = ("encode", "sample", "decode")
ARTIFACTS = ("conditioning.pt", "latent.pt", "video.mp4")


def parse_size(value):
    try:
        w, h, n = map(int, value.split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("Expected WIDTHxHEIGHTxFRAMES") from None
    if not (32 <= w <= 1344 and 32 <= h <= 1344 and w % 32 == h % 32 == 0
            and w * h <= 1344 * 768 and 5 <= n <= 124 and (n - 5) % 17 == 0):
        raise argparse.ArgumentTypeError("Use multiples of 32, area <= 1344x768 and 5+17k frames up to 124")
    return w, h, n


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_models(root, verify):
    for item in FILES.values():
        path = root / item["path"]
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise SystemExit(f"Missing or incorrect size: {path}")
        if verify:
            print("SHA-256", path.name, flush=True)
            if digest(path) != item["sha256"]:
                raise SystemExit(f"Wrong SHA-256: {path}")


def video_check(path, size):
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames,r_frame_rate", "-of", "json", str(path)])
    v = json.loads(probe)["streams"][0]
    if (v["width"], v["height"], int(v["nb_frames"])) != tuple(size) or v["r_frame_rate"] != "24/1":
        raise RuntimeError("Unexpected output video format")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", type=Path, required=True, help="ComfyUI folder containing nodes.py")
    p.add_argument("--models", type=Path, default=HERE / "models")
    p.add_argument("--out", type=Path, default=HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--prompt")
    p.add_argument("--first-frame", type=Path, help="Starting image (PNG, JPEG or WebP)")
    p.add_argument("--last-frame", type=Path, help="Ending image, requires --first-frame")
    p.add_argument("--size", type=parse_size, default="320x192x5")
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--verify", action="store_true", help="Hash every weight before loading")
    p.add_argument("--check", action="store_true", help="Check installation only")
    p.add_argument("--resume", action="store_true", help="Reuse matching completed stages in --out")
    args = p.parse_args()
    if args.last_frame and not args.first_frame:
        p.error("--last-frame requires --first-frame")
    inputs = [path for path in (args.first_frame, args.last_frame) if path]
    if args.prompt is None:
        args.prompt = "Smooth natural motion. Steady camera." if inputs else PROMPT
    for path in inputs:
        from PIL import Image
        try:
            with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as im:
                if getattr(im, "is_animated", False):
                    p.error("Please provide a still image")
                im.verify()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            p.error(f"Invalid image {path}: {exc}")
    app, models, out = (x.resolve() for x in (args.comfy, args.models, args.out))
    if not args.prompt.strip() or not 0 <= args.seed < 2**64:
        p.error("Supply a nonempty prompt and a uint64 seed")
    if not (app / "comfy_extras/nodes_minimax_h3.py").is_file() or not (app / "nodes.py").is_file():
        p.error("--comfy must point at a ComfyUI checkout with native H3 support")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        p.error("Install FFmpeg and ffprobe on PATH")
    check_models(models, args.verify)
    subprocess.run([sys.executable, "-c", "import torch,safetensors; print(torch.__version__,"
                    "torch.cuda.get_device_name(0))"], check=True)
    if args.check:
        return
    config = dict(prompt=args.prompt, size=list(args.size), seed=args.seed,
                  weights=FILES, pipeline=1)
    stages = list(zip(STAGES, ARTIFACTS))
    if inputs:
        config["images"] = [digest(path) for path in inputs]
        stages.insert(1, ("keyframes", "keyframes.pt"))
    out.mkdir(parents=True, exist_ok=True)
    job = out / "job.json"
    if args.resume:
        if not job.exists() or json.loads(job.read_text(encoding="utf8")) != config:
            p.error("Resume requires the same images, prompt, size, seed and model manifest")
    elif any(out.iterdir()):
        p.error("Choose an empty output directory or pass --resume")
    else:
        job.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf8")
    print("Output:", out, flush=True)
    rerun = False
    for stage, filename in stages:
        artifact = out / filename
        record = out / (stage + ".json")
        if not rerun and args.resume and record.exists() and artifact.exists():
            if digest(artifact) == json.loads(record.read_text())["sha256"]:
                print("Reusing", stage)
                continue
        rerun = True
        start = time.monotonic()
        mode = "--lowvram" if stage in ("decode", "keyframes") else "--novram"
        cmd = [sys.executable, "-u", str(HERE / "worker.py"), stage, str(out), str(models),
               "--disable-dynamic-vram", mode, "--disable-async-offload",
               "--disable-pinned-memory", "--preview-method", "none"]
        print("Running", stage, flush=True)
        subprocess.run(cmd, cwd=app, check=True, env=dict(os.environ, PYTHONUTF8="1",
                       H3_INPUTS=json.dumps([str(path.resolve()) for path in inputs]),
                       PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync"))
        if stage == "decode":
            video_check(artifact, args.size)
        stats = dict(seconds=round(time.monotonic() - start, 2), sha256=digest(artifact))
        record.write_text(json.dumps(stats, indent=2))
        print(stage, stats, flush=True)
    print(out / "video.mp4")


if __name__ == "__main__":
    main()

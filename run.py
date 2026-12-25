"""Stage supervisor. Run with the same Python environment as ComfyUI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
FILES = json.loads((HERE / "models.json").read_text())
PROMPT = "A tiny green leaf floating on clear water in sunlight. Silent."
STAGES = ("encode", "sample", "decode")
ARTIFACTS = ("conditioning.pt", "latent.pt", "video.mp4")
CACHE_VERSION = 1
PREPROCESS_SPEC = "exif_transpose+rgb+fit_lanczos"
ENCODE_RESERVE_VRAM = "1.5"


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


def comfy_version(app):
    ver_file = app / "comfyui_version.py"
    if ver_file.is_file():
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', ver_file.read_text(encoding="utf8", errors="ignore"))
        if m:
            return m.group(1)
    return "unknown"


def cache_key(stage, config, comfy_ver):
    w, h, count = config["size"]
    if stage == "encode":
        payload = dict(
            version=CACHE_VERSION, stage="encode", pipeline=config["pipeline"],
            comfy=comfy_ver, encode_device=config["encode_device"],
            text_encoder=config["weights"]["text_encoders"]["sha256"],
            prompt=config["prompt"], images=config.get("images", []),
            width=w, height=h, preprocess=PREPROCESS_SPEC,
        )
    elif stage == "keyframes":
        payload = dict(
            version=CACHE_VERSION, stage="keyframes", pipeline=config["pipeline"],
            comfy=comfy_ver, vae=config["weights"]["vae"]["sha256"],
            images=config.get("images", []), width=w, height=h, count=count,
            preprocess=PREPROCESS_SPEC,
        )
    else:
        return None
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    return hashlib.sha256(raw).hexdigest()


def cache_lookup(cache_dir, stage, key, dest):
    entry = cache_dir / stage / f"{key}.pt"
    meta_path = cache_dir / stage / f"{key}.json"
    if not (entry.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        if (meta.get("version") != CACHE_VERSION or meta.get("stage") != stage
                or meta.get("key") != key or not isinstance(meta.get("sha256"), str)):
            raise ValueError("Invalid cache metadata")
        actual = digest(entry)
        if actual != meta["sha256"]:
            raise ValueError("Cache digest mismatch")
    except (OSError, ValueError, json.JSONDecodeError):
        for p in (entry, meta_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        return None
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.copy2(entry, tmp)
    tmp.replace(dest)
    return actual


def cache_store(cache_dir, stage, key, src, sha256):
    bucket = cache_dir / stage
    bucket.mkdir(parents=True, exist_ok=True)
    entry = bucket / f"{key}.pt"
    tmp_pt = bucket / f"{key}.pt.tmp"
    shutil.copy2(src, tmp_pt)
    tmp_pt.replace(entry)
    meta = dict(version=CACHE_VERSION, stage=stage, key=key, sha256=sha256,
                size=entry.stat().st_size)
    meta_path = bucket / f"{key}.json"
    tmp_meta = bucket / f"{key}.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf8")
    tmp_meta.replace(meta_path)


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
    p.add_argument("--encode-device", choices=("gpu", "cpu"), default="gpu",
                   help="Device for Qwen3-VL text/vision encoding (default: gpu)")
    p.add_argument("--cache-dir", type=Path, default=HERE / ".cache",
                   help="Cross-task cache directory for conditioning and keyframe features")
    p.add_argument("--no-cache", action="store_true",
                   help="Disable cross-task feature cache")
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
                  weights=FILES, encode_device=args.encode_device, pipeline=1)
    stages = list(zip(STAGES, ARTIFACTS))
    if inputs:
        config["images"] = [digest(path) for path in inputs]
        stages.insert(1, ("keyframes", "keyframes.pt"))
    out.mkdir(parents=True, exist_ok=True)
    job = out / "job.json"
    if args.resume:
        if not job.exists() or json.loads(job.read_text(encoding="utf8")) != config:
            p.error("Resume requires the same images, prompt, size, seed, encode device and model manifest")
    elif any(out.iterdir()):
        p.error("Choose an empty output directory or pass --resume")
    else:
        job.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf8")
    print("Output:", out, flush=True)
    cache_dir = None if args.no_cache else args.cache_dir.resolve()
    cver = comfy_version(app)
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
        ckey = cache_key(stage, config, cver) if cache_dir is not None else None
        if ckey is not None:
            hit_sha = cache_lookup(cache_dir, stage, ckey, artifact)
            if hit_sha is not None:
                stats = dict(seconds=round(time.monotonic() - start, 2), sha256=hit_sha, cached=True)
                record.write_text(json.dumps(stats, indent=2))
                print("Cache hit", stage, stats, flush=True)
                continue
        if stage == "encode" and args.encode_device == "gpu":
            mem_args = ["--reserve-vram", ENCODE_RESERVE_VRAM]
        elif stage in ("decode", "keyframes"):
            mem_args = ["--lowvram"]
        else:
            mem_args = ["--novram"]
        cmd = [sys.executable, "-u", str(HERE / "worker.py"), stage, str(out), str(models),
               "--disable-dynamic-vram", *mem_args, "--disable-async-offload",
               "--disable-pinned-memory", "--preview-method", "none"]
        print("Running", stage, flush=True)
        subprocess.run(cmd, cwd=app, check=True, env=dict(os.environ, PYTHONUTF8="1",
                       H3_INPUTS=json.dumps([str(path.resolve()) for path in inputs]),
                       PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync"))
        if stage == "decode":
            video_check(artifact, args.size)
        sha = digest(artifact)
        if ckey is not None:
            cache_store(cache_dir, stage, ckey, artifact, sha)
        stats = dict(seconds=round(time.monotonic() - start, 2), sha256=sha)
        record.write_text(json.dumps(stats, indent=2))
        print(stage, stats, flush=True)
    print(out / "video.mp4")


if __name__ == "__main__":
    main()

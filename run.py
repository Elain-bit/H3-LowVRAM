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
from contextlib import contextmanager
from importlib import metadata

from render_options import RECIPES, FULL_HD, canvas, default_prompt, export_size

HERE = Path(__file__).resolve().parent
FILES = json.loads((HERE / "models.json").read_text())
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
    standard = (32 <= w <= 1344 and 32 <= h <= 1344 and w % 32 == h % 32 == 0
                and w * h <= 1344 * 768)
    if not ((standard or (w, h) in FULL_HD) and 5 <= n <= 124 and (n - 5) % 17 == 0):
        raise argparse.ArgumentTypeError("宽高需为 32 的倍数且面积不超过 1344×768，或使用 1920×1080 / 1080×1920。帧数为 5+17k，最多 124 帧。")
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
    w, h, count = canvas(config["size"])
    if stage == "encode":
        payload = dict(
            version=CACHE_VERSION, stage="encode", pipeline=config["pipeline"],
            comfy=comfy_ver, encode_device=config["encode_device"],
            text_encoder=config["weights"]["text_encoders"]["sha256"],
            prompt=config["prompt"], images=config.get("images", []),
            width=w if config.get("images") else None,
            height=h if config.get("images") else None, preprocess=PREPROCESS_SPEC,
        )
    elif stage == "keyframes":
        payload = dict(
            version=CACHE_VERSION, stage="keyframes", pipeline=config["pipeline"],
            comfy=comfy_ver, vae=config["weights"]["vae"]["sha256"],
            images=config.get("images", []), width=w, height=h,
            count=count if len(config.get("images", [])) > 1 else None,
            preprocess=PREPROCESS_SPEC,
        )
    else:
        return None
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    return hashlib.sha256(raw).hexdigest()


def render_key(stage, config, runtime, inputs):
    """Reuse actual upstream tensors, never just a matching prompt or directory."""
    recipe = RECIPES[config.get("profile", "standard")]
    payload = dict(stage=stage, runtime=runtime, size=config["size"], version=1)
    if stage == "sample":
        payload.update(encoder=inputs["encode"], keyframes=inputs.get("keyframes"),
                       seed=config["seed"], steps=recipe.steps, strength=recipe.lora,
                       sparse=recipe.sparse, model=config["weights"]["diffusion_models"]["sha256"],
                       lora=config["weights"]["loras"]["sha256"] if recipe.lora else None)
    elif stage == "decode":
        payload.update(latent=inputs["sample"], crf=config.get("crf", recipe.crf),
                       upscale=config.get("upscale", False), vae=config["weights"]["vae"]["sha256"])
    else:
        raise ValueError(stage)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def runtime_id(app, models):
    # Invalidate render caches after changing inference code, weights or environment.
    packages = {}
    for name in ("torch", "comfy-kitchen", "safetensors"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    stamps = []
    for path in [app / "nodes.py", Path(shutil.which("ffmpeg") or "ffmpeg"),
                 *(models / item["path"] for item in FILES.values())]:
        if path.is_file():
            stamps.append(path.stat().st_mtime_ns)
    return dict(comfy=comfy_version(app), versions=packages, stamps=stamps,
                worker=digest(HERE / "worker.py"), options=digest(HERE / "render_options.py"),
                memory=digest(HERE / "h3_memory.py"))


@contextmanager
def gpu_slot(folder):
    """Share an OS lock across the CLI, Web UI and MCP; released on process exit."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "h3-gpu.lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("有其他 H3 任务正在使用显卡。请等任务结束后再试。") from exc
        yield


def cache_lookup(cache_dir, stage, key, dest):
    entry = cache_dir / stage / f"{key}{dest.suffix}"
    meta_path = cache_dir / stage / f"{key}.json"
    if not (entry.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        if (not isinstance(meta, dict) or meta.get("version") != CACHE_VERSION or meta.get("stage") != stage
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
    shutil.copyfile(entry, tmp)
    tmp.replace(dest)
    try:
        entry.touch(exist_ok=True)
    except OSError:
        pass
    return actual


def cache_store(cache_dir, stage, key, src, sha256):
    bucket = cache_dir / stage
    bucket.mkdir(parents=True, exist_ok=True)
    entry = bucket / f"{key}{src.suffix}"
    tmp_pt = bucket / f"{key}{src.suffix}.tmp"
    shutil.copyfile(src, tmp_pt)
    tmp_pt.replace(entry)
    meta = dict(version=CACHE_VERSION, stage=stage, key=key, sha256=sha256,
                size=entry.stat().st_size)
    meta_path = bucket / f"{key}.json"
    tmp_meta = bucket / f"{key}.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf8")
    tmp_meta.replace(meta_path)
    if stage in ("sample", "decode"):
        # Bound only the new ephemeral copies. Never touch run directories.
        files = [p for p in bucket.glob("*" + src.suffix) if re.fullmatch("[0-9a-f]{64}", p.stem)]
        total = 0
        for p in sorted(files, key=lambda x: x.stat().st_mtime_ns, reverse=True):
            total += p.stat().st_size
            if total > 1024**3:
                p.unlink(missing_ok=True)
                p.with_suffix(".json").unlink(missing_ok=True)


def main():
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", type=Path, required=True, help="ComfyUI folder containing nodes.py")
    p.add_argument("--models", type=Path, default=HERE / "models")
    p.add_argument("--out", type=Path, default=HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    prompts = p.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", help="中文或其他语言的提示词，将直接送入本地编码器")
    prompts.add_argument("--prompt-file", type=Path, help="读取 UTF-8 中文提示词文件，支持多行")
    p.add_argument("--profile", choices=RECIPES, default="standard", help="画质与采样模式")
    p.add_argument("--crf", type=int, help="H.264 导出质量 10–23，越小压缩越少")
    p.add_argument("--upscale", action="store_true", help="从 768p 等比放大并居中裁切为 1080p")
    p.add_argument("--first-frame", type=Path, help="Starting image (PNG, JPEG or WebP)")
    p.add_argument("--last-frame", type=Path, help="Ending image, requires --first-frame")
    p.add_argument("--size", type=parse_size, default="320x192x5")
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--encode-device", choices=("gpu", "cpu"), default="gpu",
                   help="Device for Qwen3-VL text/vision encoding (default: gpu)")
    p.add_argument("--cache-dir", type=Path, default=HERE / ".cache",
                   help="跨任务缓存图文编码、关键帧、采样结果和视频")
    p.add_argument("--no-cache", action="store_true",
                   help="关闭所有跨任务缓存")
    p.add_argument("--verify", action="store_true", help="Hash every weight before loading")
    p.add_argument("--check", action="store_true", help="Check installation only")
    p.add_argument("--resume", action="store_true", help="Reuse matching completed stages in --out")
    args = p.parse_args()
    if args.last_frame and not args.first_frame:
        p.error("--last-frame requires --first-frame")
    inputs = [path for path in (args.first_frame, args.last_frame) if path]
    if args.prompt_file:
        try:
            args.prompt = args.prompt_file.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError) as exc:
            p.error(f"无法读取提示词文件：{exc}")
    if args.prompt is None:
        args.prompt = default_prompt(len(inputs))
    if args.crf is not None and not 10 <= args.crf <= 23:
        p.error("CRF 应在 10 至 23 之间")
    try:
        export_size(args.size, args.upscale)
    except ValueError as exc:
        p.error(str(exc))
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
    if args.check:
        subprocess.run([sys.executable, "-c", "import torch,safetensors; print(torch.__version__,"
                        "torch.cuda.get_device_name(0))"], check=True)
        return
    config = dict(prompt=args.prompt, size=list(args.size), seed=args.seed,
                  weights=FILES, encode_device=args.encode_device, pipeline=1)
    stages = list(zip(STAGES, ARTIFACTS))
    if args.profile != "standard":
        config["profile"] = args.profile
    if args.crf is not None and args.crf != RECIPES[args.profile].crf:
        config["crf"] = args.crf
    if args.upscale:
        config["upscale"] = True
    if inputs:
        config["images"] = [digest(path) for path in inputs]
        stages.insert(1, ("keyframes", "keyframes.pt"))
    with gpu_slot(HERE / ".cache"):
        execute(args, app, models, out, config, stages, inputs, p)
    print(f"Total seconds: {time.monotonic()-started:.2f}", flush=True)


def execute(args, app, models, out, config, stages, inputs, p):
    out.mkdir(parents=True, exist_ok=True)
    job = out / "job.json"
    if args.resume:
        if not job.exists() or json.loads(job.read_text(encoding="utf8")) != config:
            p.error("续跑时图片、提示词、尺寸、种子、设备、模型与画质参数必须和原任务一致")
    elif any(out.iterdir()):
        p.error("Choose an empty output directory or pass --resume")
    else:
        job.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf8")
    print("Output:", out, flush=True)
    cache_dir = None if args.no_cache else args.cache_dir.resolve()
    cver = comfy_version(app)
    runtime = runtime_id(app, models)
    inputs_sha = {}
    recipe = RECIPES[args.profile]
    print(f"Recipe: {args.profile}, steps={recipe.steps}, CRF={config.get('crf', recipe.crf)}", flush=True)
    rerun = False
    for stage, filename in stages:
        artifact = out / filename
        record = out / (stage + ".json")
        if not rerun and args.resume and record.exists() and artifact.exists():
            try:
                sha = digest(artifact)
                valid = sha == json.loads(record.read_text())["sha256"]
            except (OSError, ValueError, KeyError, TypeError):
                valid = False
            if valid:
                inputs_sha[stage] = sha
                print("Reusing", stage)
                continue
        rerun = True
        start = time.monotonic()
        ckey = cache_key(stage, config, cver) if cache_dir is not None else None
        if cache_dir and stage in ("sample", "decode"):
            ckey = render_key(stage, config, runtime, inputs_sha)
        if ckey is not None:
            hit_sha = cache_lookup(cache_dir, stage, ckey, artifact)
            if hit_sha is not None:
                inputs_sha[stage] = hit_sha
                if stage == "decode":
                    video_check(artifact, export_size(args.size, args.upscale))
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
            video_check(artifact, export_size(args.size, args.upscale))
        sha = digest(artifact)
        inputs_sha[stage] = sha
        if ckey is not None:
            try:
                cache_store(cache_dir, stage, ckey, artifact, sha)
            except OSError as exc:
                print(f"缓存写入失败，已保留任务文件：{exc}", flush=True)
        stats = dict(seconds=round(time.monotonic() - start, 2), sha256=sha)
        record.write_text(json.dumps(stats, indent=2))
        print(stage, stats, flush=True)
    print(out / "video.mp4")


if __name__ == "__main__":
    main()

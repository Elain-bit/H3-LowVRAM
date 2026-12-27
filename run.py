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
from video_export import export_cached, frame_bytes, frame_spool
from step_state import PAUSED, PAUSE_REQUEST, release_steps, step_paths, write_json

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


def check_models(root, verify, *, decode_only=False):
    for name, item in FILES.items():
        if decode_only and name != "vae":
            continue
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
    elif stage in ("decode", "frames"):
        # Sampling changes are already reflected in the saved latent digest.
        payload["runtime"] = {k: v for k, v in runtime.items() if k not in ("memory", "step_state")}
        if isinstance(runtime.get("stamps"), dict):
            needed = ("nodes", "vae", "ffmpeg") if stage == "decode" else ("nodes", "vae")
            payload["runtime"]["stamps"] = {k: runtime["stamps"].get(k) for k in needed}
        payload.update(latent=inputs["sample"], vae=config["weights"]["vae"]["sha256"])
        if stage == "decode":
            payload.update(crf=config.get("crf", recipe.crf), upscale=config.get("upscale", False))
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
    stamps = {}
    paths = {"nodes": app / "nodes.py", "ffmpeg": Path(shutil.which("ffmpeg") or "ffmpeg")}
    for name in ("comfy/ldm/minimax/model.py", "comfy/samplers.py", "comfy/k_diffusion/sampling.py",
                 "comfy_extras/nodes_sparse_attention.py", "comfy_extras/nodes_custom_sampler.py",
                 "comfy_extras/nodes_minimax_h3.py"):
        paths[name] = app / name
    paths.update({name: models / item["path"] for name, item in FILES.items()})
    for name, path in paths.items():
        if path.is_file():
            stamps[name] = path.stat().st_mtime_ns
    return dict(comfy=comfy_version(app), versions=packages, stamps=stamps,
                worker=digest(HERE / "worker.py"), options=digest(HERE / "render_options.py"),
                memory=digest(HERE / "h3_memory.py"), export=digest(HERE / "video_export.py"),
                step_state=digest(HERE / "step_state.py"))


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


def validated_entry(cache_dir, stage, key, suffix):
    entry = cache_dir / stage / f"{key}{suffix}"
    meta_path = cache_dir / stage / f"{key}.json"
    if entry.is_symlink() or meta_path.is_symlink() or not (entry.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        if (not isinstance(meta, dict) or meta.get("version") != CACHE_VERSION or meta.get("stage") != stage
                or meta.get("key") != key or not isinstance(meta.get("sha256"), str)):
            raise ValueError("Invalid cache metadata")
        if meta.get("size") != entry.stat().st_size:
            raise ValueError("Cache length mismatch")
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
    try:
        entry.touch(exist_ok=True)
    except OSError:
        pass
    return entry, actual


def cache_lookup(cache_dir, stage, key, dest):
    hit = validated_entry(cache_dir, stage, key, dest.suffix)
    if hit is None:
        return None
    entry, actual = hit
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.copyfile(entry, tmp)
    tmp.replace(dest)
    return actual


def cache_store(cache_dir, stage, key, src, sha256):
    bucket = cache_dir / stage
    bucket.mkdir(parents=True, exist_ok=True)
    entry = bucket / f"{key}{src.suffix}"
    if stage == "frames":
        # The spool is already on the cache filesystem. Avoid a second 380–780 MB copy.
        if src.parent != bucket or not src.name.startswith(".h3-"):
            raise ValueError("Unexpected frame spool")
        src.replace(entry)
    else:
        tmp_pt = bucket / f"{key}{src.suffix}.tmp"
        shutil.copyfile(src, tmp_pt)
        tmp_pt.replace(entry)
    meta = dict(version=CACHE_VERSION, stage=stage, key=key, sha256=sha256,
                size=entry.stat().st_size)
    meta_path = bucket / f"{key}.json"
    tmp_meta = bucket / f"{key}.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf8")
    tmp_meta.replace(meta_path)
    if stage in ("sample", "decode", "frames", "dense_first"):
        # Bound only the new ephemeral copies. Never touch run directories.
        files = [p for p in bucket.glob("*" + src.suffix) if re.fullmatch("[0-9a-f]{64}", p.stem)
                 and p.with_suffix(".json").is_file()]
        total = 0
        limit = 256 * 1024**2 if stage == "dense_first" else 1024**3
        for p in sorted(files, key=lambda x: x.stat().st_mtime_ns, reverse=True):
            total += p.stat().st_size
            if total > limit:
                p.unlink(missing_ok=True)
                p.with_suffix(".json").unlink(missing_ok=True)


def first_candidate(cache_dir, config, runtime, inputs):
    """Dense and SOL jobs have the same first sigma, weights and schedule."""
    profile = config.get("profile", "standard")
    recipe = RECIPES[profile]
    if (cache_dir is None or profile not in ("fast", "standard")
            or (recipe.steps, recipe.lora) != (4, 1.0)):
        return {}
    key = render_key("sample", dict(config, profile="standard"), runtime, inputs)
    hit = validated_entry(cache_dir, "dense_first", key, ".pt")
    if not hit:
        return {"key": key}
    return {"key": key, "path": str(hit[0]), "sha256": hit[1]}


def remember_first(cache_dir, out, step_key, candidate):
    if not candidate:
        return
    try:
        data, info = step_paths(out, step_key, 1)
        if not info.is_file() or not data.is_file() or info.is_symlink() or data.is_symlink():
            return
        meta = json.loads(info.read_text(encoding="utf8"))
        if (meta.get("dense_key") != candidate["key"] or meta["step"] != 1 or meta["key"] != step_key
                or meta["sha256"] == candidate.get("sha256") or digest(data) != meta["sha256"]):
            return
        cache_store(cache_dir, "dense_first", candidate["key"], data, meta["sha256"])
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print(f"跳过首步共享，采样结果已保留。{exc}", flush=True)


def export_source(folder):
    """Read the job and verify its saved latent. Do not load paths from job.json."""
    try:
        for file in ("job.json", "sample.json", "latent.pt"):
            src = folder / file
            if not src.is_file() or src.is_symlink() or src.resolve().parent != folder.resolve():
                raise ValueError("缺少原始采样文件")
        cfg = json.loads((folder / "job.json").read_text(encoding="utf8"))
        info = json.loads((folder / "sample.json").read_text(encoding="utf8"))
        if (cfg["pipeline"] != 1 or cfg["weights"]["vae"] != FILES["vae"]
                or cfg.get("profile", "standard") not in RECIPES):
            raise ValueError("VAE 或任务版本不匹配")
        size = parse_size("x".join(map(str, cfg["size"])))
        if list(size) != cfg["size"] or not isinstance(cfg["prompt"], str):
            raise ValueError("原任务参数无效")
        if digest(folder / "latent.pt") != info["sha256"]:
            raise ValueError("原始采样文件校验失败")
        if not 10 <= int(cfg.get("crf", 16)) <= 23 or not 0 <= int(cfg["seed"]) < 2**64:
            raise ValueError("原任务种子或 CRF 无效")
    except (OSError, TypeError, KeyError, ValueError, AttributeError, argparse.ArgumentTypeError) as exc:
        raise ValueError(f"不能重新导出此任务。{exc}") from exc
    cfg["weights"] = FILES
    return cfg, info["sha256"]


def input_source(folder, *, require_manifest=False):
    """Verify the original features before a variant or in-place recovery."""
    try:
        job = folder / "job.json"
        sidecar = folder / "recovery.json"
        if job.is_symlink() or sidecar.is_symlink():
            raise ValueError("不能使用链接的任务文件")
        manifest = None
        if require_manifest or sidecar.exists():
            manifest = json.loads(sidecar.read_text(encoding="utf8"))
            if digest(job) != manifest["job"]:
                raise ValueError("原任务参数已修改")
        cfg = json.loads(job.read_text(encoding="utf8"))
        if cfg["pipeline"] != 1 or cfg["weights"] != FILES or cfg.get("profile", "standard") not in RECIPES:
            raise ValueError("模型或任务版本已改变")
        if (not isinstance(cfg["prompt"], str) or not cfg["prompt"].strip()
                or type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**64
                or cfg.get("encode_device", "gpu") not in ("gpu", "cpu")
                or not 10 <= int(cfg.get("crf", 16)) <= 23 or cfg.get("source_latent")):
            raise ValueError("原任务参数无效，或只保留了重新导出的副本")
        images = cfg.get("images", [])
        if (not isinstance(images, list) or len(images) > 2
                or any(not re.fullmatch("[0-9a-f]{64}", item) for item in images)):
            raise ValueError("原任务图片记录无效")
        if list(parse_size("x".join(map(str, cfg["size"])))) != cfg["size"]:
            raise ValueError("尺寸无效")
        inputs = {}
        for stage, filename in [("encode", "conditioning.pt"), ("keyframes", "keyframes.pt")]:
            if stage == "keyframes" and not cfg.get("images"):
                continue
            path = folder / filename
            record = folder / f"{stage}.json"
            if path.is_symlink() or record.is_symlink() or path.resolve().parent != folder.resolve():
                raise ValueError("输入特征路径无效")
            expected = json.loads(record.read_text(encoding="utf8"))["sha256"]
            if digest(path) != expected or (manifest is not None and expected != manifest[stage]):
                raise ValueError("输入特征已改变")
            inputs[stage] = expected
        return cfg, inputs
    except (OSError, KeyError, TypeError, ValueError, AttributeError, argparse.ArgumentTypeError) as exc:
        raise ValueError(f"不能复用此任务的输入。{exc}") from exc


def recovery_source(folder):
    return input_source(folder, require_manifest=True)[0]


def clear_completed_steps(out, step_key, steps):
    try:
        release_steps(out, step_key, steps)
    except (OSError, ValueError) as exc:
        print(f"已保留采样结果，步骤临时文件未完全清理。{exc}", flush=True)


def main():
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", type=Path, required=True, help="ComfyUI folder containing nodes.py")
    p.add_argument("--models", type=Path, default=HERE / "models")
    p.add_argument("--out", type=Path, default=HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    prompts = p.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", help="中文或其他语言的提示词，将直接送入本地编码器")
    prompts.add_argument("--prompt-file", type=Path, help="读取 UTF-8 中文提示词文件，支持多行")
    p.add_argument("--profile", choices=RECIPES, help="画质与采样模式（默认 standard）")
    p.add_argument("--crf", type=int, help="H.264 导出质量 10–23，越小压缩越少")
    p.add_argument("--upscale", action=argparse.BooleanOptionalAction,
                   help="从 768p 等比放大并居中裁切为 1080p")
    previous = p.add_mutually_exclusive_group()
    previous.add_argument("--from-run", type=Path, help="从已有任务目录读取采样结果，仅重新导出")
    previous.add_argument("--recover-run", type=Path, help="在中断的任务目录中继续采样或解码，沿用原参数")
    previous.add_argument("--variant-of", type=Path, help="复用历史任务的图文特征，另存不同模式或种子的版本")
    p.add_argument("--first-frame", type=Path, help="Starting image (PNG, JPEG or WebP)")
    p.add_argument("--last-frame", type=Path, help="Ending image, requires --first-frame")
    p.add_argument("--size", type=parse_size, help="宽x高x帧数，默认 320x192x5")
    p.add_argument("--seed", type=int, help="随机种子，默认 31")
    p.add_argument("--encode-device", choices=("gpu", "cpu"),
                   help="Device for Qwen3-VL text/vision encoding (default: gpu)")
    p.add_argument("--cache-dir", type=Path, default=HERE / ".cache",
                   help="跨任务缓存图文编码、关键帧、采样结果和视频")
    p.add_argument("--no-cache", action="store_true",
                   help="关闭所有跨任务缓存")
    p.add_argument("--no-frame-cache", action="store_true",
                   help="关闭最近原始帧缓存（最多 1 GiB），保留其他阶段缓存")
    p.add_argument("--no-step-cache", action="store_true",
                   help="不保存和读取当前任务的采样步骤断点")
    p.add_argument("--verify", action="store_true", help="Hash every weight before loading")
    p.add_argument("--check", action="store_true", help="Check installation only")
    p.add_argument("--resume", action="store_true", help="Reuse matching completed stages in --out")
    p.add_argument("--pause-after-step", type=int, metavar="N",
                   help="本次新计算完第 N 步并写入断点后暂停，使用 --recover-run 继续")
    args = p.parse_args()
    source = None
    if args.from_run or args.recover_run or args.variant_of:
        if any(x is not None for x in (args.prompt, args.prompt_file, args.first_frame,
                                        args.last_frame, args.size, args.encode_device)):
            p.error("复用历史任务时，不能更换提示词、图片、尺寸或编码设备。")
        if not args.variant_of and (args.seed is not None or args.profile is not None):
            p.error("更换种子或采样模式请使用 --variant-of")
        try:
            if args.variant_of:
                if args.variant_of.resolve() == args.out.resolve():
                    p.error("新版本需要独立的输出目录")
                source, args.feature_hashes = input_source(args.variant_of.resolve())
            elif args.recover_run:
                if args.crf is not None or args.upscale is not None:
                    p.error("续跑不能更换导出参数，完成后可以重新导出")
                args.out = args.recover_run.resolve()
                args.resume = True
                source = recovery_source(args.out)
            else:
                source, args.source_sha = export_source(args.from_run.resolve())
        except ValueError as exc:
            p.error(str(exc))
        args.size = tuple(source["size"])
        args.profile = args.profile or source.get("profile", "standard")
        args.prompt = source["prompt"]
        if args.seed is None:
            args.seed = int(source["seed"])
        args.encode_device = source.get("encode_device", "gpu")
        if args.upscale is None:
            args.upscale = bool(source.get("upscale"))
        if args.crf is None and "crf" in source:
            args.crf = int(source["crf"])
    args.profile = args.profile or "standard"
    if args.pause_after_step is not None:
        if args.no_step_cache or args.from_run or not 1 <= args.pause_after_step < RECIPES[args.profile].steps:
            p.error("暂停需启用采样断点，请指定从 1 到倒数第二步之间的步数")
    args.size = args.size or (320, 192, 5)
    args.seed = 31 if args.seed is None else args.seed
    args.encode_device = args.encode_device or "gpu"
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
    check_models(models, args.verify, decode_only=bool(args.from_run))
    if args.check:
        subprocess.run([sys.executable, "-c", "import torch,safetensors; print(torch.__version__,"
                        "torch.cuda.get_device_name(0))"], check=True)
        return
    config = dict(prompt=args.prompt, size=list(args.size), seed=args.seed,
                  weights=FILES, encode_device=args.encode_device, pipeline=1)
    stages = list(zip(STAGES, ARTIFACTS))
    if args.from_run:
        stages = stages[1:]
        config["source_latent"] = args.source_sha
        if source.get("images"):
            config["images"] = source["images"]
    if args.profile != "standard":
        config["profile"] = args.profile
    if args.crf is not None and args.crf != RECIPES[args.profile].crf:
        config["crf"] = args.crf
    if args.upscale:
        config["upscale"] = True
    if inputs:
        config["images"] = [digest(path) for path in inputs]
        stages.insert(1, ("keyframes", "keyframes.pt"))
    if args.variant_of and source.get("images"):
        config["images"] = source["images"]
        stages.insert(1, ("keyframes", "keyframes.pt"))
    if args.recover_run:
        config = source
        if config.get("images"):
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
        if args.recover_run and stage in ("encode", "keyframes"):
            p.error("输入特征不完整，无法继续此任务。请使用原输入并指定 --resume。")
        start = time.monotonic()
        first = {}
        if (stage == "sample" and args.from_run) or (args.variant_of and stage in args.feature_hashes):
            src = args.from_run if args.from_run else args.variant_of
            expected = args.source_sha if args.from_run else args.feature_hashes[stage]
            tmp = artifact.with_suffix(".pt.tmp")
            shutil.copyfile(src / filename, tmp)
            if digest(tmp) != expected:
                tmp.unlink(missing_ok=True)
                raise RuntimeError("原任务文件在复制期间发生变化")
            tmp.replace(artifact)
            inputs_sha[stage] = expected
            stats = dict(seconds=round(time.monotonic() - start, 2), sha256=expected,
                         cached=True, source="run")
            write_json(record, stats)
            print("Cache hit", stage, stats, flush=True)
            continue
        ckey = cache_key(stage, config, cver) if cache_dir is not None else None
        if stage == "sample":
            (out / PAUSE_REQUEST).unlink(missing_ok=True)
            step_key = render_key(stage, config, runtime, inputs_sha)
            write_json(out / "recovery.json", dict(job=digest(job), key=step_key, **inputs_sha))
        if cache_dir and stage in ("sample", "decode"):
            ckey = render_key(stage, config, runtime, inputs_sha)
        if ckey is not None:
            hit_sha = cache_lookup(cache_dir, stage, ckey, artifact)
            if hit_sha is not None:
                inputs_sha[stage] = hit_sha
                if stage == "decode":
                    video_check(artifact, export_size(args.size, args.upscale))
                stats = dict(seconds=round(time.monotonic() - start, 2), sha256=hit_sha, cached=True)
                write_json(record, stats)
                if stage == "sample":
                    clear_completed_steps(out, step_key, recipe.steps)
                print("Cache hit", stage, stats, flush=True)
                continue
        if stage == "sample" and not args.no_step_cache:
            first = first_candidate(cache_dir, config, runtime, inputs_sha)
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
        env = dict(os.environ, PYTHONUTF8="1",
                   H3_INPUTS=json.dumps([str(path.resolve()) for path in inputs]),
                   PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync", H3_FRAME_SPOOL="",
                   H3_STEP_KEY=step_key if stage == "sample" and not args.no_step_cache else "",
                   H3_PAUSE_AFTER=str(args.pause_after_step or 0),
                   H3_FIRST=json.dumps(first),
                   H3_RESUME="1" if args.resume else "0")
        metrics_path = out / (stage + ".metrics.json")
        metrics_path.unlink(missing_ok=True)
        used_frames = False
        frame_cache = cache_dir if stage == "decode" and not args.no_frame_cache else None
        if frame_cache:
            pixels_key = render_key("frames", config, runtime, inputs_sha)
            pixels = validated_entry(frame_cache, "frames", pixels_key, ".rgb")
            if pixels and pixels[0].stat().st_size == frame_bytes(config):
                print("Reusing decoded RGB frames", flush=True)
                export_cached(config, pixels[0], artifact)
                used_frames = True
        if not used_frames:
            with frame_spool(frame_cache, config) as spool:
                if spool:
                    env["H3_FRAME_SPOOL"] = str(spool)
                try:
                    subprocess.run(cmd, cwd=app, check=True, env=env)
                except subprocess.CalledProcessError as exc:
                    if stage != "sample" or exc.returncode != PAUSED:
                        raise
                    (out / PAUSE_REQUEST).unlink(missing_ok=True)
                    print(f'已安全暂停。继续时使用 --recover-run "{out}"', flush=True)
                    raise SystemExit(PAUSED) from None
                if spool:
                    try:
                        if spool.stat().st_size == frame_bytes(config):
                            cache_store(frame_cache, "frames", pixels_key, spool, digest(spool))
                    except OSError as exc:
                        print(f"未保存原始帧缓存，已保留成片。{exc}", flush=True)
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
        if used_frames:
            stats["reused_frames"] = True
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf8"))
            for metric in ("worker_seconds", "torch_peak_mib", "model_step_seconds",
                           "steps_reused", "prior_model_seconds", "sparse_calls", "shared_first"):
                if metric in metrics:
                    stats[metric] = metrics[metric]
        write_json(record, stats)
        if stage == "sample":
            remember_first(cache_dir, out, step_key, first)
            clear_completed_steps(out, step_key, recipe.steps)
            if (out / PAUSE_REQUEST).is_file():
                (out / PAUSE_REQUEST).unlink()
                print(f'采样完成，已在解码前暂停。继续时使用 --recover-run "{out}"', flush=True)
                raise SystemExit(PAUSED)
        print(stage, stats, flush=True)
    print(out / "video.mp4")


if __name__ == "__main__":
    main()

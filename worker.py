"""Private stage entry point. All ComfyUI changes live only in this process."""
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys

import safetensors

sys.path.insert(0, os.getcwd())
stage, output, model_dir = sys.argv[1:4]
del sys.argv[1:4]
out = Path(output)
models = Path(model_dir)
job = json.loads((out / "job.json").read_text(encoding="utf8"))
width, height, count = job["size"]
paths = {key: (models / value["path"]).resolve() for key, value in job["weights"].items()}
original_open = safetensors.safe_open


class MappedWeights:
    """Read-only views of trusted H3 tensors. Never modify these buffers in place."""

    def __init__(self, path):
        import comfy.utils
        with open(path, "rb") as f:
            self.data = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        self.offset = 8 + int.from_bytes(self.data[:8], "little")
        if not 8 < self.offset <= min(len(self.data), 100000008):
            raise ValueError("Invalid tensor header")
        self.table = json.loads(bytes(self.data[8:self.offset]))
        self.meta = self.table.pop("__metadata__", {})

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass  # torch.frombuffer retains its own view until its tensor is freed.

    def keys(self):
        return self.table.keys()

    def metadata(self):
        return self.meta

    def get_tensor(self, key):
        import comfy.utils
        spec = self.table[key]
        a, b = spec["data_offsets"]
        if not 0 <= a <= b <= len(self.data) - self.offset:
            raise ValueError("Invalid tensor offsets")
        dtype = comfy.utils._TYPES[spec["dtype"]]
        if a == b:
            return torch.empty(spec["shape"], dtype=dtype)
        view = self.data[self.offset + a:self.offset + b]
        return torch.frombuffer(view, dtype=dtype).view(spec["shape"])


def mapped_open(path, *args, **kwargs):
    if kwargs.get("device") == "cpu" and Path(path).resolve() in paths.values():
        return MappedWeights(path)
    return original_open(path, *args, **kwargs)


safetensors.safe_open = mapped_open
import comfy.options
comfy.options.enable_args_parsing()
import torch
import folder_paths
import nodes

torch.set_num_threads(3)
for key, path in paths.items():
    folder_paths.add_model_folder_path(key, str(path.parent), is_default=True)
    if Path(folder_paths.get_full_path_or_raise(key, path.name)).resolve() != path:
        raise RuntimeError(f"Model path conflict: {path}")


def save_tensor(value, filename):
    tmp = out / (filename + ".tmp")
    torch.save(value, tmp)
    tmp.replace(out / filename)


def input_images():
    import hashlib
    import numpy as np
    from PIL import Image, ImageOps

    images = []
    for path, expected in zip(json.loads(os.environ.get("H3_INPUTS", "[]")),
                              job.get("images", []), strict=True):
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Input image changed during generation")
            f.seek(0)
            with Image.open(f) as raw:
                rgb = ImageOps.exif_transpose(raw).convert("RGB")
                fitted = ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS)
                images.append(torch.from_numpy(np.array(fitted)).float().div_(255).unsqueeze(0))
    return images


def keyframes():
    vae = nodes.VAELoader().load_vae(paths["vae"].name)[0]
    frames = []
    for index, image in zip((0, count - 1), input_images()):
        latent = vae.encode(image).cpu()
        if not torch.isfinite(latent).all():
            raise ValueError("Invalid keyframe latent")
        frames.append({"resolved_frame_index": index, "latent": latent})
    save_tensor(frames, "keyframes.pt")


def encode():
    clip = nodes.CLIPLoader().load_clip(paths["text_encoders"].name, "minimax", "cpu")[0]
    tokens = clip.tokenize(job["prompt"], images=input_images())
    save_tensor(clip.encode_from_tokens_scheduled(tokens), "conditioning.pt")


def sample():
    from comfy_extras import nodes_custom_sampler as cs, nodes_minimax_h3 as h3
    cond = torch.load(out / "conditioning.pt", map_location="cpu", weights_only=True)
    if job.get("images"):
        import node_helpers
        frames = torch.load(out / "keyframes.pt", map_location="cpu", weights_only=True)
        cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": frames})
    latent = h3._empty_av_latent(width, height, count)[0]
    model = nodes.UNETLoader().load_unet(paths["diffusion_models"].name, "default")[0]
    model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, paths["loras"].name, 1.0)[0]
    guide = cs.BasicGuider.execute(model, cond)[0]
    sigmas = cs.BasicScheduler.execute(model, "simple", 4, 1.0)[0]
    noise = cs.RandomNoise.execute(job["seed"])[0]
    sampler = cs.KSamplerSelect.execute("res_multistep")[0]
    result = cs.SamplerCustomAdvanced.execute(noise, guide, sampler, sigmas, latent)[0]
    video = result["samples"].unbind()[0].cpu().clone()
    if not torch.isfinite(video).all():
        raise ValueError("Non-finite latent")
    save_tensor(video, "latent.pt")


def decode():
    video = torch.load(out / "latent.pt", map_location="cpu", weights_only=True)
    vae = nodes.VAELoader().load_vae(paths["vae"].name)[0]
    frames = nodes.VAEDecode().decode(vae, {"samples": video})[0]
    if tuple(frames.shape) != (count, height, width, 3):
        raise ValueError(f"Unexpected frame shape: {frames.shape}")
    tmp = out / "pending.mp4"
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-framerate", "24", "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for frame in frames:
            if not torch.isfinite(frame).all():
                raise ValueError("Non-finite pixels")
            process.stdin.write((frame.clamp(0, 1) * 255).byte().cpu().numpy().tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg encoding failed")
    tmp.replace(out / "video.mp4")


with torch.inference_mode():
    {"encode": encode, "keyframes": keyframes, "sample": sample, "decode": decode}[stage]()

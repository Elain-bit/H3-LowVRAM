# H3-LowVRAM

**Local MiniMax H3 video on an 8 GB VRAM / 16 GB RAM Windows laptop.**

[简体中文](README.md) · [Benchmark](BENCHMARK.md) · [AI-generated sample](examples/leaf.mp4)

![AI-generated frames of a leaf falling onto still water](examples/frames.jpg)

Powered by MiniMax H3. This independent experiment rendered silent 1344 × 768 videos at 24 fps (124 frames, 5.17 seconds) on an RTX 5070 Laptop GPU, 16 GB RAM and an NVMe SSD. With GPU partial-load encoding and Windows `PrefetchVirtualMemory` + per-block `VirtualUnlock` scheduling, a cold 768p first-frame run dropped from **19 min 00 s** to **9 min 08 s** (~**8 min 23 s** with cross-task feature cache hit), excluding downloads and preflight checks. See [BENCHMARK.md](BENCHMARK.md). This is a measured configuration; other machines with the same capacity may behave differently.

## How it works

A small supervisor starts three separate Python processes for text input and a fourth VAE encoding process for image inputs. Process exit releases the previous stage's allocations. Read-only memory maps let Windows page model weights in on demand. By default, `--encode-device gpu` runs Qwen3-VL 32B NVFP4 with GPU partial offloading (`--reserve-vram 1.5`, peak ~4.9–5.4 GB VRAM; pass `--encode-device cpu` to fall back to CPU). The pruned INT8 FL2VA model with the four-step Turbo LoRA runs in ComfyUI's `--novram` mode paired with `PrefetchVirtualMemory` (before CUDA transfer plus 1-block lookahead) and per-block `VirtualUnlock` working-set trimming, writing `latent.pt` bit-identically. The video VAE runs in `--lowvram` mode and pipes RGB frames to FFmpeg for H.264 output.

Text-to-video, first-frame, first/last-frame generation and a lightweight local Web UI (`webui.py` / `start_webui.bat`, bound strictly to `127.0.0.1`) are supported. No audio, multi-reference conditioning or weights are included. No changes to Windows settings or ComfyUI source files are required. Memory pressure can temporarily slow down the whole machine.

## Setup

Use PowerShell from this repository. Tested with Windows x64, Python 3.13.12, PyTorch 2.12.1+cu130, NVIDIA driver 617.42 and [ComfyUI v0.42.1](https://github.com/Comfy-Org/ComfyUI/tree/v0.42.1). Install FFmpeg with libx264 and ffprobe on PATH. Allow at least 60 GB free SSD space beyond the existing environment and leave extra room for paging. See the [manual installation guide](https://github.com/Comfy-Org/ComfyUI#manual-install-windows-linux).

```powershell
$Comfy = "D:\AI\ComfyUI"
$Py = "$Comfy\.venv\Scripts\python.exe"
$Models = "$Comfy\models"
```

For a fresh environment only, with Python 3.13, Git and a compatible driver installed, use the following commands. Skip this block for an existing ComfyUI installation and adjust the paths above to match it.

```powershell
git clone --branch v0.42.1 --depth 1 https://github.com/Comfy-Org/ComfyUI.git $Comfy
py -3.13 -m venv "$Comfy\.venv"
& $Py -m pip install torch==2.12.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
& $Py -m pip install -r "$Comfy\requirements.txt"
```

Review the [upstream model license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), including territorial and commercial terms. Use the four files listed in [models.json](models.json) from [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3). Preserve their subdirectories. If already installed, skip the first two commands below. Download size is about 41.43 GB.

```powershell
& $Py -m pip install huggingface_hub
& $Py download.py --models $Models --download
& $Py run.py --comfy $Comfy --models $Models --verify --check
```

## Generate

```powershell
# Five-frame smoke test
& $Py run.py --comfy $Comfy --models $Models --out runs\smoke
# Reproduce the leaf example
& $Py run.py --comfy $Comfy --models $Models --size 1344x768x124 --out runs\leaf
# Custom prompt
& $Py run.py --comfy $Comfy --models $Models --size 960x544x124 --seed 42 --prompt "A paper boat drifts down a quiet stream in warm sunlight." --out runs\boat
```

Use a fresh directory per job. Dimensions must be multiples of 32 with area up to 1344 × 768. Allowed frame counts are 5, 22, 39, 56, 73, 90, 107 and 124. Output is video.mp4 in the chosen directory. The job.json file includes the prompt.

Cross-task feature caching is enabled by default in `.cache/` (configure with `--cache-dir` or disable with `--no-cache`). `conditioning.pt` is keyed by image digests and order, preprocessing, width, height, prompt, text-encoder hash, `--encode-device` and ComfyUI version (excluding seed and frame count). `keyframes.pt` is keyed by image digests and order, preprocessing, width, height, frame count and VAE hash (excluding prompt and seed). Cache writes are atomic and SHA-256 verified on read; corrupted entries are automatically evicted and recomputed. Metadata JSON files do not store raw prompts or image paths, but cached `.pt` tensors contain private features and `.cache/` is gitignored.

To recover from an interruption, repeat the same command with `--resume`. The supervisor checks the job configuration and recorded hashes, then restarts at the first incomplete stage. Sampling restarts from step one if interrupted. Use a new directory after software changes. Only load trusted checkpoints and your own run directories.

## Image to video

AI-generated [start](examples/first.png) · [end](examples/last.png) · [single input](examples/first-only.mp4) · [both inputs](examples/first-last.mp4)

Supply a local PNG, JPEG or WebP still with --first-frame. Optionally add --last-frame. Both are auto-oriented and center-cropped to the requested aspect ratio. Use a motion prompt. Keyframes guide the model and are not pasted into the output. Keep both originals for --resume, which checks content hashes. Treat stored image features as private.

```powershell
& $Py run.py --comfy $Comfy --models $Models --size 512x288x39 --first-frame examples/first.png --prompt "A green leaf falls onto the clear pond, sending circular ripples across the surface. Fixed camera." --out runs\single
& $Py run.py --comfy $Comfy --models $Models --size 512x288x39 --first-frame examples/first.png --last-frame examples/last.png --prompt "A green leaf falls onto the clear pond, sending circular ripples across the surface. Fixed camera." --out runs\pair
```

## Local Web UI (optional)

For drag-and-drop image upload, live stage progress and history playback without extra dependencies or VRAM overhead, launch the localhost-only Web UI (delegates all work to `run.py`):

```powershell
& $Py -u webui.py --comfy $Comfy --models $Models
```

Configured paths are saved locally in gitignored `webui.local.json`; afterwards you can double-click `start_webui.bat`.

## Local MCP Server (optional)

`mcp_server.py` implements a zero-dependency stdio MCP server exposing `h3_check_environment`, `h3_start_generation`, `h3_job_status`, `h3_cancel_job`, and `h3_list_videos` with single-job locking. Add it to your MCP client's `mcp_config.json` (adjust paths to your local checkout):

```json
{
  "mcpServers": {
    "h3-lowvram": {
      "command": "D:\\AI\\ComfyUI\\.venv\\Scripts\\python.exe",
      "args": ["-u", "D:\\path\\to\\H3-LowVRAM\\mcp_server.py"],
      "env": {
        "PYTHONUTF8": "1",
        "H3_COMFY": "D:\\AI\\ComfyUI",
        "H3_MODELS": "D:\\AI\\ComfyUI\\models"
      }
    }
  }
}
```

## Troubleshooting

- Windows error 1455 or a process disappearing often means system commit pressure. Close other GPU and memory-intensive programs, check free disk space and Windows Task Manager. The test laptop used a system-managed page file.
- A PyTorch warning about a non-writable buffer is expected for mapped weights. Never write to these tensors in place. Avoid training, custom patches or weight merging in the worker.
- For CUDA memory errors, pass `--encode-device cpu` if encoding runs out of VRAM, or try `512x288x22` before a full render (smaller sizes change the result).
- Missing _TYPES or native H3 nodes may indicate a version mismatch. The worker depends on internal ComfyUI APIs.

## Credits

[MiniMax](https://github.com/MiniMax-AI/MiniMax-H3), [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo). [Magnitude](https://github.com/magnitudedev/magnitude) inspired the tiered memory approach. This project uses ComfyUI directly. Code is GPL-3.0-only. See [NOTICE](NOTICE) for third-party terms. The sample and contact sheet are AI-generated.

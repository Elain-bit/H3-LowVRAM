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
# Generate a new leaf clip with the default Chinese prompt
& $Py run.py --comfy $Comfy --models $Models --size 1344x768x124 --out runs\leaf
# Custom prompt
& $Py run.py --comfy $Comfy --models $Models --size 960x544x124 --seed 42 --prompt "A paper boat drifts down a quiet stream in warm sunlight." --out runs\boat
```

Use a fresh directory per job. Regular dimensions are multiples of 32, with sides up to 1344 and area up to 1344 × 768. Allowed frame counts are 5, 22, 39, 56, 73, 90, 107 and 124. Output is video.mp4 in the chosen directory. The job.json file includes the prompt.

### Chinese, speed and quality

Pass Chinese text directly with `--prompt` or a UTF-8 file with `--prompt-file examples/leaf-zh.txt`. Text is processed locally. The Web UI has optional Chinese camera phrases, up to four sequential takes with incrementing seeds, and explicit controls to recall parameters. Check the images separately before resubmitting.

| Profile | Steps | LoRA | CRF | Behavior |
|---|---:|---:|---:|---|
| standard | 4 | 1.0 | 16 | Original dense sampling |
| fast | 4 | 1.0 | 16 | Experimental SOL sparse attention on eligible layers and long sequences |
| detail | 6 | 0.8 | 13 | Experimental alternative for same-seed comparisons |
| base | 20 | 0 | 13 | No acceleration LoRA |

Use `--profile fast` only on a compatible GPU with SOL support in ComfyUI and comfy-kitchen. Sampling changes can alter motion and detail. More steps may help some shots. Override compression using `--crf 10` through `--crf 23`. Lower values typically produce larger files.

The 8 GB laptop completed 124-frame landscape full HD jobs using cached input features for two reference images and a Chinese prompt. Standard took 63 min 43 s and matched the original standard MP4 byte for byte. Fast took 40 min 42 s and changed some details. Portrait output filters were tested separately. For experimental full HD, use `--size 1920x1080x124` or `--size 1080x1920x124`. The model samples on a 32-pixel grid with a short side of 1088. FFmpeg crops four pixels off both edges of that axis. Long sequences use head-wise attention and tiled MLP rows for lower peak memory. For a separate Lanczos upscale, use `--size 1344x768x124 --upscale` or the portrait equivalent. See [ComfyUI guidance on H3 resolution](https://docs.comfy.org/tutorials/video/minimax/minimax-h3) and [test notes](BENCHMARK.md).

Stage caching is enabled in `.cache/` by default. Set `--cache-dir` or use `--no-cache` to bypass reuse. Repeated jobs may hit all stages including the MP4. Changing just the seed resamples. Changing CRF or upscale can reuse the RGB frames straight from the VAE. The latent, RGB and MP4 caches each retain up to approximately 1 GiB. Use `--no-frame-cache` to skip raw frames. The frame cache requires 2 GiB of free space beyond the size of the new file. Hashes are checked on read. Keep all cached features, videos, local settings and `runs/.ui_uploads/` private. After changing model files or local ComfyUI code, verify the weights and use a fresh cache. Run `inspect_run.py runs/leaf` to audit a completed job locally.

### Compare modes without uploading the inputs again

The history action 再生成一版 keeps the prompt, images, canvas and frame count. It verifies the source job's conditioning and keyframe files. Pick another seed or profile to sample a new version.

```powershell
& $Py run.py --comfy $Comfy --models $Models --variant-of runs/leaf --profile fast --out runs/leaf_fast
```

For standard and fast runs with matching seed, weights, features, schedule and runtime, H3 can reuse a fully dense first prediction. An exact tensor and sigma check precedes reuse. Detail and base always use separate schedules. The additional cache is capped at about 256 MiB. Either `--no-step-cache` or `--no-cache` disables sharing.

In the Web UI history, click 设为对照 on the reference video and 与 A 对比 on the second clip. A new tab shows both videos, seeds and sampling times.

Open [compare.html](compare.html) locally. Choose 换片 for each of two local clips, then drag the divider or use side-by-side playback. The timeline assumes 24 fps. Browser seeking is approximate. For a full-resolution, frame-by-frame decode of matching output sizes and lengths, run the following command. It also writes a new offline player with relative links to both MP4s. Keep the directory structure intact.

```powershell
& $Py inspect_run.py runs/leaf runs/leaf_fast --viewer runs/compare01.html
```

### Pause, recover and re-export

In the Web UI, choose 本步完成后暂停 during sampling. Wait for 已暂停 before closing the terminal. Choose 继续生成 in the history to finish the interrupted take. Remaining batch takes need a new request. Immediate cancellation drops the unfinished step.

The sampler saves model predictions and SOL statistics inside `.h3-steps/`. It rebuilds its numerical history using the original noise and replays matching evaluations until the first missing, corrupt or stale entry. The supervisor removes these temporary tensors once the final latent and its record are committed. Use `--no-step-cache` to disable saving and replay. The `--no-cache` flag affects cross-job caching only.

```powershell
# Pause after a newly computed second step (exit code 75), then resume
& $Py run.py --comfy $Comfy --models $Models --size 1344x768x39 --out runs/park --pause-after-step 2
& $Py run.py --comfy $Comfy --models $Models --recover-run runs/park
# Export a new copy from the completed job
& $Py run.py --comfy $Comfy --models $Models --from-run runs/park --upscale --crf 13 --out runs/park_hd
```

Recovery uses the internal feature files once `recovery.json` exists. For interruptions during encoding, repeat the original command with `--resume` and identical input files. Re-export needs the original `job.json`, `sample.json` and `latent.pt`. It uses decoded RGB when available and falls back to the VAE. The original MP4 is untouched. The MCP tool also accepts `variant_of`, `from_run` or `recover_run` with a local name from `h3_list_videos`. Use a new directory after software changes. Only load trusted checkpoints and your own run directories.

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

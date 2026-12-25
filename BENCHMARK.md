# Reproducing the experiment / 复现实验

**AI-generated media · Powered by MiniMax H3**

| Setting | Value |
| --- | --- |
| Device | NVIDIA RTX 5070 Laptop GPU, 8 GB VRAM |
| Host | Windows x64, 16 GB RAM, NVMe SSD, system-managed paging |
| Runtime | Python 3.13.12, ComfyUI 0.42.1, PyTorch 2.12.1+cu130 |
| Weights | [Four pinned files](models.json), 41,424,780,343 bytes |
| Sampler | res_multistep, simple, denoise 1.0, 4 steps, LoRA 1.0 |
| Seed | 31 |
| Output | H.264, yuv420p, CRF 16, 1344×768, 24 fps, 124 frames, silent |
| Prompt | A tiny green leaf floating on clear water in sunlight. Silent. |

[AI-generated video](examples/leaf.mp4) · [Contact sheet](examples/frames.jpg)

## Development measurements / 开发阶段记录

| Experiment | Sampling process | Decode process | Notes |
| --- | ---: | ---: | --- |
| 768p baseline | 12:07 | 1:25 | PNG export, separate mux time excluded |
| 768p CUDA async allocator | 11:28 | 1:03 | Direct MP4 |
| 768p independent VAE retests | reused | 0:37 / 0:40 | Same saved latent, --lowvram |
| 960×544 preview | 7:40 | 0:52 | Different pixels, direct MP4 |

These earlier runs reused cached text conditioning. They exclude prompt encoding and download time. They are individual observations, not a controlled performance average. A 12-minute estimate combining separate trials is not an end-to-end measurement.

开发阶段的计时复用了提示词编码。最快的单独解码记录不能当作完整生成耗时。分辨率变化会改变画面。显存、内存、系统提交上限和 SSD 会共同影响结果。

## Verification / 如何核验

Run the 1344x768x124 example in the README with a new output directory. Inspect encode.json, sample.json and decode.json for wall times and hashes. Only compare speed with identical settings. Keep the prompt private if needed.

在空目录复现，检查三个阶段的 JSON 记录。即使同一种子，其他驱动、硬件或编码器版本也可能产生不同字节。可使用以下命令核对样片与本机文件。

```powershell
Get-FileHash examples/leaf.mp4,runs/leaf/video.mp4 -Algorithm SHA256
ffprobe -v error -show_entries stream=width,height,nb_frames,r_frame_rate,duration runs/leaf/video.mp4
```

The CPU-only tests need Python 3.11+, Pillow and FFmpeg. They cover CLI constraints, the weight manifest, reference video metadata and mocked stage recovery. They do not run the GPU model.

```powershell
python -m unittest discover -s tests -v
```

## v0.1.0 full run / 发布前完整实测

One fresh job using this repository and the default prompt, with an empty output directory. The stage total includes model loading, prompt encoding and MP4 export. Download, initial weight verification and environment checks are excluded.

| Stage | Seconds |
| --- | ---: |
| CPU text encoding / 提示词编码 | 125.18 |
| Sampling / 主模型采样 | 698.37 |
| Decode + export / 解码与导出 | 43.23 |
| **Total / 合计** | **866.78** |

三个进程合计约 14 分 27 秒，未复用提示词缓存。此数据只代表一次实测，不包含模型下载、首次校验或环境检查。输出与开发阶段的绿叶样片逐字节相同。

MP4 SHA-256: `67389f4cc18e725fa9402ea74379bc4872f1e8aaa638108e20f611938ad5ba3d`

## Image conditioning / 首尾帧测试

AI-generated inputs from frames 0 and 72 of the original leaf sequence. Same seed (31), prompt, 512×288, 39 frames at 24 fps, four steps. Each test used a fresh job. The two resulting clips are 1.625 seconds long.

| Input | Text + vision | Keyframe VAE | Sampling | Export | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 144.70 s | 20.04 s | 323.68 s | 18.28 s | 506.70 s |
| First + last | 191.42 s | 20.09 s | 319.78 s | 18.24 s | 549.53 s |

Mean absolute RGB error (0–255) of the decoded final frame against the fitted target fell from 32.63 to 19.03 when the last image was supplied. This measures endpoint alignment on one example, not perceptual quality or motion. No input frames were spliced into the videos.

首图模式与首尾双图模式分别完整跑通。以上是 512×288 短片测试。使用 README 中带图的命令复现。

## 768p first and last frames / 768p 首尾帧实测

The same two AI-generated input PNGs, motion prompt and seed 31 as the paired test above. Change --size to 1344x768x124 and --out to runs/ends768. Silent MP4, 124 frames at 24 fps, 5.167 seconds. One fresh job on the same laptop.

| Stage | Seconds |
| --- | ---: |
| Text + vision | 578.81 |
| Keyframe VAE | 16.18 |
| Sampling | 756.62 |
| Decode + export | 43.04 |
| Total | 1394.65 |

四个阶段合计约 23 分 15 秒。解码后首帧、末帧与各自原图的 RGB 平均绝对误差分别为 6.90 和 7.84（0–255）。

## 768p single first frame and lossless optimization / 768p 单图基线与无损提速实测

Same laptop, same motion prompt, `examples/first.png`, `1344x768x124`, 24 fps, 4 steps (`res_multistep`, `simple`, LoRA 1.0), seed 31. Both runs below used fresh cold starts (no cached features reused).

| Stage | Baseline (`runs/single768`) | Optimized cold (`runs/single768_v2`, `--no-cache`) | Speedup |
| --- | ---: | ---: | ---: |
| Text + vision (`encode`) | 350.16 s | 31.76 s | 11.0× |
| Keyframe VAE (`keyframes`) | 16.87 s | 13.91 s | 1.2× |
| Sampling (`sample`) | 729.36 s | 461.67 s | 1.58× |
| Decode + export (`decode`) | 43.41 s | 40.84 s | 1.06× |
| **Total / 合计** | **1139.80 s (19m 00s)** | **548.18 s (9m 08s)** | **2.08× (-51.9%)** |

Key measurements and lossless verification:

- **Per-step sampling stability**: baseline steps were `130.7 s → 195 s → 196 s → 196 s` due to Windows WDDM cold-mmap H2D page-fault stalls (`~0.24 GB/s` on steps 2–4). Pairing `PrefetchVirtualMemory` (before `cast_to` + 1-block lookahead) with per-block `VirtualUnlock` working-set trimming flattened all four steps to `113.5 s → 112.9 s → 112.8 s → 112.8 s` with **bit-exact identical** `latent.pt` (`exact_equal=True`).
- **GPU partial-load encoding**: default `--encode-device gpu` (`--reserve-vram 1.5`) kept peak VRAM at `4.92 GB` (single image) and `5.38 GB` (dual image; dual-image 768p encoding dropped from `578.81 s` to `40.10–42.80 s`, `13.5–14.4×` faster, `cos_sim=0.999964` vs CPU encoding). CPU fallback (`--encode-device cpu`) also improved from `350.16 s` to `188.5–193.6 s` by raising PyTorch CPU threads from `3` to `min(8, cpu_count)`.
- **Why prefix KV cache was not kept on GPU**: although MiniMax H3 places images before text in causal Qwen3-VL, GPU encoding is weight-transfer bound (~40 s for 15.68 GB regardless of sequence length), so suffix-only KV replay (`41.16 s`) offered no speedup over full GPU encoding (`40.10 s`) while costing ~400 MB disk per image pair.
- **Cross-task feature cache**: verified on `320x192x5` seed sweep (`seed 31 → 32`): `encode` dropped from `31.57 s` to `0.03 s` and `keyframes` from `14.21 s` to `0.02 s` with identical SHA-256. On 768p single-image runs with a cache hit (e.g. changing `--seed`), total time drops to ~`503 s` (~`8m 23s`).
- **Visual fidelity**: baseline first-frame RGB MAE vs fitted `examples/first.png` is `7.08` (MP4 SHA-256 `928a1f8b79bd199b2d7001109ea3ea3283ace1ce529b5beb2988853f698f36b1`); optimized cold run first-frame MAE is `7.12` (MP4 SHA-256 `f2fe3cab23a37e938017a2551c113770d29507d8f3c89b9987e2cd92cf6932fe`), visually indistinguishable in frame-by-frame inspection.

同机同参数下，768p 单图冷启动总耗时由 **19 分 00 秒（1139.80 s）降至 9 分 08 秒（548.18 s，提速 2.08 倍）**，分辨率、帧数、4 步采样器、种子与编码质量参数保持不变。命中跨任务特征缓存（如仅换种子）时可再省去编码和关键帧阶段，总耗时约 **8 分 23 秒**。

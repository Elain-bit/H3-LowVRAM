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

四个阶段合计约 23 分 15 秒。解码后首帧、末帧与各自原图的 RGB 平均绝对误差分别为 6.90 和 7.84（0–255）。这是双图单次实测，未测试相同分辨率下的单图模式。

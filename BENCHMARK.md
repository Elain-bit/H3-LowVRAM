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

The CPU-only tests need Python 3.11+ and FFmpeg. They cover CLI constraints, the weight manifest, reference video metadata and mocked stage recovery. They do not run the GPU model.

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

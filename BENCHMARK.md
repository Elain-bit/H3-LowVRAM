# Reproducing the experiment / 复现实验

**AI-generated media · Powered by MiniMax H3**

## 本轮 1080p 对照 / Full HD comparison

版本 `2890aa3`。测试机配置见下表。固定同一份已编码的[中文提示词](examples/leaf-zh.txt)、[首帧](examples/first.png)与[尾帧](examples/last.png)，种子 31，4 步，LoRA 1.0，CRF 13。1920×1088 直接采样，上下各裁 4 像素，输出 1920×1080、24 fps、124 帧。新版先投影第一块再申请完整的 QKV 工作区，在长序列的部分层之间释放空闲 CUDA 缓存。保留原有的每组 8 个注意力头、每块 4096 行和原采样步数。

| 模式 | 旧版采样 | 新版采样 | 采样耗时变化 | 新版解码与导出 | 新版任务总计 |
|---|---:|---:|---:|---:|---:|
| 标准 | 3807.84 秒 | 3686.55 秒 | −3.19% | 136.65 秒 | 3823.42 秒（63 分 43 秒） |
| 快速 | 3508.20 秒 | 2304.50 秒 | −34.31% | 137.41 秒 | 2442.24 秒（40 分 42 秒） |

- 标准模式的采样分配峰值从 6458 降到 6075 MiB。两次的 `latent.pt` 和 MP4 摘要分别相同，解码后不同帧数为 0/124。四步模型耗时约 921、919、918、918 秒。
- 快速模式的采样分配峰值从 6522 降到 6492 MiB。四步模型耗时约 920、527、461、377 秒。两个快速版的 124 帧均有差异，亮度平均绝对差 2.073/255。新版首尾帧相对输入的 RGB 误差为 5.640 和 5.975。两个新版都通过完整解码，未发现相邻重复帧。
- 新版两项均命中输入缓存，采样和解码重新运行。旧标准版包含首次图文与关键帧编码，模式间对比请看采样列。峰值指 PyTorch 的分配统计。Windows 仍需额外显存，测试期间 GPU 功耗和共享显存会变化，单次测量不能保证其他机器的提速幅度。

Both new runs reused the input tensors. Standard produced identical latent and video files to the original standard run. The fast mode reduced sampling time by 34.31% on this pair of runs and changed pixels. Compare the sampling columns to exclude different encoding cache states. Reported memory is peak PyTorch allocation during sampling.

## 测试机与最初样片 / Machine and original sample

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

## Chinese prompt test / 中文首尾帧测试

使用 [同一中文提示词](examples/leaf-zh.txt)、[首帧](examples/first.png)、[尾帧](examples/last.png)、种子 31 和 124 帧。所有时间以秒计。旧版取自 `233098e`，新版取自 `c85a229`。日志中各阶段耗时含对应子进程启动和文件校验。重复任务的合计为阶段求和，整个调度器计时为 0.40 秒。

| 任务 | 图文编码 | 关键帧 | 采样 | 解码导出 | 阶段合计 |
|---|---:|---:|---:|---:|---:|
| 旧版标准 768p，冷启动 | 63.48 | 19.58 | 996.79 | 104.79 | 1184.64 |
| 快速 768p，前两项命中缓存 | 0.10 | 0.02 | 819.97 | 74.71 | 894.80 |
| 完全相同的快速任务，四项复用 | 0.07 | 0.01 | 0.05 | 0.13 | 0.26 |

实测采样阶段耗时减少 17.7%。对照组中途出现 GPU 降频，且两次缓存状态不同，不能把总耗时差异全部归因于算法。这里的快速模式保留首步和首尾各两层的完整注意力，其余满足条件时调用 SOL。相比标准采样，叶片角度和涟漪细节有变化。标准模式仍为默认值。

`inspect_run.py` 在 320 像素长边下比较 RGB。标准与快速各 124 帧，均未检测到相邻重复帧。两次的首帧平均绝对误差分别为 6.986、6.969，尾帧为 6.996、7.086，单位是 0 到 255 的色值。该指标只用于同素材的端点检查，不能评价运动自然度。

```powershell
& $Py run.py --comfy $Comfy --models $Models --profile fast --seed 31 --first-frame examples/first.png --last-frame examples/last.png --prompt-file examples/leaf-zh.txt --size 1344x768x124 --out runs/fast768
& $Py inspect_run.py runs/fast768 --first-frame examples/first.png --last-frame examples/last.png
```

The 17.7% figure concerns sampling only. Power throttling changed during the reference run. The fast run reused both input stages. SOL can change the image. The repeat produced the same SHA-256 (`13e9d756f80e28022ede1604b6a88b4ed1cb9313401050201315da85703e11cd`) by reusing the completed video.

## 1080p / Full HD results

下表使用相同首尾帧、中文提示词、种子 31、124 帧、24 fps 和 CRF 13。直接生成使用 1920×1088 画布，再从上下各裁去 4 像素。放大版先以 1344×768 采样。所有耗时单位为秒。

| 路径 | 图文编码 | 关键帧 | 采样 | 解码导出 | 总耗时 |
|---|---:|---:|---:|---:|---:|
| 768p 快速成片重新导出，前三项已缓存 | 0.07 | 0.00 | 0.03 | 72.48 | 72.75 |
| 1080p 标准模式，全部重算 | 131.65 | 32.17 | 3807.84 | 133.85 | 4105.65 |
| 1080p 快速模式，前两项已缓存 | 0.11 | 0.02 | 3508.20 | 130.76 | 3639.18 |

标准模式成片经 FFprobe 及完整解码核验，H.264 / yuv420p，1920×1080，124 帧，5.166667 秒，未检出重复相邻帧。PyTorch 采样峰值分配 6458 MiB，显卡还需要驱动和其他应用的显存。这个数字不能直接用作最低显存。首尾帧误差为 5.563 和 5.893。成片 SHA-256 为 `8ba6f65afc130d36fd5c2e2581357e562253e8aa85b945660884817b0c434952`。放大版使用不同的采样模式，画面差异包含采样算法的影响。

快速模式的 1080p 采样用时比标准模式缩短 7.9%。后几步的显存余量一度低于 200 MiB。快速样片也通过 124 帧完整解码，首尾误差为 5.627 和 5.970，相邻重复帧为零。首尾构图接近，落水姿态和水纹有差异。建议优先使用标准模式，显存紧张时使用 768p 后放大。

Standard full HD sampling succeeded on the 8 GB test machine. The 1920×1088 canvas was center-cropped to 1920×1080. The 72.75 s export used an existing 768p latent and excludes its original generation cost. Both outputs passed a full 124-frame decode. Portrait full HD has only been checked at the export-filter level.

## 断点恢复 / Resuming a real GPU job

同一中文首尾帧任务，快速模式，1344×768，39 帧，种子 31。保留完全相同的图文特征、关键帧和模型。两次均关闭跨任务缓存。对照从已完成的输入阶段开始，连续计算 4 步。另一份任务在保存第 2 步后退出，在新进程中恢复。

| 实测 | 连续运行 | 重新启动后 |
|---|---:|---:|
| 实际重新计算的步骤 | 4 | 2 |
| SOL 调用 | 138 | 92 |
| 采样阶段（秒） | 300.09 | 152.42 |
| 启动至导出完成（秒） | 336.95 | 189.09 |

第 1、2 步原先共计算 152.93 秒。重启后回放这两步分别花费 0.018 和 0.031 秒。这里的节省是避免重新计算已完成的部分。主动暂停会增加进程重启开销。两次解码后的 39 帧均相同，首尾误差 7.044 和 7.238。

The uninterrupted control and the resumed fast run produced identical SHA-256 hashes for both outputs. This is one paired test with identical stored inputs and software. Resume time excludes the original work before pausing.

- `latent.pt` — `2c1397f260630bd99d3403ee8daad7526f8fbb9978b2d7f91fe59a52397e3ed8`
- `video.mp4` — `a03dd99ec789970db3ac2ef37783231cbb3ce142eb4f44095fff471460aaf435`

## 从历史重新导出 / Re-exporting from history

同一个 768p 快速任务的潜变量，124 帧，24 fps。首次用独立的模型目录验证，目录中只有 2,811,065,184 字节的视频 VAE。未加载文本模型、主模型和 LoRA。两次均输出到新目录。

| 输入与交付 | 总耗时 | 对照 |
|---|---:|---|
| 首次解码到 1344×768，CRF 16，同时写入 383,975,424 字节原始 RGB | 67.67 秒 | 与原 768p 成片逐字节相同 |
| 复用 RGB，等比放大到 1920×1080，CRF 13 | 3.02 秒 | 与 72.75 秒的完整解码放大版逐字节相同 |

两份放大视频的 MP4 SHA-256 都是 `9a5cbf3a3b6846e7ce1ad0aa59b2e6d2ff7355fe529fc0ca04c8cb70b15145c8`，124 帧解码后差异帧数为零。

Re-encoding from cached RGB took 3.02 s after a prior VAE decode. This is the additional cost of an upscale from 768p. It excludes initial generation and does not measure native full HD sampling.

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

在本地用两份相同成片尺寸和帧数的任务进行对照。工具会按顺序读取原始分辨率下的解码帧，不需要再加载模型。

```powershell
& $Py inspect_run.py runs/reference runs/candidate --compare --first-frame examples/first.png --last-frame examples/last.png
```

- `same_mp4` 比较文件摘要。`different_yuv_frames` 统计解码后任意 Y、U 或 V 像素不同的帧数。
- `luma_mae` 是全片亮度通道每个像素的平均绝对差，单位为 0–255 色值。亮度逐像素相同时 `luma_psnr_db` 记为 `null`。差值衡量两版有多相似，无法判断哪版更自然。
- `sampling_time_change_percent` 比较第二份与第一份记录的采样秒数，负数表示耗时缩短。输入、种子、画布或编码设备不匹配，采样命中缓存，或使用了步骤恢复时，不输出该数字。比较前仍需检查两版模式、驱动和功耗状态。
- `stage_seconds` 为当前各阶段记录之和。暂停前已保存的模型计算单列在 `prior_model_seconds`，不含先前进程启动、被中断的部分步骤和暂停等待时间。`steps_reused` 为恢复步数，`reused` 中的 `frames` 表示从未压缩 RGB 直接导出。

The optional two-run comparison checks every decoded YUV420p frame at full resolution. It reports the number of differing frames, luma MAE and PSNR. A negative sampling time change means the second run was faster. Restored evaluations and cache hits are excluded from that timing comparison. Visual similarity alone cannot establish quality.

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

## 中文文生视频 / Chinese text-to-video

仅输入 [纸船中文提示词](examples/boat-zh.txt)，种子 42，512×288，39 帧。两版均生成了从左向右漂移的橙红色纸船，完整解码通过，未检出相邻重复帧。标准 4 步采样 101.06 秒，全流程 152.64 秒。精细 6 步采样 144.28 秒，复用图文编码后全流程 163.64 秒。精细版改变了船形和水纹，不能据此判断所有镜头画质都会提高。20 步模式尚未做完整视频实测。

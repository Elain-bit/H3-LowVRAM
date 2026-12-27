# H3-LowVRAM

**8 GB 显存、16 GB 内存的 Windows 笔记本已用 MiniMax H3 实测生成 768p 和横屏 1080p 视频。**

[English](README.en.md) · [运行记录](BENCHMARK.md) · [下载 AI 生成的样片](examples/leaf.mp4) · [代码许可](LICENSE)

![AI 生成的样片，绿叶落入水面，涟漪向四周散开](examples/frames.jpg)

> Powered by MiniMax H3 · 非官方实验项目。上图和样片均由 AI 生成。本仓库只提供推理脚本和示例，不附带模型权重。

测试机为 RTX 5070 Laptop 8 GB、16 GB 系统内存、NVMe SSD。单图历史测试中，1344 × 768、124 帧、24 fps 的静音短片耗时 9 分 08 秒。文生视频、首尾双图、不同功耗下的耗时应分开看。[查看实测条件和阶段耗时](BENCHMARK.md)。同容量机器可能表现不同。

**现在可以直接输入中文。** 已完成环境配置后，双击 `start_webui.bat`，拖入首帧或首尾两张图，输入动作，选「标准」开始生成。留空图片即可文生视频。建议先试 512 × 288 的 39 帧小样，再用 1344 × 768 的 124 帧出片。测试短片和正式片的构图与动态可能不同。

## 如何装下约 41.4 GB 的权重

文生视频使用三个进程，带图时多一个关键帧编码进程。各阶段依次运行，每步完成后退出，让 Windows 回收该进程的内存和显存。中间文件保存在同一个任务目录，可复用的编码特征默认缓存在 `.cache/`。

| 阶段 | 计算方式 | 输出 |
| --- | --- | --- |
| 提示词/图文编码 | 默认 GPU 分层加载 Qwen3-VL 32B NVFP4 AWQ（`--reserve-vram 1.5`，可用 `--encode-device cpu` 回退） | conditioning.pt |
| 关键帧编码（可选） | 视频 VAE 独立编码首图和可选尾图 | keyframes.pt |
| 视频采样 | 剪枝 INT8 FL2VA + 4 步 Turbo LoRA，`--novram` 配合 `PrefetchVirtualMemory` 预读与逐块 `VirtualUnlock` 工作集回收 | latent.pt |
| 视频解码 | 视频 VAE 使用 --lowvram，逐帧送入 FFmpeg | video.mp4 |

只读文件映射让系统按需调入权重页；Windows 下结合传输前批量预读、下一块异步预读和逐块工作集回收，可避免第 2–4 步冷映射缺页停顿并保持采样输出逐字节一致。运行时仍需要足够的系统提交空间、磁盘带宽和 GPU 显存。程序不修改页面文件、驱动或 ComfyUI 源码，也不启动网络服务。

**当前范围** 支持文生视频、单张首图、首尾双图以及极简本地网页工作台（`webui.py` / `start_webui.bat`，仅监听 `127.0.0.1`）。暂不支持多参考图、音频或多任务并发。请先用默认的 5 帧测试连通性，再跑正式样片。

## 1. 准备环境

- Windows x64、支持 CUDA 的 NVIDIA 显卡、NVMe SSD。已有 ComfyUI 时建议另留至少 60 GB 空间，下载缓存和系统页面文件可能需要更多。
- 参考环境为 Python 3.13.12、[ComfyUI v0.42.1](https://github.com/Comfy-Org/ComfyUI/tree/v0.42.1)、PyTorch 2.12.1+cu130、驱动 617.42。使用 ComfyUI 的原生节点，不需要第三方节点。版本变化可能影响内部接口。
- 安装 [FFmpeg](https://ffmpeg.org/download.html)，确保 ffmpeg 和 ffprobe 在 PATH 中，包含 libx264 编码器。

在项目根目录打开 PowerShell。已有 ComfyUI 的用户把下面两个路径改成实际位置。目录中应直接包含 nodes.py 和 comfy_extras 文件夹。

```powershell
$Comfy = "D:\AI\ComfyUI"
$Py = "$Comfy\.venv\Scripts\python.exe"
$Models = "$Comfy\models"
& $Py -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
ffmpeg -version
```

从零安装时可先按照 [ComfyUI 安装指南](https://github.com/Comfy-Org/ComfyUI#manual-install-windows-linux) 准备独立环境。下面是参考命令，需要 Git、Python 3.13 和支持 CUDA 13 的驱动。已有可用环境请跳过，不要覆盖原有安装。

```powershell
git clone --branch v0.42.1 --depth 1 https://github.com/Comfy-Org/ComfyUI.git $Comfy
py -3.13 -m venv "$Comfy\.venv"
& $Py -m pip install torch==2.12.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
& $Py -m pip install -r "$Comfy\requirements.txt"
```

## 2. 获取权重

先阅读 [MiniMax H3 社区许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)，确认所在地区、用途和商业使用条件。代码开源许可不授予模型使用权。

已有模型可直接指定其根目录。对照 [models.json](models.json) 放置 4 个文件，保留 diffusion_models、text_encoders、loras、vae 子目录。也可以从 [Comfy-Org 模型仓库](https://huggingface.co/Comfy-Org/MiniMax-H3) 下载。以下下载命令会传输约 41.43 GB，已有正确文件会跳过。

```powershell
& $Py -m pip install huggingface_hub
& $Py download.py --models $Models --download
& $Py run.py --comfy $Comfy --models $Models --verify --check
```

模型也可以放在其他盘。首次运行务必校验 SHA-256。只使用可信的权重、ComfyUI 环境和自己生成的任务目录。

## 3. 生成第一条视频

```powershell
# 5 帧小测试，验证各阶段能否完成
& $Py run.py --comfy $Comfy --models $Models --out runs\smoke

# 使用默认中文提示词和种子 31 生成一条新的绿叶短片
& $Py run.py --comfy $Comfy --models $Models --size 1344x768x124 --out runs\leaf

# 换一个镜头
& $Py run.py --comfy $Comfy --models $Models --size 960x544x124 --seed 42 --prompt "一艘白色小纸船顺流而下，暖阳映在溪水上。镜头平稳地跟拍。" --out runs\boat
```

尺寸格式为 宽x高x帧数。常规宽高为 32 的倍数，单边不超过 1344，面积最多 1344×768。另可选 1920×1080 或 1080×1920，帧数限定 5、22、39、56、73、90、107、124。短片测试的运动质量可能较低。每次新任务请使用不同的空目录。

## 中文、速度与画质

模型在本地读取中文，不需要翻译服务、API 密钥或英文中转。命令行可用 `--prompt "中文内容"` 或 `--prompt-file "中文提示词.txt"`，二选一。文本文件用 UTF-8 保存，可以换行。网页可导入 .txt，点击运镜短语后可以继续修改，最终以文本框里的内容为准。

先写主体和动作，再写结尾和镜头。首尾双图的提示词重点放在中间的变化。例子见 [落叶提示词](examples/leaf-zh.txt)。

| 采样选项 | 步数 | LoRA 强度 | 导出 CRF | 适合的用途 |
|---|---:|---:|---:|---|
| `--profile standard` | 4 | 1.0 | 16 | 默认，沿用原版工作流的完整注意力 |
| `--profile fast` | 4 | 1.0 | 16 | 实验性 SOL 稀疏注意力，可能改变细节和运动。短序列可能回退到完整注意力 |
| `--profile detail` | 6 | 0.8 | 13 | 增加计算量，适合同种子试拍比较 |
| `--profile base` | 20 | 0 | 13 | 关闭加速 LoRA，耗时长，适合对照实验 |

快速模式依赖支持 SOL 的显卡、ComfyUI 和 comfy-kitchen。精细和原版模式是可选实验，步数增加不保证特定镜头更好。单独指定 `--crf 10` 至 `--crf 23` 可调 H.264 压缩，数值越低一般文件越大。降低压缩不会补出生成时缺失的纹理。

### 两种 1080p 路径

| 目标 | 做法 | 在测试机上实测 |
|---|---|---|
| 优先保持画面 | 直接选实验横屏 1920×1080、标准模式 | 63 分 43 秒，和旧标准版逐帧一致 |
| 缩短采样时间 | 直接选实验横屏 1920×1080、快速模式 | 40 分 42 秒，画面细节和动作可能改变 |
| 现有 768p 任务需要交付 1080p 文件 | 在历史记录中点「重新导出」，选等比放大 | 原始帧命中时 3.02 秒，只有潜变量时约 73 秒 |

前两项使用中文提示词、相同的首尾双图与种子、124 帧、24 fps、CRF 13，均已复用图文和关键帧特征。首次编码需另计。最后一项只计算导出时间。横屏已实测，竖屏已验证导出滤镜，尚未跑完整模型。[完整记录](BENCHMARK.md)

```powershell
# 高分辨率直接生成。初次验证可将 124 换成 22
& $Py run.py --comfy $Comfy --models $Models --size 1920x1080x124 --prompt-file examples/leaf-zh.txt --first-frame examples/first.png --last-frame examples/last.png --crf 13 --out runs/fullhd

# 先在 768p 画布采样，再以 Lanczos 等比放大并裁切
& $Py run.py --comfy $Comfy --models $Models --size 1344x768x124 --prompt-file examples/leaf-zh.txt --first-frame examples/first.png --last-frame examples/last.png --upscale --crf 13 --out runs/upscaled
```

直接生成使用 1920×1088 的模型画布，沿短边两侧各裁掉 4 像素，竖屏同理。长序列按独立的注意力头和前馈层行分块，每个查询仍能访问完整序列。默认 768p 保持原始计算路径。[ComfyUI 的 H3 教程](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)介绍了训练分辨率和放大建议。超出训练尺寸会增加显存和时间，也可能出现结构异常。

## 图生视频与首尾帧

[首图](examples/first.png) · [尾图](examples/last.png) · [单图样片](examples/first-only.mp4) · [首尾帧样片](examples/first-last.mp4)（均为 AI 生成）

用 --first-frame 指定第一帧，添加 --last-frame 指定结束画面。提示词描述动作、运镜和变化。两个输入都是本地静态 PNG、JPEG 或 WebP，尾帧不能单独使用。无需增加模型。

```powershell
# 单图，镜头保持固定
& $Py run.py --comfy $Comfy --models $Models --size 512x288x39 --first-frame "examples/first.png" --prompt "一片绿色的叶子缓缓飘落到水面上，涟漪向外扩散。固定镜头。" --out runs\single

# 首尾帧，用中间动作衔接
& $Py run.py --comfy $Comfy --models $Models --size 512x288x39 --first-frame "examples/first.png" --last-frame "examples/last.png" --prompt "一片绿色的叶子缓缓飘落到水面上，涟漪向外扩散。固定镜头。" --out runs\pair
```

输入会按 EXIF 方向旋转、居中裁切到目标比例并缩放。建议两图比例、构图和光照接近。竖屏可使用 288x512x39。模型根据图像生成关键帧，不会强行拼入原图，细节可能变化。用 --resume 时请再次指定原始图片，程序会核对文件内容哈希。任务目录含图像特征，按私密素材管理。

## 本地网页界面（可选）

如果不想每次输入命令行，可以直接运行零额外依赖的本地网页工作台（仅绑定 `127.0.0.1`，不占显存，底层调用相同的四进程 `run.py`）：

```powershell
& $Py -u webui.py --comfy $Comfy --models $Models
```

首次填写并启动任务后，目录会自动保存在本地 `webui.local.json`（已列入 `.gitignore`），之后在项目目录直接双击 **`start_webui.bat`** 即可自动打开浏览器，支持拖入首图/尾图、快捷分辨率预设、实时 4 阶段进度条与历史成片预览。

## 作为本地 MCP Server 给其他 Agent 调用（可选）

项目内置零额外依赖的 stdio MCP 服务 [mcp_server.py](mcp_server.py)，可接入 Antigravity、Cursor、Claude Desktop、Codex 等支持 MCP 的客户端，提供 `h3_check_environment`、`h3_start_generation`、`h3_job_status`、`h3_cancel_job`、`h3_list_videos` 五个工具（内置单任务锁防爆内存）。在客户端的 `mcp_config.json` 中添加（将路径改为本机实际位置，或在同目录配置 `webui.local.json`）：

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

## 4. 跨任务缓存与中断续跑

默认使用 `.cache/`，可用 `--cache-dir` 自定义或 `--no-cache` 关闭跨任务缓存。每个任务仍在自己的目录中保存完整输出。网页的「连续生成」按种子递增，串行生成 1 到 4 版，当前批次出错或停止后不再启动后续版本。历史成片的「复用参数」会取回提示词和设置，图片需要自行核对。

| 操作 | 重做的阶段 |
|---|---|
| 所有参数和输入都相同 | 命中完整缓存时只复制并校验文件 |
| 只调整 CRF 或切换 `--upscale` | 有原始帧时仅运行 FFmpeg，否则从潜变量解码并导出 |
| 改种子或采样模式 | 采样、解码和导出 |
| 改提示词，仍用同样的图和尺寸 | 图文编码、采样、解码和导出 |
| 只改帧数 | 采样、解码和导出，首尾双图还会重算关键帧索引 |

潜变量、原始 RGB 帧和 MP4 三类缓存分别最多约 1 GiB。过期清理不影响任务目录。原始帧仅在写入后预计还剩 2 GiB 以上空间时保存。`--no-frame-cache` 仅关闭原始帧读写。命中时检查文件 SHA-256。模型文件的完整性可用 `--verify --check` 验证。修改底层环境、模型或本地补丁后建议更换缓存目录。缓存包含特征、潜变量和成片，任务目录包含提示词，网页上传原图保存在 `runs/.ui_uploads/`。请将这些本地文件按私密数据保管。

用 `& $Py inspect_run.py runs/fullhd --first-frame examples/first.png --last-frame examples/last.png` 可离线检查实际尺寸、帧数、文件摘要、阶段耗时、帧间变化和首尾误差。后两项仅供同素材对照，不等于主观画质评分。

- **编码设备切换**：默认 `--encode-device gpu`（8 GB 显存下峰值约 4.9–5.4 GB）；若其他软件占用了显存，可加 `--encode-device cpu` 回退到 CPU 编码。

### 并排看两段成片

工作台里有两条以上成片时，在第一条上点「设为对照」，在第二条上点「与 A 对比」。新标签页会同时打开两段成片，显示各自的种子和采样记录。可以在不重新生成的情况下切换比较对象。

也可以直接打开 [compare.html](compare.html)，用「换片」选择本机的两段视频。可以拖动分界线、切换并排、慢放，或用 ← → 对照相邻帧。播放器按 24 fps 定位，实际显示时间受浏览器解码影响。页面不上传视频。

要检查每一帧的像素差异，选两条尺寸、帧数相同的任务，运行下面的命令。终端会输出全分辨率解码的比较结果，并生成一个新对照页。页面引用两条原视频，移动时要保留相对目录结构。已有同名页面时请换文件名。

```powershell
& $Py inspect_run.py runs/fullhd runs/fast_hd --viewer runs/compare01.html
```

### 暂停与中断恢复

网页显示采样步骤和当前层数。长任务可点「本步完成后暂停」，等到状态变成「已暂停」再关闭程序。点历史记录中的「继续生成」可恢复这一版。批次中还未开始的版本不会自动补跑。「立即停止」会放弃当前未完成的一步。

程序默认在每次模型计算结束后写入任务目录下的 `.h3-steps/`。恢复时，由原采样器用相同噪声重建历史，逐步核对输入张量和文件摘要。遇到缺失、损坏或不匹配的步骤，会从该步开始重新计算。快速模式同时保存 SOL 的统计量。写入 `latent.pt` 和采样记录后，程序清理本次临时断点。空间不足时会提示并继续生成。可用 `--no-step-cache` 关闭步骤保存和重放，`--no-cache` 仅控制跨任务缓存。

已有 `recovery.json` 的任务可以只提供原目录，无需重新上传图片。若在编码阶段就中断，使用原命令、相同输入和输出目录，并在末尾加 `--resume`。

```powershell
# 示例，完成第 2 步后暂停，退出码为 75
& $Py run.py --comfy $Comfy --models $Models --size 1344x768x39 --out runs/park --pause-after-step 2
& $Py run.py --comfy $Comfy --models $Models --recover-run runs/park
```

### 试另一个种子或采样模式

点击「再生成一版」，可以保持原有的图文输入、画幅和帧数，选择另一种模式或新种子。原任务需要保留 `conditioning.pt` 和 `encode.json`，带图的任务还要保留 `keyframes.pt` 与 `keyframes.json`。不需要再上传原图。只保留 MP4 无法复原这些输入。

```powershell
# 沿用原种子和首尾图，切换为快速模式
& $Py run.py --comfy $Comfy --models $Models --variant-of runs/fullhd --profile fast --out runs/fast_hd
# 保留模式，换一个随机种子
& $Py run.py --comfy $Comfy --models $Models --variant-of runs/fullhd --seed 32 --out runs/try32
```

标准和快速模式的首步都使用完整注意力时，可以共享该步的模型输出。程序会核对模型、运行环境、种子、输入特征、实际噪声和采样时间点，匹配失败时重新计算。首步缓存最多约 256 MiB，`--no-step-cache` 和 `--no-cache` 都能关闭共享。精细与原版采样单独计算。

### 用历史任务重新导出

在历史成片中点「重新导出」，可更换 CRF，或将 1344×768、768×1344 的结果放大到横屏或竖屏 1080p。输出到新目录，原视频保持不变。保留 `job.json`、`sample.json` 和 `latent.pt` 就能在原环境重新导出。原始帧缓存命中时，直接把 VAE 解码后的 RGB 交给 FFmpeg，避免二次压缩已生成的 MP4。清掉原始帧缓存时会重新运行 VAE。更改 CRF 只影响编码压缩，无法补回采样时缺少的细节。

```powershell
& $Py run.py --comfy $Comfy --models $Models --from-run runs/park --upscale --crf 13 --out runs/park_hd
```

本地 MCP 可在 `h3_list_videos` 中查看历史和中断任务。生成工具接受 `recover_run`、`variant_of` 或 `from_run`，三选一，填写历史名称。请只加载可信的本机任务。更换代码或环境后建议新建输出目录。分享前请检查含完整提示词的 `job.json`。

## 常见问题

- **提示 buffer is not writable**　权重使用只读映射，PyTorch 可能显示这条警告。禁止原地修改映射张量。该方式仅在测试过的推理路径中使用，训练、合并权重或第三方补丁可能导致崩溃。
- **WinError 1455 或进程退出**　先关闭占用内存的程序，检查任务管理器中的“已提交”和系统盘余量。不要同时运行其他生成任务。实测机器启用了 Windows 自动管理的页面文件。
- **显存不足**　确认未同时启动 ComfyUI 桌面服务。编码阶段显存不足可加 `--encode-device cpu` 回退到 CPU 编码；采样阶段可先试 512x288x22 或 960x544x124（降低尺寸会改变画面）。
- **找不到节点或 _TYPES**　核对 Python 环境和 ComfyUI 版本。脚本使用了非公开接口。
- **下载中断**　使用相同命令重试。校验失败时先核对文件来源，不要跳过校验。

## 致谢和许可

[MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3) · [ComfyUI](https://github.com/Comfy-Org/ComfyUI) · [Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) · [Magnitude](https://github.com/magnitudedev/magnitude)

Magnitude 的分层加载思路启发了本实验。运行时使用 ComfyUI，未集成 Magnitude 引擎。代码采用 GPL-3.0-only，模型、依赖和示例的相关说明见 [NOTICE](NOTICE)。欢迎提交可复现实测，注明硬件、软件版本、各阶段耗时和是否复用缓存。

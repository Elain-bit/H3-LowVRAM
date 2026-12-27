"""Shared recipe definitions. Importing this module never starts CUDA."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    title: str
    steps: int
    lora: float
    crf: int
    sparse: bool = False


RECIPES = {
    "standard": Recipe("标准", 4, 1.0, 16),
    "fast": Recipe("快速", 4, 1.0, 16, sparse=True),
    "detail": Recipe("精细", 6, 0.8, 13),
    "base": Recipe("原版采样", 20, 0.0, 13),
}

PROMPT = "一片嫩绿的树叶漂浮在清澈的水面上，阳光穿过枝叶，微风让水面泛起细小的涟漪。镜头固定。"
IMAGE_PROMPT = "保持主体和环境一致，动作自然连贯，镜头平稳。"
PAIR_PROMPT = "从首帧的动作自然过渡到尾帧，保持主体外观与环境一致，镜头连贯。"
FULL_HD = ((1920, 1080), (1080, 1920))


def default_prompt(images):
    return (PROMPT, IMAGE_PROMPT, PAIR_PROMPT)[images]


def canvas(size):
    """Model uses a 32-pixel grid, delivery may have a centered 4px crop."""
    w, h, n = size
    return ((w + 31) // 32 * 32, (h + 31) // 32 * 32, n)


def export_size(size, upscale=False):
    width, height, count = size
    if not upscale:
        return tuple(size)
    if (width, height) not in ((1344, 768), (768, 1344)):
        raise ValueError("高清放大仅适用于 1344×768 或 768×1344，请先选择高清横屏或竖屏。")
    w, h = FULL_HD[0 if width > height else 1]
    return w, h, count


def video_filters(size, upscale=False):
    """Center-crop native FHD, or resize 768p proportionally and crop the excess."""
    width, height, _ = export_size(size, upscale)
    if upscale:
        return (f"scale={width}:{height}:force_original_aspect_ratio=increase:"
                f"force_divisible_by=2:flags=lanczos,crop={width}:{height},setsar=1")
    if (width, height) in FULL_HD:
        return f"crop={width}:{height}"
    return ""


def render_flags(options):
    """Validate optional Web UI/MCP controls before scheduling a job."""
    if options.get("recover_run"):
        return [] if options.get("cache_frames", True) else ["--no-frame-cache"]
    profile = options.get("profile", "standard")
    if profile not in RECIPES:
        raise ValueError("不支持的画质模式")
    flags = [] if options.get("from_run") else ["--profile", profile]
    if options.get("upscale", False):
        export_size((int(options.get("width", 1344)), int(options.get("height", 768)), 124), True)
        flags.append("--upscale")
    elif options.get("from_run") or options.get("variant_of"):
        flags.append("--no-upscale")
    if not options.get("cache_frames", True):
        flags.append("--no-frame-cache")
    if options.get("crf") is not None:
        crf = int(options["crf"])
        if not 10 <= crf <= 23:
            raise ValueError("导出 CRF 需要在 10 至 23 之间")
        flags.extend(["--crf", str(crf)])
    return flags

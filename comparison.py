"""Shared offline / local HTTP player. No input prompt or system paths needed."""
import json
from pathlib import Path


TEMPLATE = Path(__file__).with_name("compare.html")


def render_viewer(pairs):
    page = TEMPLATE.read_text(encoding="utf8")
    marker = '<script id="data" type="application/json">'
    start = page.index(marker) + len(marker)
    end = page.index("</script>", start)
    payload = json.dumps(pairs, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return page[:start] + payload + page[end:]


def history_viewer(a, b):
    def clip(item):
        label = "等比放大" if item["upscale"] else "直接生成"
        return {"name": item["recipe"] + " · " + item["name"], "url": item["url"],
                "info": f'{item["mode"]} · {label} · CRF {item["crf"]}'}

    def timing(item):
        sample = item["stages"].get("sample", {})
        if item["export_only"]:
            return "只重新导出"
        if sample.get("cached"):
            return "复用采样"
        if sample.get("seconds") is None:
            return "未记录"
        extra = " · 续跑" if sample.get("steps_reused") else " · 复用首步" if sample.get("shared_first") else ""
        return f'{sample["seconds"]:g} 秒{extra}'

    info = {"A 种子": a["seed_text"] or "未记录", "A 采样阶段": timing(a),
            "B 种子": b["seed_text"] or "未记录", "B 采样阶段": timing(b)}
    return render_viewer([dict(title="历史成片对比", a=clip(a), b=clip(b), facts=info,
                               note="按 24 fps 同步播放。采样阶段只统计当次运行，未包含图文编码、关键帧和视频导出。")])

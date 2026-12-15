"""사진 품질 시나리오: 원본 / 저해상도(축소 + JPEG 재압축) / 업스케일링(저해상도를 원래 크기로 복원)."""
from __future__ import annotations

import io
import math

from PIL import Image

SCENARIOS = ["original", "low_0.5", "low_0.25", "up_0.5_lanczos", "up_0.25_lanczos", "up_0.25_bicubic"]
_INTERP = {"lanczos": Image.LANCZOS, "bicubic": Image.BICUBIC}


def _parse(scenario: str):
    if scenario == "original":
        return "original", None, None
    parts = scenario.split("_")
    try:
        if parts[0] == "low" and len(parts) == 2:
            return "low", float(parts[1]), None
        if parts[0] == "up" and len(parts) == 3 and parts[2] in _INTERP:
            return "up", float(parts[1]), parts[2]
    except ValueError:
        pass
    raise ValueError(f"unknown scenario: {scenario}")


def _low(img: Image.Image, f: float, quality: int) -> Image.Image:
    w, h = max(int(round(img.width * f)), 1), max(int(round(img.height * f)), 1)
    small = img.resize((w, h), Image.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_scenario(img: Image.Image, scenario: str, jpeg_quality: int = 75) -> Image.Image:
    kind, f, interp = _parse(scenario)
    rgb = img.convert("RGB")
    if kind == "original":
        return rgb.copy()
    low = _low(rgb, f, jpeg_quality)
    if kind == "low":
        return low
    return low.resize(rgb.size, _INTERP[interp])


def scale_box(box, scenario: str, orig_size) -> tuple:
    """시나리오 결과 이미지의 좌표계로 박스를 옮긴다(최소 1px, 이미지 안)."""
    kind, f, _ = _parse(scenario)
    if kind != "low":
        return tuple(int(v) for v in box)
    W, H = orig_size
    w, h = max(int(round(W * f)), 1), max(int(round(H * f)), 1)
    sx, sy = w / W, h / H
    x0, y0 = int(math.floor(box[0] * sx)), int(math.floor(box[1] * sy))
    x1, y1 = int(math.ceil(box[2] * sx)), int(math.ceil(box[3] * sy))
    x0, y0 = min(max(x0, 0), w - 1), min(max(y0, 0), h - 1)
    x1, y1 = min(max(x1, x0 + 1), w), min(max(y1, y0 + 1), h)
    return x0, y0, x1, y1

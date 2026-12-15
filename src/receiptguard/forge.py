"""총액 위조 합성과 대조군(같은 숫자를 같은 방식으로 다시 그린 정상본)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

KINDS = ("digit_swap", "digit_insert", "digit_delete", "inflate")
REALISMS = ("naive", "blended")
_NUM = re.compile(r"\d[\d.,]*")


@dataclass
class ForgeResult:
    image: Image.Image
    box: tuple
    old_text: str
    new_text: str
    kind: str
    realism: str


def _split_number(num: str):
    """숫자 문자열의 서식을 (소수 자리수, 소수점 문자, 천 단위 문자)로 분해한다."""
    dots, commas = num.count("."), num.count(",")
    frac_len, dec, grp = 0, None, None
    if dots and commas:
        i = max(num.rfind("."), num.rfind(","))
        dec, grp = num[i], ("," if num[i] == "." else ".")
        frac_len = len(num) - i - 1
    elif dots or commas:
        sep = "." if dots else ","
        n = dots or commas
        frac = num.rsplit(sep, 1)[1]
        if n > 1 or len(frac) == 3:
            grp = sep
        else:
            dec, frac_len = sep, len(frac)
    return frac_len, dec, grp


def _format(ds: str, frac_len: int, dec, grp) -> str:
    ds = ds.rjust(frac_len + 1, "0")
    ip, fp = ds[: len(ds) - frac_len], ds[len(ds) - frac_len:]
    if grp:
        parts = []
        while len(ip) > 3:
            parts.insert(0, ip[-3:])
            ip = ip[:-3]
        parts.insert(0, ip)
        ip = grp.join(parts)
    return ip + (dec + fp if frac_len else "")


def mutate_amount(text: str, kind: str, rng: np.random.Generator) -> str:
    """금액 문자열의 숫자만 바꾼다. 접두어, 구분 기호 서식은 유지하고 값은 반드시 달라진다."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind: {kind}")
    m = _NUM.search(text)
    if not m:
        raise ValueError(f"no number in {text!r}")
    num = m.group(0).rstrip(".,")
    pre, post = text[: m.start()], text[m.start() + len(num):]
    frac_len, dec, grp = _split_number(num)
    ds = re.sub(r"\D", "", num)
    if kind == "digit_swap":
        i = int(rng.integers(len(ds)))
        choices = [c for c in "0123456789" if c != ds[i] and not (i == 0 and c == "0" and len(ds) > 1)]
        ds = ds[:i] + str(rng.choice(choices)) + ds[i + 1:]
    elif kind == "digit_insert":
        d = str(int(rng.integers(1, 10)))
        if rng.random() < 0.5:
            ds = d + ds
        else:
            at = len(ds) - frac_len
            ds = ds[:at] + d + ds[at:]
    elif kind == "digit_delete":
        i = int(rng.integers(len(ds)))
        ds = (ds[:i] + ds[i + 1:]) or "0"
    else:  # inflate
        v = int(ds)
        v = v * int(rng.integers(2, 10)) if v else int(rng.integers(1, 10)) * 10 ** frac_len
        ds = str(v)
    new = _format(ds, frac_len, dec, grp)
    if _val(new) == _val(num):  # 방어: 값이 같아지면 첫 자리에 1을 붙인다
        new = _format("1" + ds, frac_len, dec, grp)
    return pre + new + post


def _val(s: str) -> int:
    return int(re.sub(r"\D", "", s) or 0)


@lru_cache(maxsize=None)
def _font(px: int):
    try:
        import matplotlib

        path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
        return ImageFont.truetype(path, max(px, 6))
    except Exception:
        return ImageFont.load_default()


def _clip_box(box, size):
    W, H = size
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, x1 = sorted((min(max(x0, 0), W - 1), min(max(x1, 0), W)))
    y0, y1 = sorted((min(max(y0, 0), H - 1), min(max(y1, 0), H)))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def _estimate_colors(region: np.ndarray):
    lum = region.mean(axis=2)
    flat = region.reshape(-1, 3)
    order = np.argsort(lum.reshape(-1))
    n = max(len(order), 1)
    bg = np.median(flat[order[n // 2:]], axis=0)
    ink = flat[order[: max(n // 10, 1)]].mean(axis=0)
    if bg.mean() - ink.mean() < 30:  # 빈 영역이거나 대비가 약하면 어두운 회색을 쓴다
        ink = np.array([35.0, 35.0, 35.0])
    noise = float(flat[order[n // 2:]].std(axis=0).mean())
    return bg, ink, min(noise, 12.0)


def _render(img: Image.Image, box, text: str, realism: str, rng, fit_text: str | None = None) -> tuple[Image.Image, tuple]:
    """text를 box 안에 그린다. 글자 크기는 fit_text(없으면 text)의 폭에 맞춘다."""
    rgb = img.convert("RGB")
    x0, y0, x1, y1 = _clip_box(box, rgb.size)
    w, h = x1 - x0, y1 - y0
    region = np.asarray(rgb.crop((x0, y0, x1, y1)), dtype=np.float32)
    bg, ink, noise = _estimate_colors(region)
    scale = 2 if realism == "blended" else 1
    W, H = w * scale, h * scale
    px = max(int(H * 0.85), 6)
    font = _font(px)
    while px > 6 and font.getlength(fit_text or text) > W - 2 * scale:
        px -= 1
        font = _font(px)
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    tw = font.getlength(text)
    bb = d.textbbox((0, 0), text, font=font)
    ty = (H - (bb[3] - bb[1])) / 2 - bb[1]
    d.text((max(W - tw - scale, 0), ty), text, fill=255, font=font)  # 금액은 오른쪽 정렬
    if realism == "blended":
        mask = mask.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.6))
    m = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
    base = np.tile(bg, (h, w, 1)).astype(np.float32)
    text_color = ink
    if realism == "blended":
        base = base + rng.normal(0, noise, base.shape).astype(np.float32)
        text_color = np.clip(ink + rng.normal(0, 6, 3), 0, 255)
    out = base * (1 - m) + text_color[None, None, :] * m
    out = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    res = rgb.copy()
    res.paste(out, (x0, y0))
    return res, (x0, y0, x1, y1)


def forge_total(img, box, text: str, kind: str, realism: str, rng) -> ForgeResult:
    if realism not in REALISMS:
        raise ValueError(f"unknown realism: {realism}")
    new_text = mutate_amount(text, kind, rng)
    out, b = _render(img, box, new_text, realism, rng)
    return ForgeResult(out, b, text, new_text, kind, realism)


def rerender_total(img, box, text: str, realism: str, rng) -> ForgeResult:
    """대조군: 같은 숫자를 위조와 똑같은 렌더링 경로로 다시 그린다.

    위조본은 문자열 길이가 바뀌면 글자가 박스에 맞춰 작아지므로, 대조군도 (임의로 바뀐 길이의) 가상
    문자열로 글자 크기를 맞춰 '글자가 박스보다 작다'는 단서가 위조본에만 생기지 않게 한다."""
    if realism not in REALISMS:
        raise ValueError(f"unknown realism: {realism}")
    fit = mutate_amount(text, str(rng.choice(KINDS)), rng)
    out, b = _render(img, box, text, realism, rng, fit_text=fit)
    return ForgeResult(out, b, text, text, "rerender", realism)

"""편집 흔적 신호: 총액 숫자 부분이 같은 영수증의 다른 숫자들과 화질 특성이 다른지 본다.

판정(자동 통과/확인 요청)을 대신하지 않는 참고 신호이다. 합성 위조와 직접 찍은 영수증으로만 시험했다."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def _feat(img: Image.Image, box, H: int = 48):
    x0, y0, x1, y1 = [int(v) for v in box]
    g = img.convert("L").crop((max(x0, 0), max(y0, 0), min(x1, img.width), min(y1, img.height)))
    if g.width < 6 or g.height < 6:
        return None
    w = max(int(round(g.width * H / g.height)), 6)
    g = g.resize((w, H), Image.BICUBIC)
    a = np.asarray(g, dtype=float)
    med = np.asarray(g.filter(ImageFilter.MedianFilter(3)), dtype=float)
    thr = np.percentile(a, 50)
    bg = a >= thr
    ink = ~bg
    if bg.sum() < 20 or ink.sum() < 20:
        return None
    lap = a[1:-1, 1:-1] * -4 + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    return np.array([
        np.log(lap.var() + 1e-6),                 # 선명도
        np.log((a - med)[bg].std() + 1e-3),       # 바탕 잡음
        a[bg].mean(),                             # 바탕 밝기
        a[bg].mean() - a[ink].mean(),             # 글자 대비
    ])


NAMES = ["선명도", "바탕 잡음", "바탕 밝기", "글자 대비"]


def reference_boxes(boxes, tbox, min_ref: int = 2):
    """총액 상자와 같은 열(오른쪽 끝이 비슷)에 있고 높이가 비슷한 다른 글자 상자들."""
    x0, y0, x1, y1 = tbox
    h = max(y1 - y0, 1)
    out = []
    for b in boxes:
        bh = b[3] - b[1]
        if not (0.6 * h <= bh <= 1.8 * h):
            continue
        if abs(b[2] - x1) > 3.0 * h:
            continue
        if not (b[3] < y0 - 0.3 * h or b[1] > y1 + 0.3 * h):
            continue
        out.append(b)
    return out if len(out) >= min_ref else []


def edit_signal(img: Image.Image, tbox, boxes):
    """(신호 크기, 가장 크게 다른 특성 이름, 비교한 글자 상자 수). 비교할 숫자가 모자라면 (None, None, n)."""
    refs = reference_boxes(boxes, tbox)
    ft = _feat(img, tbox)
    fr = [f for f in (_feat(img, b) for b in refs) if f is not None]
    if ft is None or len(fr) < 2:
        return None, None, len(fr)
    fr = np.array(fr)
    med = np.median(fr, axis=0)
    mad = np.median(np.abs(fr - med), axis=0) * 1.4826
    floor = np.array([0.15, 0.10, 3.0, 4.0])  # 특성별 최소 흩어짐: 비교 대상이 너무 비슷할 때 과민 반응을 막는다
    z = np.abs(ft - med) / np.maximum(mad, floor)
    i = int(np.argmax(z))
    return float(z[i]), NAMES[i], len(fr)

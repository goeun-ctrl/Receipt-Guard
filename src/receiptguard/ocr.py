"""총액 읽기(OCR)와 OCR 결과에서 총액 위치 찾기."""
from __future__ import annotations

import os
import re

import numpy as np
from PIL import Image

from .data import parse_amount

_GOOD = re.compile(r"TOTAL|AMOUNT|AMT|DUE|PAYABLE|ROUND|NETT|GRAND", re.I)
_BAD = re.compile(r"SUB|CASH|CHANGE|TENDER|PAID|PAYMENT|VISA|MASTER|CARD|DEBIT|CREDIT|BALANCE|GST|TAX|DISC|QTY",
                  re.I)
_AMOUNT = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?!\d)|\d+[.,]\d{1,2}(?!\d)")
_READERS: dict = {}


def _amount_value(text: str):
    """소수점이나 천 단위 구분이 있는 '금액 모양' 토큰의 값. 전화번호·문서번호 같은 정수는 None."""
    m = _AMOUNT.search(text or "")
    return parse_amount(m.group(0)) if m else None


def _rect(box):
    arr = np.asarray(box, dtype=float)
    if arr.ndim == 2:  # 다각형 [[x,y],...]
        return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())
    return tuple(float(v) for v in arr)


def _int_rect(r):
    return tuple(int(round(v)) for v in r)


def locate_total_from_ocr(results):
    """OCR 결과 [(box, text, conf), ...]에서 (총액 박스, 값)을 고른다. 못 찾으면 None.

    TOTAL 계열 줄(SUB/CASH 등 제외) 중 가장 아래 줄의 가장 오른쪽 숫자. 그런 줄이 없으면
    영수증 아래쪽 60%에서 가장 큰 금액."""
    toks = []
    for box, text, _ in results:
        r = _rect(box)
        v = parse_amount(text) if re.search(r"\d", text or "") else None
        toks.append((r, text or "", v))
    if not any(v is not None for _, _, v in toks):
        return None
    strict = {id(t): _amount_value(t[1]) for t in toks}
    rows: list[list] = []
    for t in sorted(toks, key=lambda t: (t[0][1] + t[0][3]) / 2):
        cy = (t[0][1] + t[0][3]) / 2
        for row in rows:
            r0 = row[0][0]
            if r0[1] <= cy <= r0[3]:
                row.append(t)
                break
        else:
            rows.append([t])
    cands = []
    for row in rows:
        text = " ".join(t[1] for t in row)
        nums = [t for t in row if t[2] is not None]
        if nums and _GOOD.search(text) and not _BAD.search(text):
            cands.append(max(nums, key=lambda t: t[0][2]))  # 가장 오른쪽 숫자
    if cands:
        r, _, v = cands[-1]
        return _int_rect(r), float(v)
    ymax = max(t[0][3] for t in toks)
    low = [t for t in toks if strict[id(t)] is not None and (t[0][1] + t[0][3]) / 2 >= 0.4 * ymax]
    if not low:
        return None
    t = max(low, key=lambda t: strict[id(t)])
    return _int_rect(t[0]), float(strict[id(t)])


def _allowlist() -> str:
    """OCR이 낼 수 있는 글자. 기본은 숫자와 구분 기호. RECEIPTGUARD_ALLOW로 바꿀 수 있다(예: 접두어 Rp 포함)."""
    return os.environ.get("RECEIPTGUARD_ALLOW", "0123456789.,")


def _use_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _reader(engine: str):
    if engine in _READERS:
        return _READERS[engine]
    if engine in ("easyocr", "easyocr_ft"):
        try:
            import easyocr
        except ImportError as e:
            raise RuntimeError("easyocr가 필요합니다: pip install easyocr") from e
        rd = easyocr.Reader(["en"], gpu=_use_gpu(), verbose=False)
        if engine == "easyocr_ft":  # 총액 크롭으로 미세조정한 인식기 가중치
            import torch

            path = os.environ.get("RECEIPTGUARD_READER_WEIGHTS")
            if not path or not os.path.exists(path):
                raise RuntimeError("RECEIPTGUARD_READER_WEIGHTS에 미세조정한 가중치 경로를 지정하세요")
            rd.recognizer.load_state_dict(torch.load(path, map_location="cpu"))
        _READERS[engine] = rd
    elif engine == "tesseract":
        try:
            import pytesseract
        except ImportError as e:
            raise RuntimeError("pytesseract와 Tesseract 설치가 필요합니다") from e
        _READERS[engine] = pytesseract
    else:
        raise ValueError(f"unknown engine: {engine}")
    return _READERS[engine]


def ocr_image(img: Image.Image, engine: str = "easyocr"):
    """이미지 전체 OCR → [(box, text, conf)]"""
    rd = _reader(engine)
    arr = np.asarray(img.convert("RGB"))
    if engine == "easyocr":
        return [(b, t, float(c)) for b, t, c in rd.readtext(arr, canvas_size=1024)]
    d = rd.image_to_data(img.convert("RGB"), output_type=rd.Output.DICT)
    return [([d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i]],
             d["text"][i], float(d["conf"][i])) for i in range(len(d["text"])) if d["text"][i].strip()]


_DIGITS = "0123456789.,"


def _recognize_line(crop: Image.Image, engine: str) -> str:
    """한 줄짜리 금액 크롭을 글자 탐지 없이 인식만 한다(숫자와 구분 기호만 허용)."""
    rd = _reader(engine)
    if engine == "easyocr":
        w, h = crop.size
        res = rd.recognize(np.asarray(crop.convert("RGB")), horizontal_list=[[0, w, 0, h]], free_list=[],
                           allowlist=_DIGITS)
        return "".join(t for _, t, _ in res).strip()
    return rd.image_to_string(crop.convert("RGB"),
                              config=f"--psm 7 -c tessedit_char_whitelist={_DIGITS}").strip()


def read_total(img: Image.Image, box, engine: str = "easyocr"):
    """총액 박스를 약간 넓혀 자른 영역만 OCR해 (값, 원문)을 돌려준다. 못 읽으면 (None, "")."""
    rgb = img.convert("RGB")
    x0, y0, x1, y1 = box
    pad = max(int(0.4 * (y1 - y0)), 4)
    crop = rgb.crop((max(int(x0) - pad, 0), max(int(y0) - pad, 0),
                     min(int(x1) + pad, rgb.width), min(int(y1) + pad, rgb.height)))
    text = _recognize_line(crop, engine)
    value = parse_amount(text)
    return (value, text) if value is not None else (None, text if text else "")


def integer_from_text(text: str):
    """정수 통화(원, 루피아)의 읽은 글자 → 값. 끝의 소수 부분(,00 / .00)은 떼고 구분 기호는 무시한다.
    .000처럼 세 자리는 천 단위 구분이므로 건드리지 않는다. 숫자가 없으면 None."""
    t = re.sub(r"[.,]0{2}$", "", (text or "").strip())
    digits = re.sub(r"\D", "", t)
    return float(int(digits)) if digits else None


def read_total_integer(img: Image.Image, box, engine: str = "easyocr", pad_x_ratio: float = 0.02):
    """정수 통화(원, 루피아)용 총액 읽기. 구분 기호(, .)는 모두 무시하고 숫자만 이어 붙인다.
    가로 여백을 좁혀 이웃 글자(통화 기호 등)가 숫자로 읽히는 것을 줄인다. 세로 여백은 read_total과 같다."""
    rgb = img.convert("RGB")
    x0, y0, x1, y1 = box
    pad_y = max(int(0.4 * (y1 - y0)), 4)
    pad_x = max(int(pad_x_ratio * (x1 - x0)), 2)
    crop = rgb.crop((max(int(x0) - pad_x, 0), max(int(y0) - pad_y, 0),
                     min(int(x1) + pad_x, rgb.width), min(int(y1) + pad_y, rgb.height)))
    text = _recognize_line(crop, engine)
    value = integer_from_text(text)
    return (value, text) if value is not None else (None, text if text else "")


def _recognize_line_conf(crop: Image.Image, engine: str):
    """_recognize_line과 같지만 (글자, 평균 신뢰도)를 돌려준다. 신뢰도를 모르는 엔진은 None."""
    rd = _reader(engine)
    if engine in ("easyocr", "easyocr_ft"):
        w, h = crop.size
        res = rd.recognize(np.asarray(crop.convert("RGB")), horizontal_list=[[0, w, 0, h]], free_list=[],
                           allowlist=_allowlist())
        text = "".join(t for _, t, _ in res).strip()
        conf = float(np.mean([c for _, _, c in res])) if res else 0.0
        return text, conf
    return _recognize_line(crop, engine), None


# (배율, 가로 이동 비율, 세로 여백 비율): 같은 총액을 조금씩 다른 크롭으로 읽는다.
VARIANTS = ((1.0, 0.0, 0.4), (2.0, 0.0, 0.4), (3.0, 0.0, 0.4), (2.0, -0.03, 0.3), (2.0, 0.03, 0.5),
            (1.5, 0.0, 0.5), (2.5, 0.02, 0.3))


# 읽는 횟수를 늘린 변형 15개: 배율 {1.5, 2, 2.5, 3} × 가로 이동 × 세로 여백의 조합에서 고르게 뽑았다.
VARIANTS_15 = ((1.0, 0.0, 0.4), (1.5, 0.0, 0.4), (1.5, 0.0, 0.5), (2.0, 0.0, 0.4), (2.0, -0.03, 0.3),
               (2.0, 0.03, 0.5), (2.0, 0.0, 0.3), (2.0, 0.0, 0.5), (2.5, 0.0, 0.4), (2.5, 0.02, 0.3),
               (2.5, -0.02, 0.5), (3.0, 0.0, 0.4), (3.0, -0.03, 0.4), (3.0, 0.03, 0.4), (1.5, 0.03, 0.3))


def crop_total(img: Image.Image, box, scale: float = 1.0, dx: float = 0.0, py: float = 0.4,
               pad_x_ratio: float = 0.02) -> Image.Image:
    """총액 박스를 (가로 이동 dx, 세로 여백 py, 가로 여백 pad_x_ratio)로 잘라 scale배로 키운다."""
    rgb = img.convert("RGB")
    x0, y0, x1, y1 = box
    h, w = max(y1 - y0, 1), max(x1 - x0, 1)
    pad_y = max(int(py * h), 4)
    pad_x = max(int(pad_x_ratio * w), 2)
    shift = int(dx * w)
    crop = rgb.crop((max(int(x0) - pad_x + shift, 0), max(int(y0) - pad_y, 0),
                     min(int(x1) + pad_x + shift, rgb.width), min(int(y1) + pad_y, rgb.height)))
    if scale != 1.0:
        crop = crop.resize((max(int(crop.width * scale), 1), max(int(crop.height * scale), 1)), Image.LANCZOS)
    return crop


def read_total_multi(img: Image.Image, box, engine: str = "easyocr", variants=VARIANTS, pad_x_ratio: float = 0.02):
    """총액을 여러 번(배율·위치·여백을 달리해) 읽어 [{value, text, conf}]를 돌려준다.
    무작위 오독은 읽을 때마다 달라지고, 위조된 글자는 반복해서 같은 값으로 읽힌다."""
    if engine == "ensemble":  # 서로 다른 읽기 모델의 오독은 달라서, 두 모델이 같은 값으로 읽을 때만 믿는다
        return (read_total_multi(img, box, "easyocr", variants, pad_x_ratio)
                + read_total_multi(img, box, "easyocr_ft", variants, pad_x_ratio))
    out = []
    for scale, dx, py in variants:
        text, conf = _recognize_line_conf(crop_total(img, box, scale, dx, py, pad_x_ratio), engine)
        out.append({"value": integer_from_text(text), "text": text or "", "conf": conf})
    return out


def consensus(reads):
    """(가장 많이 읽힌 값, 그 값의 비율(유효 읽기 중), 유효 읽기 수). 유효한 읽기가 없으면 (None, 0.0, 0)."""
    vals = [r["value"] for r in reads if r.get("value") is not None]
    if not vals:
        return None, 0.0, 0
    top = max(set(vals), key=vals.count)
    return top, vals.count(top) / len(vals), len(vals)


def detect_boxes(img: Image.Image, engine: str = "easyocr"):
    """OCR 글자 검출기로 영수증 전체에서 글자 상자를 찾는다: [(x0, y0, x1, y1)] (가로 상자만)."""
    rd = _reader(engine)
    h_list, _ = rd.detect(np.asarray(img.convert("RGB")))
    return [(int(xmin), int(ymin), int(xmax), int(ymax)) for xmin, xmax, ymin, ymax in h_list[0]]

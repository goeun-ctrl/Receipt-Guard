"""ReceiptGuard 판정 데모: 영수증의 인쇄된 총액이 품목 합계와 맞는지 확인해 '통과 / 확인 요청'을 보여 준다.

사용: python demo/rg_demo.py            (Gradio 화면)
      python demo/rg_demo.py --batch    (샘플 전체를 판정해 요약 표를 출력)

최종 구성(읽기 모델 v2 + 확률 검증 + 선명도 3구간 보정, 오탐 목표 5%)을 그대로 쓴다. 샘플은 CORD 테스트 분할의
영수증이며, 품목 금액은 정답 데이터를 쓴다(결과 보고서의 '상한' 조건). 위조본은 평가와 같은 합성 방식이다.
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("RECEIPTGUARD_READER_WEIGHTS", os.path.join(ROOT, "results_reader2_b", "reader_ft.pt"))
os.environ.setdefault("RECEIPTGUARD_ALLOW", "0123456789.,Rp ")

from forensic import edit_signal, reference_boxes  # noqa: E402
from receiptguard.calibrate import apply_thresholds  # noqa: E402
from receiptguard.data import Receipt  # noqa: E402
from receiptguard.degrade import apply_scenario, scale_box  # noqa: E402
from receiptguard.ocr import VARIANTS, _recognize_line_conf, crop_total, integer_from_text  # noqa: E402
from receiptguard.patches import KIND_ORDER, _variant  # noqa: E402
from receiptguard.rulecheck import _load_verifier  # noqa: E402
from receiptguard.verify import sharpness_normalized, verify_crop_scores  # noqa: E402

KINDS = {"원본 영수증": "genuine", "총액을 위조한 영수증": "forged"}
SCENARIOS = {"원본 화질": "original", "0.5배로 축소": "low_0.5"}
ENGINE = "easyocr_ft"
_STATE: dict = {}


def _calibration() -> dict:
    """보고서 수치 파일에 저장된 최종 구성(오탐 목표 5%)의 해상도 구간 경계와 임계값."""
    with open(os.path.join(ROOT, "docs", "report_numbers.json"), encoding="utf-8") as f:
        d = json.load(f)
    return {"edges": d["final_cal5_edges"], "thetas": d["final_cal5_thetas"]}


def samples() -> list:
    with open(os.path.join(HERE, "samples", "samples.json"), encoding="utf-8") as f:
        return json.load(f)


def _install_reader() -> None:
    """서버(GPU)에서 저장한 가중치는 키 앞에 'module.'이 붙어 있다. CPU/맥에서는 떼고 불러온다."""
    import easyocr
    import torch

    from receiptguard import ocr

    gpu = torch.cuda.is_available()  # 서버(GPU)에서는 DataParallel 키('module.')를 그대로 쓴다
    rd = easyocr.Reader(["en"], gpu=gpu, verbose=False)
    sd = torch.load(os.environ["RECEIPTGUARD_READER_WEIGHTS"], map_location="cpu")
    if not gpu:
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
    rd.recognizer.load_state_dict(sd)
    ocr._READERS[ENGINE] = rd


def _verifier():
    if "v" not in _STATE:
        _install_reader()
        _STATE["v"] = _load_verifier(ENGINE)
        _STATE["cal"] = _calibration()
    return _STATE["v"], _STATE["cal"]


def judge(sample: dict, kind: str, scenario: str) -> dict:
    """영수증 한 장(샘플, 종류, 화질)을 판정한다. 점수는 클수록 '인쇄된 총액이 품목 합계와 다름'."""
    (model, conv, dev), cal = _verifier()
    r = Receipt(id=sample["id"], dataset="cord", image_path=sample.get("image_path") or os.path.join(HERE, "samples", "images", sample["id"] + ".jpg"),
                width=sample["width"], height=sample["height"], total_text=sample["total_text"],
                total_value=float(sample["expected_total"]), box=tuple(sample["box"]))
    img = r.load_image()
    rng = np.random.default_rng([0, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
    src, box, _ = _variant(r, img, kind, rng, "blended")
    deg = apply_scenario(src, scenario)
    sbox = scale_box(box, scenario, img.size)
    if sample.get("strip_won", True) and has_won(deg, sbox):  # 상자 끝의 '원'은 한글 모델로 알아내 제외한다
        sbox = trim_won(deg, sbox)
    exp = float(sample["expected_total"])
    crops = [crop_total(deg, sbox, sc_, dx, py) for sc_, dx, py in VARIANTS]
    s = np.array(verify_crop_scores(model, conv, crops, exp, device=dev))
    score, sharp = float(np.median(s)), float(sharpness_normalized(crops[0]))
    lsharp = float(np.log(sharp + 1e-6))  # 구간 경계는 선명도의 로그 기준(scripts/report_numbers.py와 같음)
    suspect = bool(apply_thresholds([lsharp], [score], cal)[0])
    x0, y0, x1, y1 = sbox  # 읽기: 총액 상자를 가로 2%, 세로 40% 넓혀 자른 한 줄을 인식한다
    py, px = max(int(0.4 * (y1 - y0)), 4), max(int(0.02 * (x1 - x0)), 2)
    line = deg.convert("RGB").crop((max(int(x0) - px, 0), max(int(y0) - py, 0), min(int(x1) + px, deg.width), min(int(y1) + py, deg.height)))
    read = integer_from_text(_recognize_line_conf(line, ENGINE)[0])
    shown = deg.convert("RGB")
    ImageDraw.Draw(shown).rectangle(sbox, outline=(214, 40, 40), width=max(2, shown.width // 150))
    theta = float(np.asarray(cal["thetas"])[int(np.digitize([lsharp], cal["edges"])[0])])
    from receiptguard.ocr import detect_boxes

    fz = edit_signal(deg, sbox, detect_boxes(deg, "easyocr"))
    return {"image": shown, "read": read, "expected": exp, "score": score, "theta": theta, "suspect": suspect, "kind": kind, "forensic": fz}


_KO = {}


def has_won(img: Image.Image, box) -> bool:
    """한글 읽기 모델로 총액 상자를 읽어 끝에 '원'이 있는지 본다(숫자 판독은 우리 모델이 맡는다)."""
    import easyocr

    if "r" not in _KO:
        _KO["r"] = easyocr.Reader(["ko", "en"], gpu=__import__("torch").cuda.is_available(), verbose=False)
    x0, y0, x1, y1 = [int(v) for v in box]
    c = img.convert("RGB").crop((max(x0 - 4, 0), max(y0 - 4, 0), min(x1 + 4, img.width), min(y1 + 4, img.height)))
    c = c.resize((c.width * 3, c.height * 3))
    txt = "".join(_KO["r"].recognize(np.asarray(c), detail=0)).strip()
    return txt.rstrip(" _|.").endswith("원")


def trim_won(img: Image.Image, box):
    """상자 오른쪽 끝의 '원' 글자(마지막 글자 덩어리)를 잘라낸 상자를 돌려준다."""
    from skimage.filters import threshold_otsu

    x0, y0, x1, y1 = [int(v) for v in box]
    g = np.asarray(img.convert("L").crop((x0, y0, x1, y1)), dtype=float)
    ink = (g < threshold_otsu(g)).sum(0) > 0
    segs, st = [], None
    for i, v in enumerate(list(ink) + [False]):
        if v and st is None:
            st = i
        if not v and st is not None:
            segs.append((st, i))
            st = None
    if len(segs) < 3:
        return (x0, y0, x1, y1)
    return (x0, y0, x0 + segs[-2][1] + 2, y1)


def judge_image(img: Image.Image, box, expected: float, strip_won=None, boxes=None, items=None) -> dict:
    """업로드한 영수증 사진(변형 없음)과 총액 상자, 기대 총액(품목 합계)으로 판정한다."""
    (model, conv, dev), cal = _verifier()
    if strip_won is None:  # 자동: 한글 모델이 '원'을 읽었을 때만 잘라낸다
        strip_won = has_won(img, box)
    if strip_won:
        box = trim_won(img, box)
    x0, y0, x1, y1 = [int(v) for v in box]
    crops = [crop_total(img, (x0, y0, x1, y1), sc_, dx, py) for sc_, dx, py in VARIANTS]
    s = np.array(verify_crop_scores(model, conv, crops, float(expected), device=dev))
    score, sharp = float(np.median(s)), float(sharpness_normalized(crops[0]))
    lsharp = float(np.log(sharp + 1e-6))
    suspect = bool(apply_thresholds([lsharp], [score], cal)[0])
    py_, px_ = max(int(0.4 * (y1 - y0)), 4), max(int(0.02 * (x1 - x0)), 2)
    line = img.convert("RGB").crop((max(x0 - px_, 0), max(y0 - py_, 0), min(x1 + px_, img.width), min(y1 + py_, img.height)))
    read = integer_from_text(_recognize_line_conf(line, ENGINE)[0])
    shown = img.convert("RGB")
    ImageDraw.Draw(shown).rectangle((x0, y0, x1, y1), outline=(214, 40, 40), width=max(2, shown.width // 150))
    theta = float(np.asarray(cal["thetas"])[int(np.digitize([lsharp], cal["edges"])[0])])
    out = {"image": shown, "read": read, "expected": float(expected), "score": score, "theta": theta, "suspect": suspect,
           "forensic": edit_signal(img, (x0, y0, x1, y1), boxes) if boxes else (None, None, 0)}
    if boxes and items:
        out["item_check"] = match_items(img, boxes, (x0, y0, x1, y1), items)
    return out


NO_MATCH_SCORE = 60.0  # 읽은 금액들로 만든 합계 중 읽은 총액과 가까운 것이 없을 때의 점수(위조 의심 쪽)


def _read_box(img: Image.Image, b):
    """상자 한 줄을 크기를 달리해 3번 읽고 가장 많이 나온 값을 돌려준다: (값, 신뢰도). 끝의 '원'은 한글 모델로 알아내 제외한다."""
    from collections import Counter

    if has_won(img, b):
        b = trim_won(img, b)
    reads = []
    for sc_, dx, py in VARIANTS[:3]:
        text, conf = _recognize_line_conf(crop_total(img, tuple(int(v) for v in b), sc_, dx, py), ENGINE)
        v = integer_from_text(text)
        if v is not None:
            reads.append((v, conf))
    if not reads:
        return None, None
    top, agree = Counter(v for v, _ in reads).most_common(1)[0]
    conf = float(np.mean([c for v, c in reads if v == top and c is not None] or [0.0]))
    return top, conf * agree / len(VARIANTS[:3])  # 3번 읽은 값이 엇갈릴수록 신뢰도를 깎는다(숫자가 아닌 글자를 억지로 읽은 경우를 거른다)


def _plausible_amount(v: float, b, total) -> bool:
    """금액으로 볼 수 있는가: 총액 이하이고, 글자 수에 맞는 상자 모양(가로/세로)인지."""
    n = len(str(int(v)))
    h = max(b[3] - b[1], 1)
    ar = (b[2] - b[0]) / h
    return v <= 1e8 and (total is None or v <= total) and 0.32 * n <= ar <= 1.6 * n


def auto_amounts(img: Image.Image, boxes, tbox, total=None, min_value: float = 100.0, min_conf: float = 0.3):
    """총액 위쪽의 글자 상자를 읽어 금액처럼 보이는 숫자를 위에서 아래 순서로 돌려준다: [(값, 상자)]."""
    top = tbox[1]
    above = [b for b in boxes if b[3] <= top + 2]
    seen, out = set(), []
    for b in sorted(above, key=lambda q: (q[1] + q[3]) / 2):
        m = tuple(_merge_line(boxes, b))
        if m in seen:
            continue
        seen.add(m)
        v, conf = _read_box(img, m)
        if v is not None and v >= min_value and (conf is None or conf >= min_conf) and _plausible_amount(v, m, total):
            out.append((v, m))
    return out


def sum_candidates(values, max_values: int = 16, max_extras: int = 2) -> dict:
    """읽은 금액들로 만들 수 있는 '기대 총액' 후보 {합: 설명(사용한 금액 번호)}. 보고서의 후보 만들기와 같은 규칙이다
    (연속한 구간의 합 + 그 뒤에 나오는 금액 최대 2개: 세금·봉사료). 총액 바로 위쪽 max_values개만 쓴다."""
    off = max(len(values) - max_values, 0)
    v = [float(x) for x in values[off:]]
    n, out = len(v), {}
    for i in range(n):
        acc = 0.0
        for j in range(i, n):
            acc += v[j]
            base = list(range(i, j + 1))
            out.setdefault(acc, [k + off for k in base])
            rest = list(range(j + 1, n))
            for a, k in enumerate(rest):
                out.setdefault(acc + v[k], base + [k + off])
                for lq in rest[a + 1:]:
                    out.setdefault(acc + v[k] + v[lq], base + [k + off, lq + off])
    return out


def read_box_total(img: Image.Image, b):
    """총액 상자를 읽은 값(끝의 '원'은 제외). 금액 후보를 거르는 데 쓴다."""
    return _read_box(img, b)[0]


def auto_judge(img: Image.Image, box, boxes, strip_won=None, pool=None) -> dict:
    """품목 금액을 사진에서 자동으로 읽어 판정한다. 읽은 총액과 가까운(자릿수 편집 거리 2 이내) 후보 합계 중
    가장 잘 맞는 것을 기대 총액으로 삼고, 가까운 후보가 없으면 확인 요청(NO_MATCH_SCORE)으로 처리한다."""
    from receiptguard.rulecheck import digit_edit_distance

    (model, conv, dev), cal = _verifier()
    if strip_won is None:
        strip_won = has_won(img, box)
    if strip_won:
        box = trim_won(img, box)
    x0, y0, x1, y1 = [int(v) for v in box]
    py_, px_ = max(int(0.4 * (y1 - y0)), 4), max(int(0.02 * (x1 - x0)), 2)
    line = img.convert("RGB").crop((max(x0 - px_, 0), max(y0 - py_, 0), min(x1 + px_, img.width), min(y1 + py_, img.height)))
    read = integer_from_text(_recognize_line_conf(line, ENGINE)[0])
    if pool is None:
        amounts = auto_amounts(img, boxes, (x0, y0, x1, y1), total=read)
    else:
        amounts = [(v, b) for v, b in pool if b[3] <= y0 + 2 and _plausible_amount(v, b, read)]
    vals = [v for v, _ in amounts]
    cands = sum_candidates(vals)
    crops = [crop_total(img, (x0, y0, x1, y1), sc_, dx, py) for sc_, dx, py in VARIANTS]
    sharp = float(sharpness_normalized(crops[0]))
    lsharp = float(np.log(sharp + 1e-6))
    theta = float(np.asarray(cal["thetas"])[int(np.digitize([lsharp], cal["edges"])[0])])
    best, used = None, []
    if read is not None:
        rd = str(int(read))
        near = sorted((c for c in cands if digit_edit_distance(str(int(round(c))), rd) <= 2), key=lambda c: abs(c - read))[:20]
        scores = {c: float(np.median(verify_crop_scores(model, conv, crops, float(c), device=dev))) for c in near}
        if scores:
            best = min(scores, key=scores.get)
            score, used = scores[best], cands[best]
    if best is None:
        score, suspect = NO_MATCH_SCORE, True
    else:
        suspect = bool(apply_thresholds([lsharp], [score], cal)[0])
    shown = img.convert("RGB")
    d = ImageDraw.Draw(shown)
    for k, (_, b) in enumerate(amounts):
        d.rectangle(b, outline=(214, 40, 40) if k in used else (150, 150, 150), width=max(1, shown.width // 300))
    d.rectangle((x0, y0, x1, y1), outline=(214, 40, 40), width=max(2, shown.width // 150))
    return {"image": shown, "read": read, "expected": best, "score": score, "theta": theta, "suspect": suspect,
            "amounts": vals, "boxes_used": [b for _, b in amounts], "used": used, "forensic": edit_signal(img, (x0, y0, x1, y1), boxes) if boxes else (None, None, 0)}


import re as _re

_STRONG_RE = _re.compile(r"[합활틈]\s*[계게]|총\s*[액계합]|결제|승인금액|받을|[Tt][Oo][Tt][Aa]|[Gg][Rr][Aa][Nn][Dd]|[Dd][Uu][Ee]|금\s*액|^\s*액")
_NOT_RE = _re.compile(r"소계|부가|불가|세|과|공급|면세|거스|받은|현금|할인|내역|적립|[Ss][Uu][A-Za-z]{0,2}[Tt]|[Tt][Aa][Xx]|[Cc][Hh][Aa][Nn][Gg][Ee]|[Cc][Aa][Ss][Hh]")
STRONG = ("합계", "합 계", "총액", "총 액", "총계", "총합", "결제금액", "결제 금액", "받을금액", "받을 금액", "청구금액", "TOTAL", "Total", "total", "GRAND", "Grand")
WEAK_NOT = ("소계", "부가세", "공급가", "과세", "면세", "거스름", "받은", "현금", "할인", "SUB", "Sub", "sub", "TAX", "Tax", "tax", "CHANGE", "Change", "change", "CASH", "Cash", "cash")


def read_all_amounts(img: Image.Image, boxes, min_value: float = 100.0, min_conf: float = 0.3):
    """영수증 전체에서 금액처럼 보이는 글자 상자를 읽는다: [(값, 상자)] (위에서 아래 순서)."""
    seen, out = set(), []
    for b in sorted(boxes, key=lambda q: (q[1] + q[3]) / 2):
        m = tuple(_merge_line(boxes, b))
        if m in seen:
            continue
        seen.add(m)
        v, conf = _read_box(img, m)
        if v is not None and v >= min_value and (conf is None or conf >= min_conf) and _plausible_amount(v, m, None):
            out.append((v, m))
    return out


def box_label(img: Image.Image, boxes, b) -> str:
    """금액 상자와 같은 줄의 왼쪽 글자(항목 이름: '합계', 'TOTAL' 등)를 한글·영어 모델로 읽는다."""
    import easyocr

    if "r" not in _KO:
        _KO["r"] = easyocr.Reader(["ko", "en"], gpu=__import__("torch").cuda.is_available(), verbose=False)
    h = max(b[3] - b[1], 1)
    cy = (b[1] + b[3]) / 2
    left = [q for q in boxes if q[2] <= b[0] + 0.3 * h and abs((q[1] + q[3]) / 2 - cy) < 0.7 * h]
    if not left:
        return ""
    x0 = int(min(q[0] for q in left)); y0 = int(min(q[1] for q in left)); y1 = int(max(q[3] for q in left))
    c = img.convert("RGB").crop((max(x0 - 4, 0), max(y0 - 4, 0), int(b[0]), min(y1 + 4, img.height)))
    if c.width < 6 or c.height < 6:
        return ""
    c = c.resize((c.width * 2, c.height * 2))
    return " ".join(_KO["r"].recognize(np.asarray(c), detail=0)).strip()


_SUB_RE = _re.compile(r"[Ss][Uu][Bb]|소\s*계|할인|부가|세\s*액|과세|면세|공급|[Cc]ash|[Cc]hange|거스|현금|받은|잔액|[Pp][Bb]1|[Tt][Aa][Xx]|[Ss][Cc]\(")


def find_total(img: Image.Image, boxes, pool, labels=None):
    """총액 상자를 자동으로 찾는다. 아래쪽 금액 18개를 점수로 비교한다(212장 평가로 정한 단순 가중치):
    같은 줄 항목 이름이 '합계/총액/TOTAL' 계열이면 +3, '소계/할인/현금/거스름돈' 계열이면 -2,
    위쪽 금액들의 합 후보와 같으면 +3(자릿수 1개 차이 +1.5, 2개 차이 +0.7), 위쪽 최대 금액보다 작으면 -2,
    같은 값이 사진에 또 있으면 +1(총액은 결제 금액으로 한 번 더 나온다), 오른쪽 열에 정렬돼 있으면 +0.5, 8자리 이상이면 -2.
    반환: (상자, 값, 항목 이름, 설명, 근거 개수) 또는 None. 근거 개수는 항목 이름·합 일치 중 몇 개가 맞았는지다."""
    import numpy as _np
    from receiptguard.rulecheck import digit_edit_distance

    if not pool:
        return None
    labels = labels or {}
    lab_of = lambda b: labels[b] if b in labels else box_label(img, boxes, b)
    ps = sorted(pool, key=lambda t: t[1][1])
    right = float(_np.median([b[2] for v, b in ps]))
    best = None
    for k, (v, b) in enumerate(ps[-18:]):
        if v < 100:
            continue
        lab = lab_of(b)
        sc, ev = 0.0, 0
        bad = bool(_SUB_RE.search(lab)) or bool(_NOT_RE.search(lab))
        if _STRONG_RE.search(lab) and not bad:
            sc += 3; ev += 1
        if bad:
            sc -= 2
        above = [vv for vv, bb in pool if bb[3] <= b[1] + 2]
        if above:
            e = min(digit_edit_distance(str(int(round(c))), str(int(v))) for c in sum_candidates(above))
            sc += 3 if e == 0 else 1.5 if e == 1 else 0.7 if e == 2 else 0
            ev += e == 0
            if v < max(above) - 0.5:
                sc -= 2
        if sum(1 for vv, bb in pool if abs(vv - v) < 1) >= 2:
            sc += 1
        if abs(b[2] - right) <= 1.4 * (b[3] - b[1]):
            sc += 0.5
        if len(str(int(v))) > 7:
            sc -= 2
        sc += 0.01 * k
        if best is None or sc > best[0]:
            best = (sc, v, b, lab, ev)
    sc, v, b, lab, ev = best
    how = "항목 이름" if (_STRONG_RE.search(lab) and not _SUB_RE.search(lab)) else ("위쪽 금액의 합과 맞는 금액" if ev else "가장 그럴듯한 금액")
    return b, v, lab, how, ev


_CNN: dict = {}
CNN_STRONG = 0.5  # 이 값 이상이면 '조작 의심'(테스트 211장: 정상 2.4%, 위조 88%). 0.35~0.5는 '추가 확인'(정상 3.8%, 위조 94.8%)
CNN_THRESHOLD = 0.35  # 검증 영수증 208장에서 정상 오탐 5%로 맞춘 값(숫자 조각 점수의 사진 전체 최댓값 기준)


def cnn_scores(img: Image.Image, boxes, k: int = 3) -> list[float]:
    """이미지 위조 탐지 CNN(ResNet50)이 금액 상자 주변 224px 조각마다 매긴 위조 확률.
    총액 주변 조각으로 학습했다. 조각 k개(조금씩 어긋나게 자름)의 최댓값을 쓴다."""
    from receiptguard.models import score_receipt
    from receiptguard.train import load_model, make_predict_fn

    if "fn" not in _CNN:
        path = os.environ.get("RECEIPTGUARD_CNN_WEIGHTS", os.path.join(ROOT, "results", "weights", "resnet50.pt"))
        if not os.path.exists(path):
            _CNN["fn"] = None
        else:
            import torch

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            _CNN["fn"] = make_predict_fn(load_model("resnet50", path, dev), dev)
    fn = _CNN["fn"]
    if fn is None:
        return [None] * len(boxes)
    return [score_receipt(fn, img, b, 224, k) for b in boxes]


def analyze(img: Image.Image) -> dict:
    """사진 한 장을 자동 분석한다: 총액 위치 찾기 → 품목 금액 읽기·합계 비교 → 금액 상자별 편집 흔적 검사."""
    from receiptguard.ocr import detect_boxes

    _verifier()
    boxes = detect_boxes(img, "easyocr")
    pool = read_all_amounts(img, boxes)
    ft = find_total(img, boxes, pool)
    if ft is None:
        return {"error": "사진에서 금액을 찾지 못했습니다. 더 선명한 사진을 올려 주세요."}
    tbox, tval, tlab, how, ev = ft
    res = auto_judge(img, tbox, boxes, pool=pool)
    cs = cnn_scores(img, [b for v, b in pool][:24])
    cnn = [{"box": b, "value": v, "p": c, "is_total": b == tuple(tbox)} for (v, b), c in zip(pool[:24], cs) if c is not None]
    traces, zs = [], []
    for v, b in pool:
        z, feat, n = edit_signal(img, b, boxes)
        if z is not None:
            zs.append(z)
        if z is not None and z >= 4.5:
            traces.append({"box": b, "value": v, "z": z, "feat": feat, "n": n, "is_total": b == tuple(tbox)})
    shown = img.convert("RGB")
    d = ImageDraw.Draw(shown)
    lw = max(2, shown.width // 200)
    for k in (res.get("used") or []):
        d.rectangle(res["boxes_used"][k], outline=(31, 95, 168), width=lw)
    for t in traces:
        d.rectangle(t["box"], outline=(240, 140, 0), width=lw + 1)
    d.rectangle(tuple(tbox), outline=(214, 40, 40), width=lw + 1)
    for c in cnn:  # 이미지 모델이 의심한 숫자: 다른 상자와 겹쳐도 보이도록 바깥에 보라색 상자
        if c["p"] >= CNN_THRESHOLD:
            b = c["box"]; g = lw + 4
            d.rectangle((b[0] - g, b[1] - g, b[2] + g, b[3] + g), outline=(142, 36, 170), width=lw + 2)
    res.update({"image": shown, "total_box": tuple(tbox), "total_label": tlab, "found_by": how, "evidence": ev, "cnn": cnn, "cnn_flag": [c for c in cnn if c["p"] >= CNN_THRESHOLD], "all_z": [round(float(z), 2) for z in zs], "traces": traces, "n_boxes": len(boxes), "n_amounts": len(pool)})
    return res


def match_items(img: Image.Image, boxes, tbox, items):
    """입력한 품목 금액이 총액과 같은 열에서 실제로 읽히는지 본다. 반환: [(금액, 찾았는가)]"""
    refs = reference_boxes(boxes, tbox, min_ref=1)
    printed = []
    for b in refs:
        h = b[3] - b[1]
        py, px = max(int(0.4 * h), 4), max(int(0.02 * (b[2] - b[0])), 2)
        line = img.convert("RGB").crop((max(int(b[0]) - px, 0), max(int(b[1]) - py, 0), min(int(b[2]) + px, img.width), min(int(b[3]) + py, img.height)))
        printed.append(integer_from_text(_recognize_line_conf(line, ENGINE)[0]))
    pool = list(printed)
    res = []
    for v in items:
        if float(v) in pool:
            pool.remove(float(v))
            res.append((v, True))
        else:
            res.append((v, False))
    return res


def prepare_upload(img: Image.Image, max_side: int = 1400) -> Image.Image:
    from PIL import ImageOps

    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


def parse_items(text: str):
    """'9,880', '16,400 5,500\n9,400' 같은 입력에서 금액들을 뽑아 합계를 낸다. (합계, 금액 목록)"""
    import re

    vals = [int(m.replace(",", "")) for m in re.findall(r"\d[\d,]*", text or "") if m.replace(",", "")]
    return sum(vals), vals



def _won(v) -> str:
    return "읽지 못함" if v is None else f"{int(round(v)):,}"


def _ga(word: str) -> str:
    c = word[-1]
    return word + ("이" if "가" <= c <= "힣" and (ord(c) - 0xAC00) % 28 else "가")


def edit_alarm(fz, suspect: bool) -> bool:
    """빨간 경고 조건: 흔적 신호가 크거나(4.5 이상), 금액이 안 맞는데(확인 요청) 흔적 신호도 어느 정도(3 이상) 있을 때."""
    z = fz[0] if fz else None
    return z is not None and (z >= 4.5 or (suspect and z >= 3.0))


def _forensic_html(fz, suspect: bool = False) -> str:
    z, feat, n = fz if fz else (None, None, 0)
    if z is None:
        body, cls = "비교할 다른 숫자를 충분히 찾지 못해 이번에는 계산하지 못했습니다.", "na"
    elif edit_alarm(fz, suspect):
        why = "크게 다르고 금액도 맞지 않습니다" if (suspect and z < 4.5) else "크게 다릅니다"
        body, cls = f"<b>편집·합성 흔적이 의심됩니다.</b><br>총액 숫자의 <b>{_ga(feat)}</b> 같은 열의 다른 숫자들과 {why}.<div class='ap-vs'>비교한 숫자 {n}개 · 차이 {z:.1f}</div>", "bad"
    elif z >= 3:
        body, cls = f"총액 숫자의 {_ga(feat)} 다른 숫자들과 조금 다릅니다.<div class='ap-vs'>비교한 숫자 {n}개 · 차이 {z:.1f}</div>", "mid"
    else:
        body, cls = f"총액 숫자의 화질 특성이 같은 열의 다른 숫자들과 비슷합니다.<div class='ap-vs'>비교한 숫자 {n}개 · 차이 {z:.1f}</div>", "ok"
    return (f"<div class='ap-note {cls}'><div class='ap-nt'>편집 흔적 참고 신호</div><div>{body}</div></div>")


def render(sample: dict, res: dict) -> tuple:
    rows = "".join(f"<tr><td>{r['name']}</td><td class='ap-r'>{r['price']}</td></tr>" for r in sample["rows"])
    items = (f"<div class='ap-card'><table class='ap-tbl'>{rows}"
             f"<tr class='ap-sum'><td>품목 합계</td><td class='ap-r'>{_won(res['expected'])}</td></tr>"
             f"<tr class='ap-read'><td>영수증에 인쇄된 총액</td><td class='ap-r'>{_won(res['read'])}</td></tr></table></div>")
    diff = res["read"] - res["expected"] if (res.get("read") is not None and res.get("expected") is not None) else None
    if res["suspect"] and res.get("expected") is None:
        cls, title = "bad", "확인 요청"
        desc = ("사진에서 읽은 금액들로 만든 합계 중 인쇄된 총액과 비슷한 것이 없습니다.<br>"
                "금액을 잘못 읽었거나 총액이 바뀌었을 수 있습니다. 위 금액을 확인해 고쳐 주세요.")
    elif res["suspect"]:
        cls, title = "bad", "확인 요청"
        desc = (f"인쇄된 총액은 {_won(res['read'])}, 품목 합계는 {_won(res['expected'])}입니다.<br>{_won(abs(diff))} 차이가 납니다. 원본을 확인해 주세요."
                if diff else "인쇄된 총액이 품목 합계와 맞지 않습니다.<br>원본을 확인해 주세요.")
    else:
        cls, title, desc = "ok", "자동 통과", "인쇄된 총액이 품목 합계와 일치합니다."
    verdict = (f"<div class='ap-verdict {cls}'><div class='ap-vt'>{title}</div><div class='ap-vd'>{desc}</div>"
               f"<div class='ap-vs'>불일치 점수 {res['score']:.1f} · 기준 {res['theta']:.1f} (화질에 맞춰 자동 조정)</div></div>")
    if not res.get("no_forensic"):
        verdict += _forensic_html(res.get("forensic"), res["suspect"])
    ic = res.get("item_check")
    if ic:
        miss = [v for v, ok in ic if not ok]
        if miss:
            lst = ", ".join(_won(v) for v in miss)
            verdict += (f"<div class='ap-note mid'><div class='ap-nt'>품목 금액 확인</div>입력한 금액 {lst}을(를) 영수증의 같은 열에서 찾지 못했습니다."
                        f"<br>잘못 입력했거나, 인쇄된 숫자가 바뀌었거나, 숫자를 읽지 못했을 수 있습니다.</div>")
        else:
            verdict += "<div class='ap-note ok'><div class='ap-nt'>품목 금액 확인</div>입력한 품목 금액이 모두 영수증의 같은 열에서 읽혔습니다.</div>"
    return items, verdict


def render_analysis(res: dict) -> str:
    """자동 분석 결과 화면: 종합 요약 + 합계 검사 + 편집 흔적(영역별)."""
    if res.get("error"):
        return f"<div class='ap-note mid'><div class='ap-nt'>분석하지 못했습니다</div>{res['error']}</div>"
    used = res.get("used") or []
    rows = [{"name": f"읽은 금액 {k + 1}", "price": f"{res['amounts'][k]:,.0f}"} for k in (used or range(len(res["amounts"])))][:12]
    res = dict(res, no_forensic=True)
    tbl, verdict = render({"rows": rows}, res)
    tr = res["traces"]
    # 1순위 판정은 이미지 모델(CNN)이다: 금액 숫자 조각 중 하나라도 위조 확률이 기준(검증 영수증에서 정상 오탐 5%로 정함)을 넘으면 '조작 의심'.
    # 합계 불일치와 편집 흔적은 이미지 모델이 놓친 것을 보완하는 '추가 확인'이다.
    cf = res.get("cnn_flag") or []
    mis_strong = bool(res["suspect"]) and res.get("evidence", 0) >= 1
    tr_strong = [t for t in tr if t["z"] >= 8]
    extra = (["합계가 맞지 않음"] if mis_strong else []) + ([f"편집 흔적 {len(tr_strong)}곳"] if tr_strong else [])
    pmax = max((c["p"] for c in cf), default=0.0)
    if cf and pmax < CNN_STRONG:
        head = (f"<div class='ap-verdict bad'><div class='ap-vt'>추가 확인이 필요합니다</div>"
                f"<div class='ap-vd'>이미지 위조 탐지 모델이 숫자 {len(cf)}곳을 약하게 의심했습니다(위조 확률 최대 {pmax:.0%}). 보라색 상자가 그 위치입니다."
                + (f"<br>추가 근거: {' · '.join(extra)}." if extra else "") + " 확신하기는 어려워 원본과 비교해 보세요.</div></div>")
    elif cf:
        head = (f"<div class='ap-verdict bad'><div class='ap-vt'>조작이 의심됩니다</div>"
                f"<div class='ap-vd'>이미지 위조 탐지 모델이 숫자 {len(cf)}곳을 의심했습니다(위조 확률 최대 {pmax:.0%}). 사진의 보라색 상자가 그 위치입니다."
                + (f"<br>추가 근거: {' · '.join(extra)}." if extra else "") + " 원본을 확인해 주세요.</div></div>")
    elif extra:
        head = (f"<div class='ap-verdict bad'><div class='ap-vt'>추가 확인이 필요합니다</div>"
                f"<div class='ap-vd'>이미지 위조 탐지 모델은 의심하지 않았지만 {' · '.join(extra)}.<br>빨간 상자는 총액, 주황 상자는 편집 흔적이 의심되는 숫자입니다.</div></div>")
    elif res["suspect"] or tr:
        head = ("<div class='ap-verdict'><div class='ap-vt'>참고할 점이 있습니다</div>"
                "<div class='ap-vd'>이미지 위조 탐지 모델은 의심하지 않았습니다. 약한 신호만 있습니다(총액 위치를 확신하지 못했거나, 편집 신호가 약합니다).</div></div>")
    else:
        head = ("<div class='ap-verdict ok'><div class='ap-vt'>특이사항 없음</div>"
                "<div class='ap-vd'>이미지 위조 탐지 모델이 의심한 숫자가 없고, 합계도 맞고 편집 흔적도 보이지 않습니다. 위조가 없다는 뜻은 아니며, 확인할 영수증을 줄이는 용도입니다.</div></div>")
    how = (f"항목 이름 '{res['total_label'][:12]}'이(가) 있는 줄" if res["found_by"] == "항목 이름" else ("위쪽 금액들의 합과 맞는 금액" if "합과" in res["found_by"] else "가장 그럴듯해 보이는 금액(근거가 약함)"))
    where = (f"<div class='ap-note'><div class='ap-nt'>총액 위치(자동)</div>{how}을 총액으로 판단했습니다. 금액 {res['n_amounts']}개를 읽었습니다."
             "<br>총액이 다르게 잡혔다면 '직접 지정' 탭에서 총액 숫자를 클릭해 고칠 수 있습니다.</div>")
    if tr:
        li = "".join(f"<li>{'총액' if t['is_total'] else '금액'} {t['value']:,.0f}: {_ga(t['feat'])} 같은 열의 다른 숫자들과 크게 다릅니다 (차이 {t['z']:.1f})</li>" for t in tr[:6])
        trace = f"<div class='ap-note bad'><div class='ap-nt'>편집 흔적 참고 신호</div><b>편집·합성 흔적이 의심되는 숫자 {len(tr)}곳</b><ul style='margin:6px 0 0 18px'>{li}</ul></div>"
    else:
        trace = "<div class='ap-note ok'><div class='ap-nt'>편집 흔적 참고 신호</div>읽은 금액들의 화질 특성이 같은 열의 다른 숫자들과 비슷합니다.</div>"
    return head + where + verdict + trace + "<div style='height:10px'></div>" + tbl


def run_batch() -> None:
    import pandas as pd

    out = []
    for s in samples():
        for kn, k in KINDS.items():
            for sn, sc in SCENARIOS.items():
                res = judge(s, k, sc)
                out.append({"id": s["id"], "종류": kn[:6], "화질": sn, "읽은 값": _won(res["read"]), "기대": _won(res["expected"]),
                            "점수": round(res["score"], 1), "기준": round(res["theta"], 1), "확인요청": res["suspect"]})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(HERE, "batch_results.csv"), index=False)
    print(df.groupby(["화질", "종류"])["확인요청"].mean().unstack().round(2))


def _merge_line(boxes, b):
    """고른 상자와 같은 줄에서 바로 이어진 상자들(예: '11' + ',300')을 하나로 합친다."""
    b = list(b)
    pool = [list(q) for q in boxes if list(q) != b]
    grew = True
    while grew:
        grew = False
        h = b[3] - b[1]
        for q in pool[:]:
            hq = q[3] - q[1]
            overlap = min(b[3], q[3]) - max(b[1], q[1])
            gap = max(q[0] - b[2], b[0] - q[2], 0)
            if overlap >= 0.5 * min(h, hq) and gap <= 1.2 * max(h, hq):
                b = [min(b[0], q[0]), min(b[1], q[1]), max(b[2], q[2]), max(b[3], q[3])]
                pool.remove(q)
                grew = True
    return tuple(int(v) for v in b)


def _local_box(img: Image.Image, x: int, y: int, sc: int = 2):
    """클릭 지점 주변을 sc배로 키워 글자 상자를 다시 찾는다. 클릭이 들어 있는 가장 작은 상자 또는 None."""
    from receiptguard.ocr import detect_boxes

    W, H = img.size
    cw, ch = int(W * 0.2), int(H * 0.05)
    x0, y0 = max(x - cw, 0), max(y - ch, 0)
    crop = img.crop((x0, y0, min(x + cw, W), min(y + ch, H)))
    big = crop.resize((crop.width * sc, crop.height * sc), Image.BICUBIC)
    bs = [(a / sc + x0, b / sc + y0, c / sc + x0, d / sc + y0) for a, b, c, d in detect_boxes(big, "easyocr")]
    hit = [q for q in bs if q[0] - 8 <= x <= q[2] + 8 and q[1] - 8 <= y <= q[3] + 8]
    if not hit:
        return None
    q = min(hit, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
    return _merge_line(bs, q)


CSS = """
:root, .gradio-container {
  --body-background-fill: #f5f5f7; --background-fill-primary: #ffffff; --background-fill-secondary: #f5f5f7;
  --block-background-fill: #ffffff; --block-border-color: #e0e0e0; --block-border-width: 1px; --block-shadow: none;
  --block-radius: 18px; --block-label-background-fill: transparent; --block-label-text-color: #7a7a7a;
  --body-text-color: #1d1d1f; --body-text-size: 17px; --input-radius: 11px; --input-shadow: none; --input-border-color: #e0e0e0;
  --button-primary-background-fill: #0066cc; --button-primary-background-fill-hover: #0071e3; --button-primary-text-color: #ffffff;
  --button-primary-border-color: #0066cc; --button-large-radius: 9999px; --button-large-text-weight: 400; --button-shadow: none;
  --slider-color: #0066cc; --checkbox-background-color-selected: #0066cc; --checkbox-border-color-selected: #0066cc;
  --color-accent: #0066cc; --font: 'SF Pro Text','Apple SD Gothic Neo','Pretendard','Malgun Gothic',system-ui,-apple-system,sans-serif;
}
.gradio-container {max-width: 100% !important; padding: 0 !important; font-family: var(--font) !important; letter-spacing: -0.374px;}
.ap-hero {background:#272729; color:#fff; text-align:center; padding:72px 24px 64px;}
.ap-hero h1 {margin:0; font-size:56px; line-height:1.07; font-weight:600; letter-spacing:-0.28px; color:#fff;}
.ap-hero .ap-tag {margin:14px auto 0; max-width:640px; font-size:21px; line-height:1.19; font-weight:600; letter-spacing:0.231px; color:#fff;}
.ap-hero .ap-sub {margin:12px auto 0; max-width:640px; font-size:17px; line-height:1.47; color:#cccccc;}
.ap-hero .ap-pills {margin-top:22px;} .ap-hero .ap-pills span {display:inline-block; margin:0 5px; padding:8px 18px; border-radius:9999px; background:#0066cc; color:#fff; font-size:14px; letter-spacing:-0.224px;}
.ap-wrap {max-width: 1040px; margin: 0 auto; padding: 40px 24px 64px;}
.ap-steps {display:flex; gap:16px; margin:0 0 20px;}
.ap-step {flex:1; background:#fff; border:1px solid #e0e0e0; border-radius:18px; padding:18px 20px; font-size:17px; color:#1d1d1f;}
.ap-step b {display:block; font-size:14px; color:#0066cc; font-weight:600; margin-bottom:4px; letter-spacing:-0.224px;}
.ap-card {background:#fff; border:1px solid #e0e0e0; border-radius:18px; padding:8px 28px 10px; margin-top:14px;}
.ap-tbl {width:100% !important; border-collapse:collapse !important; font-size:17px; border:0 !important; margin:0 !important;}
.ap-tbl td, .ap-tbl tr {border:0 !important; background:transparent !important;}
.ap-tbl td {padding:16px 6px !important; border-bottom:1px solid #f0f0f0 !important; text-align:left; width:62%;}
.ap-tbl td.ap-r {width:38%; text-align:right !important; font-variant-numeric:tabular-nums;}
.ap-sum td {font-weight:600; border-top:1px solid #1d1d1f !important; padding-top:18px !important;}
.ap-read td {font-weight:600; color:#0066cc; border-bottom:0 !important;}
.ap-verdict {border-radius:18px; padding:24px 26px; background:#fff; border:1px solid #e0e0e0;}
.ap-vt {font-size:34px; line-height:1.1; font-weight:600; letter-spacing:-0.374px;} .ap-vd {margin-top:8px; font-size:17px; color:#1d1d1f;}
.ap-vs {margin-top:10px; font-size:14px; color:#7a7a7a; letter-spacing:-0.224px;}
.ap-verdict.ok {border-color:#0066cc;} .ap-verdict.ok .ap-vt {color:#0066cc;}
.ap-note {margin-top:12px; border-radius:18px; padding:16px 22px; background:#fff; border:1px solid #e0e0e0; font-size:15px; line-height:1.47;}
.ap-nt {font-size:14px; font-weight:600; color:#7a7a7a; margin-bottom:4px;}
.ap-note.bad {border:2px solid #c0392b; background:#fdf1ef;} .ap-note.bad .ap-nt {color:#c0392b;} .ap-note.mid {border-color:#d9a400;} .ap-note.ok {border-color:#0066cc;}
.ap-verdict.bad {border-color:#c0392b;} .ap-verdict.bad .ap-vt {color:#c0392b;}
button.primary {border-radius:9999px !important; padding: 11px 22px !important; font-weight:400 !important;}
button:active {transform: scale(0.95);}
.tab-nav button, button[role=tab] {font-size:17px !important;}
footer {display:none !important;}
.ap-verdict, .ap-note, .ap-card, .ap-step, .ap-hero, .ap-tbl td {word-break: keep-all; overflow-wrap: break-word; text-wrap: pretty;}
.ap-vt, .ap-hero h1, .ap-tag {text-wrap: balance;}
@media (max-width: 800px) {.ap-hero h1 {font-size:34px;} .ap-steps {flex-direction:column;}}
"""

HERO = """<div class='ap-hero'><h1>ReceiptGuard</h1>
<div class='ap-tag'>영수증 사진이 조작되었는지 확인합니다.</div>
<div class='ap-sub'>사진만 올리면 이미지 위조 탐지 모델이 조작이 의심되는 숫자를 찾아 표시합니다. 합계 비교와 편집 흔적은 보조 근거입니다. 사진은 이 컴퓨터에서만 처리됩니다.</div>
<div class='ap-pills'><span>특이사항 없음</span><span>조작 의심</span></div></div>"""

STEPS_AUTO = """<div class='ap-steps'><div class='ap-step'><b>1</b>영수증 사진을 올립니다</div>
<div class='ap-step'><b>2</b>이미지 모델이 숫자마다 조작 여부를 판단합니다</div><div class='ap-step'><b>3</b>의심되는 숫자의 위치와 근거를 확인합니다</div></div>"""

STEPS = """<div class='ap-steps'><div class='ap-step'><b>1</b>영수증 사진을 올립니다</div>
<div class='ap-step'><b>2</b>사진에서 총액 숫자를 클릭합니다</div><div class='ap-step'><b>3</b>자동으로 읽은 금액을 확인합니다</div></div>"""


def build_ui():
    import gradio as gr

    sm = {s["id"]: s for s in samples()}

    def go(sid, kind, scen):
        res = judge(sm[sid], KINDS[kind], SCENARIOS[scen])
        items, verdict = render(sm[sid], res)
        return res["image"], items, verdict

    def _detect(img):
        from receiptguard.ocr import detect_boxes

        if "v" not in _STATE:
            _install_reader()
        return detect_boxes(img, "easyocr")

    def on_upload(img):
        if img is None:
            return None, None, None, 0, "사진을 올려 주세요."
        img = prepare_upload(img)
        return img, img, _detect(img), 0, "사진이 기울어 보이면 아래 **기울기 보정**으로 글자를 수평에 맞추세요. 그다음 **총액 숫자**를 클릭하세요."

    def on_rotate(orig, angle):
        if orig is None:
            return None, None, None, "먼저 사진을 올려 주세요."
        img = orig.rotate(angle, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC) if angle else orig
        return img, img, _detect(img), "보정했습니다. 글자가 수평이 되었는지 보고 총액 숫자를 클릭하세요."

    def on_click(img, boxes, evt):
        if img is None or not boxes:
            return None, None, "먼저 사진을 올려 주세요.", "", ""
        x, y = evt.index

        def dist(q):  # 클릭 지점에서 상자까지의 거리
            dx = max(q[0] - x, 0, x - q[2])
            dy = max(q[1] - y, 0, y - q[3])
            return (dx * dx + dy * dy) ** 0.5

        near = [(dist(q), q) for q in boxes if dist(q) <= 1.5 * max(q[3] - q[1], 10)]
        if near:  # 사진이 기울어도 가장 가까운 글자 상자를 고른다
            b = min(near, key=lambda t: (t[0], (t[1][2] - t[1][0]) * (t[1][3] - t[1][1])))[1]
            b = _merge_line(boxes, b)
            note = "상자를 골랐습니다."
        else:  # 못 찾으면 클릭 주변만 2배로 키워 다시 찾는다(기울어진 사진에서 놓친 글자를 잡는다)
            b = _local_box(img, x, y)
            if b:
                note = "클릭 주변을 다시 살펴 상자를 골랐습니다."
            else:
                w, h = max(int(img.width * 0.04), 30), max(int(img.height * 0.012), 12)
                b = (max(x - w, 0), max(y - h, 0), min(x + w, img.width), min(y + h, img.height))
                note = "글자 상자를 찾지 못해 클릭한 자리에 상자를 뒀습니다. 숫자가 상자 안에 들어오는지 확인하세요."
        shown = img.copy()
        ImageDraw.Draw(shown).rectangle(b, outline=(214, 40, 40), width=max(2, shown.width // 150))
        tot = read_box_total(img, b)
        am = auto_amounts(img, boxes, tuple(int(v) for v in b), total=tot)
        auto_text = "\n".join(f"{int(v):,}" for v, _ in am)
        d = ImageDraw.Draw(shown)
        for _, q in am:
            d.rectangle(q, outline=(150, 150, 150), width=max(1, shown.width // 300))
        d.rectangle(b, outline=(214, 40, 40), width=max(2, shown.width // 150))
        msg = (note + (f" 사진에서 금액 {len(am)}개를 읽어 오른쪽에 채웠습니다. 틀린 금액은 고치고 품목이 아닌 숫자는 지우세요. 그대로 두면 앱이 알아서 합계를 찾습니다."
                       if am else " 위쪽에서 금액을 읽지 못했습니다. 오른쪽에 품목 금액을 직접 입력하세요.") + " **확인**을 누르세요. 상자가 어긋나면 숫자 위를 다시 클릭하세요.")
        return shown, b, msg, auto_text, auto_text

    def check(img, box, items_text, strip, boxes, auto_text):
        if img is None or box is None:
            return None, "<div>사진을 올리고 총액 숫자를 클릭하세요.</div>"
        total, vals = parse_items(items_text)
        if not vals:
            return None, "<div>품목 금액을 읽지 못했습니다. 오른쪽에 품목 금액을 입력하세요(예: 16,400 5,500 9,400). 세금이 따로 인쇄돼 있으면 함께 적으세요.</div>"
        if (items_text or "").strip() == (auto_text or "").strip():  # 고치지 않았으면 앱이 합계 조합을 찾는다
            res = auto_judge(img, box, boxes, strip_won=True if strip else None)
            used = res["used"]
            rows = [{"name": f"읽은 금액 {k + 1}", "price": f"{res['amounts'][k]:,.0f}"} for k in (used or range(len(res["amounts"])))]
            tbl, verdict = render({"rows": rows}, res)
            return res["image"], verdict + "<div style='height:10px'></div>" + tbl
        res = judge_image(img, box, total, strip_won=True if strip else None, boxes=boxes, items=vals)
        s_ = {"rows": [{"name": f"품목 {i + 1}", "price": f"{v:,}"} for i, v in enumerate(vals)]}
        tbl, verdict = render(s_, res)
        return res["image"], verdict + "<div style='height:10px'></div>" + tbl

    with gr.Blocks(title="ReceiptGuard 데모", css=CSS, theme=gr.themes.Base()) as ui:
        gr.HTML(HERO)
        wrap = gr.Column(elem_classes="ap-wrap")
        wrap.__enter__()
        with gr.Tab("자동 분석"):
            gr.HTML(STEPS_AUTO)
            a_up = gr.Image(label="영수증 사진 올리기 (올리면 바로 분석합니다)", type="pil", sources=["upload", "clipboard"])
            a_msg = gr.Markdown()
            with gr.Row():
                a_img = gr.Image(label="분석 결과 (빨강: 총액, 파랑: 합계에 쓴 금액, 주황: 편집 흔적 의심)", type="pil", interactive=False)
                a_out = gr.HTML()

            def on_auto(img):
                if img is None:
                    return None, "", "사진을 올려 주세요."
                img = prepare_upload(img)
                res = analyze(img)
                return res.get("image", img), render_analysis(res), "분석했습니다."

            a_up.upload(lambda i: (None, "", "분석 중입니다. 사진 크기에 따라 10~30초 걸립니다."), a_up, [a_img, a_out, a_msg]).then(on_auto, a_up, [a_img, a_out, a_msg])
        with gr.Tab("직접 지정"):
            gr.HTML(STEPS)
            st_orig, st_img, st_boxes, st_box, st_auto = gr.State(), gr.State(), gr.State(), gr.State(), gr.State()
            up = gr.Image(label="영수증 사진 올리기", type="pil", sources=["upload", "clipboard"])
            msg = gr.Markdown()
            angle = gr.Slider(-30, 30, value=0, step=1, label="기울기 보정 (도) — 사진이 기울었을 때 글자가 수평이 되도록 돌립니다")
            with gr.Row():
                pic = gr.Image(label="총액 위치 (총액 숫자를 클릭)", type="pil", interactive=False)
                with gr.Column():
                    items_in = gr.Textbox(label="품목 금액 (사진에서 자동으로 읽어 채웁니다. 고칠 수 있습니다)", lines=4, placeholder="16,400\n5,500\n9,400")
                    strip = gr.Checkbox(value=False, label="'원' 글자를 직접 제외 (보통은 자동으로 제외되므로 체크하지 않아도 됩니다)")
                    run = gr.Button("확인", variant="primary")
                    out = gr.HTML()
            up.upload(on_upload, up, [st_orig, st_img, st_boxes, angle, msg]).then(lambda i: i, st_img, pic)
            angle.release(on_rotate, [st_orig, angle], [st_img, pic, st_boxes, msg])
            on_click.__annotations__["evt"] = gr.SelectData  # __future__ annotations가 문자열로 바꾸는 것을 되돌림
            pic.select(on_click, [st_img, st_boxes], [pic, st_box, msg, items_in, st_auto])
            run.click(check, [st_img, st_box, items_in, strip, st_boxes, st_auto], [pic, out])
        with gr.Tab("샘플로 체험"):
            gr.Markdown("샘플 영수증(CORD 테스트)을 고르고 종류와 화질을 바꿔 보세요. 품목 금액은 정답 데이터를 쓰는 조건입니다.")
            with gr.Row():
                sid = gr.Dropdown(list(sm), value=list(sm)[0], label="샘플 영수증")
                kind = gr.Radio(list(KINDS), value="원본 영수증", label="영수증 종류")
                scen = gr.Radio(list(SCENARIOS), value="원본 화질", label="사진 화질")
            btn = gr.Button("판정", variant="primary")
            with gr.Row():
                img = gr.Image(label="총액 위치(빨간 상자)", type="pil")
                with gr.Column():
                    verdict = gr.HTML()
                    items = gr.HTML()
            for c in (btn.click, sid.change, kind.change, scen.change):
                c(go, [sid, kind, scen], [img, items, verdict])
        wrap.__exit__(None, None, None)
    return ui


if __name__ == "__main__":
    if "--batch" in sys.argv:
        run_batch()
    else:
        build_ui().launch(inbrowser=False)

"""ReceiptGuard 판정 데모: 영수증의 인쇄된 총액이 품목 합계와 맞는지 확인해 '통과 / 확인 요청'을 보여 준다.

사용: python demo/rg_demo.py            (Gradio 화면)
      python demo/rg_demo.py --batch    (샘플 전체를 판정해 요약 표를 출력)

최종 구성(읽기 모델 v2 + 확률 검증 + 선명도 3구간 보정, 오탐 목표 5%)을 그대로 쓴다. 샘플은 CORD 테스트 분할의
영수증이며, 품목 금액은 정답 데이터를 쓴다(결과 보고서의 '상한' 조건). 위조본과 대조군은 평가와 같은 합성 방식이다.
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

KINDS = {"원본 영수증": "genuine", "총액을 위조한 영수증": "forged", "같은 숫자를 다시 그린 영수증(대조군)": "control"}
SCENARIOS = {"원본 화질": "original", "0.5배로 축소": "low_0.5", "0.25배로 축소": "low_0.25"}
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

    rd = easyocr.Reader(["en"], gpu=False, verbose=False)
    sd = torch.load(os.environ["RECEIPTGUARD_READER_WEIGHTS"], map_location="cpu")
    rd.recognizer.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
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
        _KO["r"] = easyocr.Reader(["ko", "en"], gpu=False, verbose=False)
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
    diff = res["read"] - res["expected"] if res.get("read") is not None else None
    if res["suspect"]:
        cls, title = "bad", "확인 요청"
        desc = (f"인쇄된 총액은 {_won(res['read'])}, 품목 합계는 {_won(res['expected'])}입니다.<br>{_won(abs(diff))} 차이가 납니다. 원본을 확인해 주세요."
                if diff else "인쇄된 총액이 품목 합계와 맞지 않습니다.<br>원본을 확인해 주세요.")
    else:
        cls, title, desc = "ok", "자동 통과", "인쇄된 총액이 품목 합계와 일치합니다."
    verdict = (f"<div class='ap-verdict {cls}'><div class='ap-vt'>{title}</div><div class='ap-vd'>{desc}</div>"
               f"<div class='ap-vs'>불일치 점수 {res['score']:.1f} · 기준 {res['theta']:.1f} (화질에 맞춰 자동 조정)</div></div>")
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
<div class='ap-tag'>영수증 총액이 품목 합계와 맞는지 확인합니다.</div>
<div class='ap-sub'>읽기 실수와 숫자 위조를 구분해, 정말 확인이 필요한 영수증만 골라 줍니다. 사진은 이 컴퓨터에서만 처리됩니다.</div>
<div class='ap-pills'><span>자동 통과</span><span>확인 요청</span></div></div>"""

STEPS = """<div class='ap-steps'><div class='ap-step'><b>1</b>영수증 사진을 올립니다</div>
<div class='ap-step'><b>2</b>사진에서 총액 숫자를 클릭합니다</div><div class='ap-step'><b>3</b>품목 금액을 적고 확인합니다</div></div>"""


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
            return None, None, "먼저 사진을 올려 주세요."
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
        return shown, b, note + " 품목 금액을 입력하고 **확인**을 누르세요. 상자가 어긋나면 숫자 위를 다시 클릭하세요."

    def check(img, box, items_text, strip, boxes):
        if img is None or box is None:
            return None, "<div>사진을 올리고 총액 숫자를 클릭하세요.</div>"
        total, vals = parse_items(items_text)
        if not vals:
            return None, "<div>품목 금액을 입력하세요(예: 16,400 5,500 9,400). 세금이 따로 인쇄돼 있으면 함께 적으세요.</div>"
        res = judge_image(img, box, total, strip_won=True if strip else None, boxes=boxes, items=vals)
        s_ = {"rows": [{"name": f"품목 {i + 1}", "price": f"{v:,}"} for i, v in enumerate(vals)]}
        tbl, verdict = render(s_, res)
        return res["image"], verdict + "<div style='height:10px'></div>" + tbl

    with gr.Blocks(title="ReceiptGuard 데모", css=CSS, theme=gr.themes.Base()) as ui:
        gr.HTML(HERO)
        wrap = gr.Column(elem_classes="ap-wrap")
        wrap.__enter__()
        with gr.Tab("내 영수증 확인"):
            gr.HTML(STEPS)
            st_orig, st_img, st_boxes, st_box = gr.State(), gr.State(), gr.State(), gr.State()
            up = gr.Image(label="영수증 사진 올리기", type="pil", sources=["upload", "clipboard"])
            msg = gr.Markdown()
            angle = gr.Slider(-30, 30, value=0, step=1, label="기울기 보정 (도) — 사진이 기울었을 때 글자가 수평이 되도록 돌립니다")
            with gr.Row():
                pic = gr.Image(label="총액 위치 (총액 숫자를 클릭)", type="pil", interactive=False)
                with gr.Column():
                    items_in = gr.Textbox(label="품목 금액 (공백·쉼표·줄바꿈으로 구분)", lines=4, placeholder="16,400\n5,500\n9,400")
                    strip = gr.Checkbox(value=False, label="'원' 글자를 직접 제외 (보통은 자동으로 제외되므로 체크하지 않아도 됩니다)")
                    run = gr.Button("확인", variant="primary")
                    out = gr.HTML()
            up.upload(on_upload, up, [st_orig, st_img, st_boxes, angle, msg]).then(lambda i: i, st_img, pic)
            angle.release(on_rotate, [st_orig, angle], [st_img, pic, st_boxes, msg])
            on_click.__annotations__["evt"] = gr.SelectData  # __future__ annotations가 문자열로 바꾸는 것을 되돌림
            pic.select(on_click, [st_img, st_boxes], [pic, st_box, msg])
            run.click(check, [st_img, st_box, items_in, strip, st_boxes], [pic, out])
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

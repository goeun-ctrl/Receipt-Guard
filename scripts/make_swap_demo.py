"""digit_swap 위조 시연 후보: 원본 통과 / 위조 의심으로 판정되는 CORD·KORIE 영수증을 골라 비교 이미지를 만든다."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from receiptguard.forge import forge_total  # noqa: E402
from receiptguard.ocr import consensus, read_total_multi  # noqa: E402
from receiptguard.rulecheck import decide  # noqa: E402

M = os.path.join(ROOT, "data", "manifest")
OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
os.makedirs(OUT, exist_ok=True)
recs = {}
for l in open(os.path.join(M, "receipts.jsonl"), encoding="utf-8"):
    r = json.loads(l)
    recs[r["id"]] = r
items = [json.loads(l) for l in open(os.path.join(M, "items.jsonl"), encoding="utf-8")]
cands = [i for i in items if i["dataset"] in ("cord", "korie") and i.get("reconciled") and i["expected_total"] >= 1000
         and i["id"] in recs and abs(recs[i["id"]]["total_value"] - i["expected_total"]) < 0.5]
rng0 = np.random.default_rng(3)
rng0.shuffle(cands)


def font(sz):
    for p in [os.path.join(ROOT, "malgun.ttf"), "C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def crop(img, box):
    x0, y0, x1, y1 = box
    W, H = img.size
    return img.crop((max(0, x0 - 140), max(0, y0 - 45), min(W, x1 + 40), min(H, y1 + 45)))


def decide_img(img, box, exp):
    reads = read_total_multi(img, box, "easyocr")
    v, share, n = consensus(reads)
    return v, decide(v, share, n, exp)


def panel(img, box, title, lines, color, w=520):
    c = crop(img.copy(), box)
    s = w / c.width
    c = c.resize((w, int(c.height * s)), Image.LANCZOS)
    cv = Image.new("RGB", (w, c.height + 110), "white")
    d = ImageDraw.Draw(cv)
    d.text((8, 6), title, fill=color, font=font(20))
    cv.paste(c, (0, 36))
    y = c.height + 42
    for t in lines:
        d.text((8, y), t, fill=(40, 40, 40), font=font(17))
        y += 24
    return cv


found = []
for k, it in enumerate(cands):
    if len(found) >= N:
        break
    r = recs[it["id"]]
    img = Image.open(os.path.join(M, r["image_path"])).convert("RGB")
    exp = int(round(it["expected_total"]))
    v0, d0 = decide_img(img, r["box"], exp)
    if d0 != "pass":
        continue
    f = forge_total(img, r["box"], r["total_text"], "digit_swap", "blended", np.random.default_rng(1000 + k))
    v1, d1 = decide_img(f.image, f.box, exp)
    if d1 != "flag":
        continue
    a = panel(img, r["box"], f"{it['id']}  원본", [f"품목 합계 {exp:,}", f"읽은 총액 {int(v0):,}  →  자동 통과"], (31, 157, 85))
    b = panel(f.image, f.box, "총액 한 자리 바꿈", [f"품목 합계 {exp:,}", f"읽은 총액 {int(v1):,}  →  위조 의심"], (214, 54, 47))
    cv = Image.new("RGB", (a.width * 2 + 30, a.height + 20), (244, 245, 247))
    cv.paste(a, (10, 10))
    cv.paste(b, (a.width + 20, 10))
    p = os.path.join(OUT, f"swap_{len(found) + 1}_{it['id']}.png")
    cv.save(p)
    found.append((it["id"], exp, v0, v1, f.old_text, f.new_text))
    print(found[-1], flush=True)
print("done", len(found), "tried", k + 1)

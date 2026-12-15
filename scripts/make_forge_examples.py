"""위조/대조군/화질 저하 예시 이미지를 만든다(시연·노션용)."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from receiptguard.degrade import apply_scenario, scale_box  # noqa: E402
from receiptguard.forge import forge_total, rerender_total  # noqa: E402

M = os.path.join(ROOT, "data", "manifest")
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
recs = [json.loads(l) for l in open(os.path.join(M, "receipts.jsonl"), encoding="utf-8")]
by = {}
for r in recs:
    by.setdefault(r["dataset"], []).append(r)


def font(sz):
    for p in ["C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def crop(img, box, pad=40, wide=120):
    x0, y0, x1, y1 = box
    W, H = img.size
    return img.crop((max(0, x0 - wide), max(0, y0 - pad), min(W, x1 + 30), min(H, y1 + pad)))


def draw_box(img, box):
    d = ImageDraw.Draw(img)
    d.rectangle(box, outline=(214, 54, 47), width=3)
    return img


def tile(img, label, w=460):
    s = w / img.width
    im = img.resize((w, max(1, int(img.height * s))), Image.LANCZOS)
    cv = Image.new("RGB", (w, im.height + 30), "white")
    cv.paste(im, (0, 30))
    ImageDraw.Draw(cv).text((6, 4), label, fill=(30, 30, 30), font=font(18))
    return cv


def grid(tiles, cols, path, gap=14):
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    w = max(sum(t.width for t in r) + gap * (len(r) - 1) for r in rows)
    hs = [max(t.height for t in r) for r in rows]
    cv = Image.new("RGB", (w + 20, sum(hs) + gap * (len(rows) - 1) + 20), (244, 245, 247))
    y = 10
    for r, h in zip(rows, hs):
        x = 10
        for t in r:
            cv.paste(t, (x, y))
            x += t.width + gap
        y += h + gap
    cv.save(path)


def load(r):
    return Image.open(os.path.join(M, r["image_path"])).convert("RGB")


# 1) 원본 / 위조 / 대조군 (영수증 3장)
picks = [by["cord"][3], by["sroie"][5], by["korie"][8]]
for ds, i in (("cord", 3), ("sroie", 5), ("korie", 8)):
    pass
rows = []
for n, r in enumerate(picks):
    img = load(r)
    rng = np.random.default_rng(n + 1)
    f = forge_total(img, r["box"], r["total_text"], "digit_swap" if n != 2 else "inflate", "blended", rng)
    c = rerender_total(img, r["box"], r["total_text"], "blended", np.random.default_rng(n + 11))
    rows += [
        tile(crop(draw_box(img.copy(), r["box"]), r["box"]), f"원본  {r['total_text']}"),
        tile(crop(draw_box(f.image.copy(), f.box), f.box), f"위조  {f.old_text} → {f.new_text}"),
        tile(crop(draw_box(c.image.copy(), c.box), c.box), f"대조군(같은 숫자 다시 그림)  {r['total_text']}"),
    ]
grid(rows, 3, os.path.join(OUT, "1_원본_위조_대조군.png"))

# 2) 위조 종류 4가지
r = by["cord"][10]
img = load(r)
tl = [tile(crop(draw_box(img.copy(), r["box"]), r["box"]), f"원본  {r['total_text']}")]
for k, kind in enumerate(("digit_swap", "digit_insert", "digit_delete", "inflate")):
    f = forge_total(img, r["box"], r["total_text"], kind, "blended", np.random.default_rng(100 + k))
    tl.append(tile(crop(draw_box(f.image.copy(), f.box), f.box), f"{kind}  {f.old_text} → {f.new_text}"))
grid(tl, 3, os.path.join(OUT, "2_위조_종류.png"))

# 3) 화질 저하(원본 / 위조) 시나리오 6개
r = by["sroie"][12]
img = load(r)
f = forge_total(img, r["box"], r["total_text"], "digit_swap", "blended", np.random.default_rng(7))
tl = []
for sc in ("original", "low_0.5", "low_0.25", "up_0.5_lanczos", "up_0.25_lanczos", "up_0.25_bicubic"):
    for tag, im, b in (("genuine", img, r["box"]), ("forged", f.image, f.box)):
        d = apply_scenario(im, sc)
        bb = tuple(int(v) for v in scale_box(b, sc, im.size))
        d = d.resize(im.size, Image.LANCZOS) if d.size != im.size else d
        tl.append(tile(crop(d, b), f"{sc} / {tag}", w=330))
grid(tl, 4, os.path.join(OUT, "3_화질저하.png"))
print("ok", picks[0]["id"], picks[1]["id"], picks[2]["id"], by["cord"][10]["id"], by["sroie"][12]["id"])

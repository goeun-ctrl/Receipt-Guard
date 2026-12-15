"""직접 촬영한 한글 영수증 결과 그림: 개인정보를 피하려고 총액 숫자 부분만 잘라 보여 준다.
python demo/make_real_fig.py  →  docs/demo_fig/real_kr_summary.png  (demo/real_kr/ 가 있어야 한다)"""
import json, os, sys, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import rg_demo as D
from PIL import Image, ImageDraw, ImageFont
from receiptguard.data import Receipt
from receiptguard.patches import KIND_ORDER, _variant

R = os.path.join(D.HERE, "real_kr")
S = json.load(open(os.path.join(R, "samples.json"), encoding="utf-8"))
res = pd.read_csv(os.path.join(R, "results.csv"))
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
F = lambda sz, b=False: ImageFont.truetype(FONT, sz, index=6 if b else 0)
NAVY, GRAY, RED, GREEN = (29, 29, 31), (122, 122, 122), (192, 57, 43), (0, 102, 204)


def crop_total(s, kind):
    r = Receipt(id=s["id"], dataset="cord", image_path=os.path.join(R, "images", s["id"] + ".jpg"), width=s["width"], height=s["height"],
                total_text=s["total_text"], total_value=float(s["expected_total"]), box=tuple(s["box"]))
    img = r.load_image()
    rng = np.random.default_rng([0, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
    src, box, _ = _variant(r, img, kind, rng, "blended")
    x0, y0, x1, y1 = [int(v) for v in box]
    h = y1 - y0
    c = src.convert("RGB").crop((max(x0 - 6, 0), max(y0 - 4, 0), min(x1 + 6, src.width), min(y1 + 4, src.height)))
    sc = 64 / c.height
    return c.resize((max(int(c.width * sc), 10), 64), Image.BICUBIC)


W, rowh, top = 1280, 104, 150
H = top + rowh * len(S) + 70
im = Image.new("RGB", (W, H), (245, 245, 247)); d = ImageDraw.Draw(im)
d.text((40, 30), "직접 찍은 한글 영수증 7장 (원본 화질)", font=F(32, True), fill=NAVY)
d.text((40, 78), "총액 숫자만 잘라 보여 줍니다. 위조는 총액 숫자를 합성으로 바꾼 것입니다.", font=F(19), fill=GRAY)
cols = [40, 120, 520, 940]
for x, t in zip(cols, ["", "정상 영수증", "위조(합성)", "비고"]):
    d.text((x, 118), t, font=F(18, True), fill=GRAY)
notes = {"r5": "구겨진 영수증: 정상인데 확인 요청", "r6": "끝의 '원'은 자동으로 제외", "r4": "품목 금액 없음: 주문합계로 확인"}
for i, s in enumerate(S):
    y = top + i * rowh
    d.rounded_rectangle((30, y, W - 30, y + rowh - 10), 18, fill="white", outline=(224, 224, 224))
    d.text((52, y + 36), s["id"], font=F(22, True), fill=NAVY)
    for kind, x in (("genuine", cols[1]), ("forged", cols[2])):
        c = crop_total(s, kind); c.thumbnail((230, 64)); d_x = x
        im.paste(c, (d_x, y + 10))
        row = res[(res.id == s["id"]) & (res["종류"] == kind) & (res["화질"] == "original")].iloc[0]
        flag = bool(row["확인요청"]); col = RED if flag else GREEN
        d.text((x + 250, y + 14), "확인 요청" if flag else "자동 통과", font=F(22, True), fill=col)
        d.text((x + 250, y + 46), f"읽은 값 {int(row['읽은 값']):,}", font=F(17), fill=GRAY)
    d.text((cols[3], y + 34), notes.get(s["id"], ""), font=F(18), fill=GRAY)
d.text((40, H - 40), "정상 6/7 통과 · 위조 7/7 적발. 사진은 개인정보가 있어 총액 부분만 보여 줍니다.", font=F(18), fill=GRAY)
out = os.path.join(D.ROOT, "docs", "demo_fig", "real_kr_summary.png"); im.save(out); print(out, im.size)

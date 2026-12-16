"""직접 찍은 한글 영수증을 자동 분석에 넣은 결과 카드(노션용). 개인정보가 있어 금액 상자 주변만 선명하게 두고 나머지는 흐리게 한다.
python demo/make_real_cards.py  →  docs/demo_fig/real_auto_*.jpg"""
import os, sys, json, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rg_demo as D
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from receiptguard.data import Receipt
from receiptguard.patches import KIND_ORDER, _variant

OUT = os.path.join(D.ROOT, "docs", "demo_fig")
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
F = lambda sz, b=False: ImageFont.truetype(FONT, sz, index=6 if b else 0)
NAVY, GRAY = (14, 42, 82), (107, 114, 128)


import re
SENS = re.compile(r"\d{2,4}\s*[-)]\s*\d{3,4}\s*[-]\s*\d{4}|0\d{1,2}[-)\s]*\d{3,4}[-\s]*\d{4}|\d{4}[-\s*x]{1,3}[\d*x]{2,4}[-\s*x]{1,3}[\d*x]{2,4}|"
                  r"전화|TEL|Tel|tel|연락|카드|CARD|Card|승인|비밀번호|패스워드|PW|[Pp]ass|[Ww]i-?[Ff]i|와이파이|고객|성명|이름|회원|님|계좌|사업자|대표|주소|서울|경기|시\s*[가-힣]+구")


def sensitive_rects(img):
    """전화번호·카드번호·이름·와이파이 비밀번호 등이 있는 줄을 찾아 가릴 사각형(가로 전체 띠)을 돌려준다."""
    D._verifier()
    import easyocr
    if "r" not in D._KO:
        D._KO["r"] = easyocr.Reader(["ko", "en"], gpu=False, verbose=False)
    rd = D._KO["r"]
    arr = np.asarray(img.convert("RGB"))
    out = []
    for poly, txt, conf in rd.readtext(arr, canvas_size=1280):
        if SENS.search(txt):
            ys = [p[1] for p in poly]
            out.append((0, int(min(ys)) - 4, img.width, int(max(ys)) + 4, txt))
    return out


def masked(res):
    img = res["input"].convert("RGB")
    base = img.copy()
    keep = [res["total_box"]] + [res["boxes_used"][k] for k in (res.get("used") or [])] + [t["box"] for t in res["traces"]] + [c["box"] for c in res.get("cnn_flag", [])]
    for r in sensitive_rects(img):
        band = (r[0], max(0, r[1]), r[2], min(img.height, r[3]))
        base.paste(img.crop(band).filter(ImageFilter.GaussianBlur(max(10, img.width // 60))), band[:2])
    pad = 4
    for b in keep:  # 금액 상자는 선명하게 되돌린다(같은 줄에 있어도 가리지 않는다)
        box = (max(0, b[0] - pad), max(0, b[1] - pad), min(img.width, b[2] + pad), min(img.height, b[3] + pad))
        base.paste(img.crop(box), box[:2])
    d = ImageDraw.Draw(base); lw = max(3, img.width // 200)
    for k in (res.get("used") or []):
        d.rectangle(res["boxes_used"][k], outline=(31, 95, 168), width=lw)
    for t in res["traces"]:
        d.rectangle(t["box"], outline=(240, 140, 0), width=lw + 1)
    d.rectangle(tuple(res["total_box"]), outline=(214, 40, 40), width=lw + 1)
    for c in res.get("cnn_flag", []):
        b = c["box"]; g = lw + 4
        d.rectangle((b[0] - g, b[1] - g, b[2] + g, b[3] + g), outline=(142, 36, 170), width=lw + 2)
    return base


def card(img, title, fname, note):
    res = D.analyze(img); res["input"] = img
    if res.get("error"):
        print(fname, "오류", res["error"]); return res
    W, H = 1280, 780
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    d.text((40, 26), title, font=F(30, True), fill=NAVY)
    m = masked(res); m.thumbnail((480, 650)); im.paste(m, (40, 90))
    cf = res.get("cnn_flag", [])
    mis = bool(res["suspect"]) and res.get("evidence", 0) >= 1
    strong = [t for t in res["traces"] if t["z"] >= 8]
    extra = (["합계가 맞지 않음"] if mis else []) + ([f"편집 흔적 {len(strong)}곳"] if strong else [])
    weak = bool(res["suspect"]) or bool(res["traces"])
    pmax = max([c["p"] for c in res.get("cnn", [])] or [0])
    if cf:
        col, head, sub = (192, 57, 43), "조작이 의심됩니다", f"이미지 모델이 숫자 {len(cf)}곳을 의심 (위조 확률 최대 {pmax:.0%})" + (" · " + " · ".join(extra) if extra else "")
    elif extra:
        col, head, sub = (192, 57, 43), "추가 확인이 필요합니다", "이미지 모델은 의심하지 않았지만 " + " · ".join(extra)
    elif weak:
        col, head, sub = (176, 120, 0), "참고할 점이 있습니다", "이미지 모델은 의심하지 않았고 약한 신호만 있습니다"
    else:
        col, head, sub = (30, 132, 73), "특이사항 없음", "이미지 모델이 의심한 숫자가 없고 합계와 편집 흔적도 문제없습니다"
    x = 570
    d.rounded_rectangle((x, 90, W - 40, 230), 16, fill=tuple(int(c * .1 + 255 * .9) for c in col), outline=col, width=3)
    d.text((x + 28, 104), head, font=F(44, True), fill=col)
    d.text((x + 28, 170), sub, font=F(20), fill=(40, 40, 40))
    y = 260
    how = "항목 이름이 있는 줄" if res["found_by"] == "항목 이름" else ("위쪽 금액의 합과 맞는 금액" if "합과" in res["found_by"] else "근거가 약한 후보")
    rows = [("총액 위치(자동)", how), ("영수증에 인쇄된 총액 (읽은 값)", D._won(res["read"])),
            ("읽은 금액으로 만든 합계", D._won(res["expected"]) if res["expected"] else "비슷한 합계 없음"),
            ("자동으로 읽은 금액 수", f"{res['n_amounts']}개"), ("이미지 모델이 본 최대 위조 확률", f"{pmax:.0%}"), ("편집 흔적 신호 (주황 상자)", f"{len(res['traces'])}곳")]
    for a, b in rows:
        d.text((x, y), a, font=F(22), fill=(30, 30, 30)); d.text((W - 40, y), b, font=F(22, True), fill=NAVY, anchor="ra"); y += 46
    d.line((x, y + 4, W - 40, y + 4), fill=NAVY, width=2)
    d.text((x, y + 20), "보라: 이미지 모델 의심   빨강: 총액   파랑: 합계에 쓴 금액   주황: 편집 흔적", font=F(19), fill=GRAY)
    d.text((40, H - 34), note, font=F(16), fill=GRAY)
    im.convert("RGB").save(os.path.join(OUT, fname), quality=92)
    print(fname, head, D._won(res["read"]), round(pmax, 2))
    return res


def upright(path, size=(1050, 1400)):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return ImageOps.contain(im, size) if im.height >= im.width else ImageOps.contain(im, size[::-1])


if __name__ == "__main__":
    note = "직접 찍은 한글 영수증(전화번호·카드번호 등 민감한 줄만 가렸다). 사용자는 사진만 올렸다."
    for src, f, t in [("~/Desktop/영수증/IMG_2342.HEIC", "real_auto_1.jpg", "① 직접 찍은 영수증 (새로 추가한 사진)"),
                      ("~/Desktop/영수증/IMG_2347.HEIC", "real_auto_2.jpg", "② 직접 찍은 영수증 (새로 추가한 사진)")]:
        p = "/tmp/kr/" + os.path.basename(src).replace(".HEIC", ".jpg")
        card(upright(p), t, f, note)
    # 기존 영수증 한 장: 정상 사진과 총액만 합성으로 바꾼 사진
    rs = {s["id"]: s for s in json.load(open(os.path.join(D.HERE, "real_kr", "samples.json"), encoding="utf-8"))}
    s = rs["r1"]; rc = Receipt(id="r1", dataset="cord", image_path=os.path.join(D.HERE, "real_kr", "images", "r1.jpg"), width=s["width"], height=s["height"], total_text=s["total_text"], total_value=float(s["expected_total"]), box=tuple(s["box"]))
    img = rc.load_image()
    card(img, "③ 직접 찍은 영수증: 원본 사진", "real_auto_3.jpg", note)
    rng = np.random.default_rng([0, 1, zlib.crc32(b"r1"), KIND_ORDER.index("forged")]); src, box, _ = _variant(rc, img, "forged", rng, "blended")
    card(src, "④ 같은 영수증의 총액을 합성으로 바꾼 사진", "real_auto_4.jpg", note)

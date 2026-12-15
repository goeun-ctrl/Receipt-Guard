"""노션용 캡처 이미지 생성: 판정 화면 3장(원본/위조/대조군)과 '영수증 500장' 시나리오 그림.
python demo/make_captures.py  →  docs/demo_fig/*.png"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rg_demo as D
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(D.ROOT, "docs", "demo_fig"); os.makedirs(OUT, exist_ok=True)
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
def F(sz, bold=False): return ImageFont.truetype(FONT, sz, index=6 if bold else 0)
NAVY, GRAY = (14, 42, 82), (107, 114, 128)

def card(sample, kind_key, scen, fname, title):
    res = D.judge(sample, D.KINDS[kind_key], D.SCENARIOS[scen])
    W, H = 1280, 760
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    d.text((40, 28), title, font=F(30, True), fill=NAVY)
    r = res["image"]; r.thumbnail((470, 640)); im.paste(r, (40, 90))
    col = (192, 57, 43) if res["suspect"] else (30, 132, 73)
    x = 560
    d.rounded_rectangle((x, 90, W - 40, 250), 16, fill=tuple(int(c * .1 + 255 * .9) for c in col), outline=col, width=3)
    d.text((x + 28, 106), "확인 요청" if res["suspect"] else "자동 통과", font=F(46, True), fill=col)
    d.text((x + 28, 172), "인쇄된 총액이 품목 합계와 맞지 않습니다." if res["suspect"] else "인쇄된 총액이 품목 합계와 일치합니다.", font=F(22), fill=(40, 40, 40))
    d.text((x + 28, 208), f"불일치 점수 {res['score']:.1f}  /  기준 {res['theta']:.1f}", font=F(18), fill=GRAY)
    y = 290
    for row in sample["rows"]:
        d.text((x, y), row["name"], font=F(22), fill=(30, 30, 30)); d.text((W - 40, y), row["price"], font=F(22), fill=(30, 30, 30), anchor="ra"); y += 40
    d.line((x, y + 6, W - 40, y + 6), fill=NAVY, width=3); y += 20
    d.text((x, y), "품목 합계 (기대 총액)", font=F(24, True), fill=NAVY); d.text((W - 40, y), D._won(res["expected"]), font=F(24, True), fill=NAVY, anchor="ra"); y += 46
    d.text((x, y), "영수증에 인쇄된 총액 (읽은 값)", font=F(24, True), fill=(31, 95, 168)); d.text((W - 40, y), D._won(res["read"]), font=F(24, True), fill=(31, 95, 168), anchor="ra")
    d.text((40, H - 34), "샘플: CORD 테스트 영수증 (CC BY 4.0). 품목 금액은 정답 데이터를 쓴 조건.", font=F(16), fill=GRAY)
    im.save(os.path.join(OUT, fname)); return res

s = {x["id"]: x for x in D.samples()}["cord_train_85"]
for k, f, t in [("원본 영수증", "demo_1_original.png", "① 원본 영수증"), ("총액을 위조한 영수증", "demo_2_forged.png", "② 총액을 위조한 영수증"),
                ("같은 숫자를 다시 그린 영수증(대조군)", "demo_3_control.png", "③ 같은 숫자를 다시 그린 영수증 (대조군)")]:
    r = card(s, k, "원본 화질", f, t); print(f, "확인요청" if r["suspect"] else "통과", D._won(r["read"]), round(r["score"], 1))

# 시나리오: 영수증 N장, 위조 발생률 p
rn = json.load(open(os.path.join(D.ROOT, "docs", "report_numbers.json")))
fc, det = rn["final_cal5"]["original"], rn["detected"]["original"]
N, p = 500, 0.05; nf = round(N * p); ng = N - nf
A = dict(check=ng * fc["genuine"] + nf * fc["forged"], miss=nf * (1 - fc["forged"]), caught=nf * fc["forged"])
B = dict(auto=ng * det["pass_gen"] + nf * det["pass_forged"], leak=nf * det["pass_forged"])
B["check"] = N - B["auto"]
print(json.dumps({"N": N, "forged": nf, "A": A, "B": B}, ensure_ascii=False, indent=1))
json.dump({"N": N, "forged": nf, "A": A, "B": B}, open(os.path.join(OUT, "scenario_numbers.json"), "w"), ensure_ascii=False, indent=1)

im = Image.new("RGB", (1280, 560), "white"); d = ImageDraw.Draw(im)
d.text((40, 26), f"영수증 {N}장을 정산한다면 (위조 5% 가정, 위조 {nf}장)", font=F(30, True), fill=NAVY)
def bar(y, label, sub, parts, note):
    d.text((40, y), label, font=F(24, True), fill=NAVY); d.text((40, y + 34), sub, font=F(17), fill=GRAY)
    x0, w = 40, 1200; x = x0
    for frac, color, txt in parts:
        seg = int(w * frac); d.rectangle((x, y + 70, x + seg, y + 130), fill=color)
        if seg > 90: d.text((x + seg / 2, y + 100), txt, font=F(20, True), fill="white", anchor="mm")
        x += seg
    d.text((40, y + 142), note, font=F(19), fill=(40, 40, 40))
bar(90, "A. 정답 품목·위치를 쓰는 조건 (상한)", "결과 보고서 ⑥단계, 원본 화질, 오탐 목표 5%",
    [(1 - A["check"] / N, (150, 160, 175), f"자동 통과 {N - A['check']:.0f}장"), (A["check"] / N, (31, 95, 168), f"확인 {A['check']:.0f}장")],
    f"확인할 것은 {A['check']:.0f}장({A['check'] / N:.0%})뿐. 위조 {nf}장 중 {A['caught']:.0f}장이 확인 대상에 들고 약 {A['miss']:.0f}장은 놓친다.")
bar(330, "B. 품목을 읽고 위치까지 OCR로 찾는 현실 조건", "'일치하면 자동 통과'만 사용, 원본 화질 (CORD+KORIE 212장 기준)",
    [(B["auto"] / N, (150, 160, 175), f"자동 통과 {B['auto']:.0f}장"), (B["check"] / N, (31, 95, 168), f"확인 {B['check']:.0f}장")],
    f"사람이 볼 영수증이 {B['check'] / N:.0%}로 줄고, 자동 통과에 섞여 새는 위조는 약 {B['leak']:.1f}장(위조의 {det['pass_forged']:.1%}).")
im.save(os.path.join(OUT, "scenario_500.png"))

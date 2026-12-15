"""ReceiptGuard 결과 보고서(PDF) 생성. 모든 수치는 scripts/report_numbers.py가 results*/에서 계산한 값을 쓴다.
사용: python scripts/report_numbers.py && python scripts/make_report.py → docs/ReceiptGuard_결과보고서.pdf
"""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts")]
import report_numbers  # noqa: E402

N = report_numbers.main()
FIG = os.path.join(ROOT, "docs", "report_fig")
os.makedirs(FIG, exist_ok=True)
SC = report_numbers.SC
SCK = {"original": "원본", "low_0.5": "0.5배", "low_0.25": "0.25배", "up_0.5_lanczos": "0.5배→업(L)",
       "up_0.25_lanczos": "0.25배→업(L)", "up_0.25_bicubic": "0.25배→업(B)"}
MK = {"classical": "고전(ELA+SVM)", "mobilenetv3_large_100": "MobileNetV3", "efficientnet_b0": "EfficientNet-B0",
      "resnet50": "ResNet50", "convnext_tiny": "ConvNeXt-tiny", "deit_tiny_patch16_224": "DeiT-tiny"}
pdfmetrics.registerFont(TTFont("K", "C:/Windows/Fonts/malgun.ttf"))
pdfmetrics.registerFont(TTFont("KB", "C:/Windows/Fonts/malgunbd.ttf"))
pdfmetrics.registerFontFamily("K", normal="K", bold="KB", italic="K", boldItalic="KB")
fm.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
pc = lambda v, d=0: f"{v * 100:.{d}f}%"


# ---------------- 그래프 ----------------
def fig_cnn():
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for m, st in (("mobilenetv3_large_100", "-"), ("efficientnet_b0", "-"), ("resnet50", "-"), ("classical", ":"),
                  ("convnext_tiny", ":"), ("deit_tiny_patch16_224", ":")):
        ax.plot(range(6), [N["cnn_auc"][m][s] for s in SC], marker="o", ls=st, label=MK[m], lw=2 if st == "-" else 1)
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xticks(range(6)); ax.set_xticklabels([SCK[s].replace("→", "→\n") for s in SC], fontsize=8)
    ax.set_ylabel("AUC"); ax.set_ylim(0.45, 0.85); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/r_cnn.png", dpi=170); plt.close()


def fig_ladder():
    st = N["stages"]
    rows = [("CNN 탐지기(MobileNetV3)", N["cnn_auc_ctrl_orig"]["mobilenetv3_large_100"], "#999999"),
            ("규칙 검사 ① 한 번 읽기", st["1"]["auc"], "#6baed6"), ("② 여러 번 읽어 합의", st["2"]["auc"], "#6baed6"),
            ("③ 읽기 모델 미세조정", st["3"]["auc"], "#6baed6"), ("④ 소수·Rp 처리, 엄격 대상", st["4"]["auc"], "#6baed6"),
            ("⑤ 확률 기반 검증", st["5"]["auc"], "#2171b5"), ("⑥ 읽기 v2 + 해상도 보정", st["6"]["auc"], "#2171b5"),
            ("현실성: 읽은 품목 (정답 위치, CORD)", N["items_ocr"]["original"]["auc_ocr"], "#fd8d3c"),
            ("현실성: 읽은 품목 + 검출한 위치", N["detected"]["original"]["auc"], "#d94801")]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows])
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.008, yi, f"{r[1]:.2f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.axvline(0.5, color="gray", ls="--", lw=1); ax.set_xlim(0.4, 1.05)
    ax.set_xlabel("위조 vs 대조군 AUC (원본, 테스트)"); ax.grid(alpha=.3, axis="x")
    plt.tight_layout(); plt.savefig(f"{FIG}/r_ladder.png", dpi=170); plt.close()


def fig_final():
    c = N["final_cal5"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(6); w = .27
    ax.bar(x - w, [c[s]["forged"] * 100 for s in SC], w, label="위조 적발", color="#2171b5")
    ax.bar(x, [c[s]["genuine"] * 100 for s in SC], w, label="정상 오탐", color="#fd8d3c")
    ax.bar(x + w, [c[s]["control"] * 100 for s in SC], w, label="대조군 의심", color="#bdbdbd")
    ax.set_xticks(x); ax.set_xticklabels([SCK[s].replace("→", "→\n") for s in SC], fontsize=8)
    ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(f"{FIG}/r_final.png", dpi=170); plt.close()


def fig_ocr():
    fig, ax = plt.subplots(figsize=(8, 3.0))
    cols = {"sroie": "#1f77b4", "cord": "#2ca02c", "korie": "#ff7f0e"}
    labs = {"sroie": "SROIE(RM)", "cord": "CORD(Rp)", "korie": "KORIE(KRW)"}
    for i, ds in enumerate(("sroie", "cord", "korie")):
        ax.bar(np.arange(6) + (i - 1) * .26, [N["ocr_fer_median"][ds][s] for s in SC], .26, label=labs[ds], color=cols[ds])
    ax.set_xticks(range(6)); ax.set_xticklabels([SCK[s].replace("→", "→\n") for s in SC], fontsize=8)
    ax.set_ylabel("총액 오차율 중앙값"); ax.set_ylim(0, 1.1); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(f"{FIG}/r_ocr.png", dpi=170); plt.close()


def fig_real():
    sc3 = ["original", "low_0.5", "low_0.25"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(3); w = .26
    ax.bar(x - w, [N["items_ocr"][s]["auc_gt"] for s in sc3], w, label="정답 품목 + 정답 위치 (상한)", color="#2171b5")
    ax.bar(x, [N["items_ocr"][s]["auc_ocr"] for s in sc3], w, label="읽은 품목 + 정답 위치", color="#fd8d3c")
    ax.bar(x + w, [N["detected"][s]["auc"] for s in sc3], w, label="읽은 품목 + 검출한 위치", color="#d94801")
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([SCK[s] for s in sc3]); ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("위조 vs 대조군 AUC"); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(f"{FIG}/r_real.png", dpi=170); plt.close()


for f in (fig_cnn, fig_ladder, fig_final, fig_ocr, fig_real):
    f()

# ---------------- PDF ----------------
S = lambda n, **k: ParagraphStyle(n, fontName=k.pop("f", "K"), **k)
H0 = S("h0", fontSize=22, leading=28, f="KB", spaceAfter=4)
SUB = S("sub", fontSize=11, leading=16, textColor=colors.HexColor("#555555"))
H1 = S("h1", fontSize=14, leading=20, f="KB", spaceBefore=12, spaceAfter=5, textColor=colors.HexColor("#1a3a6b"), keepWithNext=1)
H2 = S("h2", fontSize=11, leading=16, f="KB", spaceBefore=6, spaceAfter=3, keepWithNext=1)
B = S("b", fontSize=9.5, leading=15, spaceAfter=4)
SM = S("sm", fontSize=8, leading=11, textColor=colors.HexColor("#555555"))
BOX = S("box", fontSize=9.5, leading=15, backColor=colors.HexColor("#eef3fb"), borderPadding=7, spaceBefore=4, spaceAfter=10)
WARN = S("warn", fontSize=9.5, leading=15, backColor=colors.HexColor("#fff4e0"), borderPadding=7, spaceBefore=4, spaceAfter=10)
TH = S("th", fontSize=7.5, leading=10, textColor=colors.white, f="KB", alignment=1)
P = lambda t, s=B: Paragraph(t, s)


def tbl(data, cw, bold_last=False):
    t = Table(data, colWidths=cw, repeatRows=1)
    st = [("FONT", (0, 0), (-1, -1), "K", 8), ("FONT", (0, 0), (-1, 0), "KB", 8),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a6b")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#bbbbbb")), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if bold_last:
        st.append(("FONT", (0, len(data) - 1), (-1, len(data) - 1), "KB", 8))
    t.setStyle(TableStyle(st))
    return t


head = lambda first, cols: [P(first, TH)] + [P(c, TH) for c in cols]
SCH = {k: v.replace("→", "→<br/>") for k, v in SCK.items()}
img = lambda name, h: Image(f"{FIG}/{name}.png", width=165 * mm, height=165 * mm * h)
st = N["stages"]
fin5, fin2 = N["final_cal5"], N["final_cal2"]
io, de = N["items_ocr"], N["detected"]
mb = "mobilenetv3_large_100"

story = []
story += [P("ReceiptGuard 결과 보고서", H0),
          P("영수증 금액 무결성 점검: 사진 품질이 나빠질 때 OCR 오독과 위조 중 무엇이 위험해지는가", SUB), Spacer(1, 6)]

story += [P("1. 한눈에 보기", H1),
          P(f"<b>① CNN 위조 탐지기는 쓸 수 없었다.</b> 원본에서 위조 vs 정상본 AUC는 {N['cnn_auc_gen_orig'][mb]:.2f}로 거의 완벽했지만, "
            f"같은 숫자를 다시 그린 정상본(대조군)과는 {N['cnn_auc_ctrl_orig'][mb]:.2f}(찍기 수준)였다. 모델은 값이 바뀐 것이 아니라 "
            f"<b>글자를 다시 그린 흔적</b>을 보고 있었고, 해상도가 1/4로 떨어지면 그 흔적도 사라져 AUC가 0.5대로 무너졌다.", BOX),
          P(f"<b>② 값의 일관성으로 바꾸니 지름길이 사라졌다.</b> 총액이 품목 합계와 맞는지 확인하는 규칙 검사를 6단계로 개선한 결과 "
            f"대조군 AUC가 {st['1']['auc']:.2f} → {st['6']['auc']:.2f}로 올랐다. 최종 구성은 오탐 {pc(fin5['original']['genuine'], 1)}에서 위조의 "
            f"{pc(fin5['original']['forged'])}를 잡고(원본, 테스트 {N['final_n']}장), 0.25배에서는 {pc(fin5['low_0.25']['forged'])}로 떨어진다."),
          P(f"<b>③ 그러나 이 수치는 상한이다.</b> 품목 금액을 정답 데이터로 쓴 조건이다. 품목을 읽고(AUC {io['original']['auc_ocr']:.2f}) "
            f"금액 위치까지 OCR로 찾으면 AUC {de['original']['auc']:.2f}까지 떨어지고, 위조를 '확정'하는 용도는 불가능해져 "
            f"<b>'일치하면 자동 통과'</b>(정상 {pc(de['original']['pass_gen'])} 통과, 위조 {pc(de['original']['pass_forged'], 1)} 새어 나감)로만 쓸 수 있다."),
          P("<b>핵심 메시지.</b> 사진 품질이 나빠지면 OCR 오독과 위조 탐지가 <b>동시에</b> 무너진다. 위조 탐지는 '흔적'이 아니라 '값의 일관성'을 "
            "봐야 하며, 현실 조건에서 이 검사는 위조 확정 도구가 아니라 사람이 확인할 영수증을 골라 주는 선별 도구다.", WARN)]

story += [P("2. 실험 개요", H1),
          P("영수증 총액이 틀리는 원인은 두 가지다. AI가 잘못 읽는 경우(OCR 오독)와 누군가 총액을 고친 경우(위조). 사진 품질을 일부러 낮춰 "
            "두 위험이 어떻게 변하는지, 위조 탐지가 스마트폰에 올릴 만큼 가벼운지 측정했다."),
          tbl([head("데이터셋", ["영수증", "통화", "비고"]), ["SROIE", "875", "RM", "영어. 품목 정답 없음"],
               ["CORD v2", "972", "Rp", "인도네시아어. 품목·세금 정답 있음"],
               ["KORIE", "644 (774장 중)", "KRW", "한국어. 이미 열화된 촬영본. 라이선스 미표기: 이미지 재배포 안 함"]],
              [32 * mm, 30 * mm, 18 * mm, 92 * mm]),
          Spacer(1, 4),
          P("<b>분할.</b> 원본 영수증 단위로 학습 1,743 / 검증 374 / 테스트 374장(중복·재압축본은 같은 쪽). 같은 영수증에서 나온 정상본, 위조본, 대조군, "
            "열화본은 같은 쪽에 둔다. 통화가 달라 금액은 데이터셋별로만 본다."),
          P("<b>위조(합성).</b> 총액의 한 자리 교체/삭제/추가/부풀리기. 같은 숫자를 다시 그린 정상본이 <b>대조군</b>이다. 위조를 만든 뒤 열화를 적용한다."),
          P("<b>시나리오.</b> 원본 / 저해상도 0.5배·0.25배(JPEG 포함) / 업스케일(0.5배→Lanczos, 0.25배→Lanczos·bicubic)."),
          P("<b>규칙 검사 평가 대상.</b> 품목 합계가 총액과 정확히 같은 CORD·KORIE 영수증만 쓴다(테스트 212장). 1~3원 차이는 반올림인지 위조인지 "
            "구분할 수 없어 제외했다. SROIE는 품목이 없어 해당하지 않는다."),
          P("<b>평가 규칙.</b> 구성과 임계값은 검증 분할로 정하고 테스트 분할에 적용한다. 단, 아래 '10. 한계'에 적었듯 테스트 분할을 여러 구성에 사용한 이력이 있다.", SM)]

story += [P("3. CNN 위조 탐지: 해상도가 떨어지면 무너지고, 지름길을 본다", H1),
          img("r_cnn", 3.5 / 8), P("그림 1. 시나리오별 위조 탐지 AUC(테스트). 0.5는 찍기와 같다. 원본에서만 학습했다.", SM)]
rows = [head("모델", [SCH[s] for s in SC])]
for m in ("classical", "mobilenetv3_large_100", "efficientnet_b0", "resnet50", "convnext_tiny", "deit_tiny_patch16_224"):
    rows.append([MK[m]] + [f"{N['cnn_auc'][m][s]:.3f}" for s in SC])
story += [tbl(rows, [38 * mm] + [22 * mm] * 6), P("표 1. 시나리오별 AUC. ConvNeXt·DeiT는 원본에서도 학습이 거의 되지 않아 '학습 실패'로 분류한다.", SM),
          P(f"<b>지름길 경고.</b> 원본에서 위조 vs 정상본 AUC는 MobileNetV3 {N['cnn_auc_gen_orig'][mb]:.2f}, ResNet50 {N['cnn_auc_gen_orig']['resnet50']:.2f}지만 "
            f"위조 vs 대조군은 {N['cnn_auc_ctrl_orig'][mb]:.2f}, {N['cnn_auc_ctrl_orig']['resnet50']:.2f}이다. 대조군은 위조본과 똑같이 숫자를 다시 그렸지만 값은 같다. "
            f"이 둘을 못 가른다는 것은 모델이 렌더링 흔적을 본다는 뜻이다. 오탐 5%에서의 적발률도 {pc(N['cnn_recall5'][mb])}~{pc(N['cnn_recall5']['resnet50'])}에 그친다. "
            "대조군을 학습에서 뺀 점검 실험도 같은 결과(0.50)였다.", WARN)]

s = N["seeds"]
rows = [head("모델·학습", [SCH[x] for x in ("original", "low_0.5", "low_0.25", "up_0.25_lanczos")])]
idx = {sc: i for i, sc in enumerate(SC)}
for mi, m in enumerate(("mobilenetv3_large_100", "resnet50")):
    mi_ = {"mobilenetv3_large_100": 0, "efficientnet_b0": 1, "resnet50": 2}[m]
    for arm, lab in (("orig", "원본만 학습"), ("aug", "열화 인식 학습")):
        mean, sd = s[f"{arm}_auc"]["mean"], s[f"{arm}_auc"]["std"]
        rows.append([f"{MK[m]} / {lab}"] + [f"{mean[mi_][idx[sc]]:.2f}±{sd[mi_][idx[sc]]:.2f}" for sc in ("original", "low_0.5", "low_0.25", "up_0.25_lanczos")])
story += [P("4. 열화 인식 학습과 시드 반복", H2),
          P("원본에서만 학습하는 대신 6개 시나리오를 영수증마다 하나씩 섞어 학습(정상·대조군·위조는 같은 시나리오)하고, 두 방식을 시드 3개씩 반복했다."),
          tbl(rows, [52 * mm] + [28 * mm] * 4), P("표 2. AUC 평균±표준편차(시드 3개). 테스트 분할은 같다.", SM),
          P("업스케일 구간(0.25배→업스케일)에서만 시드 변동보다 크게 올랐고(예: ResNet50 약 +0.15), 나머지는 오차 범위이며 원본은 0.02~0.03 낮아졌다. "
            "위조 vs 대조군 AUC는 어느 쪽도 0.5대로 지름길은 학습 방식으로 풀리지 않았다.")]

story += [P("5. OCR 오독: 0.25배에서 총액을 못 읽는다", H1), img("r_ocr", 3.0 / 8),
          P("그림 2. 총액 오차율(Financial Error Rate) 중앙값. 총액 박스 주변을 잘라 숫자 읽기만 측정(EasyOCR).", SM)]
rows = [head("데이터셋", [SCH[x] for x in SC])]
for ds, lab in (("sroie", "SROIE"), ("cord", "CORD"), ("korie", "KORIE")):
    rows.append([f"{lab} (n={N['ocr_n'][ds]})"] + [f"{N['ocr_fer_median'][ds][x]:.3f}" for x in SC])
story += [tbl(rows, [34 * mm] + [22.5 * mm] * 6),
          P("표 3. 총액 오차율 중앙값(0이면 정확, 1이면 사실상 틀림). 원본·0.5배에서는 대부분 정확히 읽지만 0.25배에서 SROIE·CORD는 약 0.9~1.0으로 무너지고 "
            "업스케일해도 회복하지 않는다. KORIE는 이미 열화된 데이터라 전 구간에서 작다. 평균 오차율은 극단값 때문에 의미가 없어(SROIE 원본 평균이 1억 단위) 쓰지 않았다.", SM),
          P("<b>두 위험의 비교.</b> 0.25배에서는 OCR이 총액을 못 읽고 위조 탐지도 작동하지 않는다. 즉 'AI가 틀린 금액을 읽고, 걸러 줄 장치도 없는' 상황이 "
            "동시에 일어난다. 0.5배까지는 OCR이 버티지만 CNN 탐지는 이미 크게 떨어진다.")]

story += [PageBreak(), P("6. 규칙 검사: 값의 일관성으로 지름길을 우회한다", H1),
          P("위조는 이미지의 총액만 바꾸므로 품목 금액과 맞지 않는다. 같은 숫자를 다시 그린 대조군은 값이 같아 걸리지 않는다. 그래서 '읽은 총액이 품목 합계"
            "(+세금·봉사료)와 같은가'를 확인한다. 여기서는 품목 금액을 정답 데이터로 쓰고 총액만 OCR로 읽는다(상한 조건, 7장에서 풀어 본다)."),
          img("r_ladder", 3.9 / 8), P("그림 3. 개선 단계별 위조 vs 대조군 AUC(원본, 테스트). 회색은 CNN, 파랑은 규칙 검사, 주황은 현실 조건.", SM)]
lab = {"1": "① 한 번 읽어 비교", "2": "② 7번 읽어 합의(τ=0.8)", "3": "③ 읽기 모델 미세조정",
       "4": "④ 소수 .00·Rp 처리, 엄격 대상", "5": "⑤ 확률 기반 검증", "6": "⑥ 읽기 v2 + 해상도 보정(5%)"}
rows = [head("단계", ["대상(장)", "정상 오탐", "정상 보류", "위조 적발", "AUC(대조군)"])]
for k in "123456":
    d = st[k]
    rows.append([lab[k], str(d["n"]), pc(d["gen"], 1), pc(d["abstain"]) if d["abstain"] else "-", pc(d["forged"]), f"{d['auc']:.3f}"])
story += [tbl(rows, [58 * mm, 20 * mm, 24 * mm, 24 * mm, 24 * mm, 24 * mm], bold_last=True),
          P("표 4. 원본 시나리오, 테스트 분할. ①의 위조 적발 99%는 OCR이 어차피 자주 틀려서 다 걸린 값이라 의미가 없다(정상 오탐 32%). ①~③의 대상은 품목 합계가 0.5% "
            "안으로 맞는 217장, ④부터는 정확히 같은 212장이다. ⑤의 임계값은 검증 분할 정상 점수의 98분위수(오탐 2% 목표)다.", SM),
          P("<b>각 단계가 한 일.</b> ② 같은 총액을 크롭 위치·배율을 바꿔 7번 읽고, 같은 값으로 안정적으로 읽혔을 때만 통과/의심으로 판정하고 흔들리면 보류한다(오독은 무작위, "
            "위조된 글자는 반복해서 같은 값으로 읽힌다). ③ EasyOCR 인식기를 학습 분할의 총액 크롭으로 미세조정했다(검증 읽기 정확도 원본 61%→81%). 첫 시도는 정답에서 쉼표를 "
            "빼서 정확도가 7%로 무너졌고, 정답을 인쇄된 모양 그대로 주어 해결했다. ④ 소수 .00과 Rp 접두어를 처리했다. ⑤ '읽은 값 = 기대값?' 대신 읽기 모델의 글자별 확률로 "
            "'이 이미지가 기대 총액일 확률'을 계산한다(표기 후보 45가지를 고려). 보류가 없어지고 AUC가 0.94→0.99로 올랐다. ⑥ 읽기 모델을 인쇄된 글자 그대로(Rp·소수 포함) 다시 "
            "학습하고, 해상도(선명도) 구간별 임계값으로 보정했다."),
          P("<b>오탐 원인 분석.</b> 단계 ④에서 정상 영수증이 위조로 의심된 사례를 열어 보니, 이미지에 9.500,00처럼 소수가 인쇄돼 있었는데 처리하지 않아서였고, 총액 앞 Rp가 "
            "숫자 89로 읽히는 경우, 품목 합계와 총액이 1~3원 어긋난 반올림 사례가 있었다. 단계 ⑤에서는 점수가 극단적으로 높은 정상 영수증이 거의 전부 Rp가 인쇄된 것이었다.")]

story += [P("6.1 최종 구성의 시나리오별 성능", H2), img("r_final", 3.4 / 8),
          P("그림 4. 최종 구성(읽기 v2 + 확률 점수 + 선명도 3구간 보정, 오탐 목표 5%). 임계값은 검증 분할 정상 영수증만으로 정했다.", SM)]
rows = [head("오탐 목표", [SCH[x] for x in SC])]
for lbl, c in (("5% — 정상 오탐 / 위조 적발", fin5), ("2% — 정상 오탐 / 위조 적발", fin2)):
    rows.append([lbl] + [f"{pc(c[x]['genuine'], 1)} / {pc(c[x]['forged'])}" for x in SC])
rows.append(["위조 vs 대조군 AUC"] + [f"{N['final_auc_ctrl'][x]:.3f}" for x in SC])
story += [tbl(rows, [46 * mm] + [22.3 * mm] * 6),
          P(f"표 5. 테스트 {N['final_n']}장(CORD·KORIE). 보정 없이 원본 임계값 하나를 쓰면 저해상도에서 오탐이 10%대로 올라가서, 선명도(상자 크기와 무관하게 같은 높이로 맞춘 라플라시안 분산)로 "
            f"3구간을 나눠 임계값을 따로 정했다. 데이터셋별 원본(5%): CORD 오탐 {pc(N['final_by_ds']['cord']['genuine'], 1)}·적발 {pc(N['final_by_ds']['cord']['forged'])}, "
            f"KORIE 오탐 {pc(N['final_by_ds']['korie']['genuine'], 1)}·적발 {pc(N['final_by_ds']['korie']['forged'])}.", SM),
          P(f"0.25배에서 보정(2% 목표)은 정상 오탐 {pc(fin2['low_0.25']['genuine'], 1)}에서 위조의 {pc(fin2['low_0.25']['forged'])}를 잡는다. 같은 시나리오의 정상 점수로 임계값을 직접 정하는 "
            f"이상적인 경우(테스트 정상 점수 사용, 실제로는 불가능)는 오탐 1%에서 {pc(N['ideal_low025']['0.01'])}, 2%에서 {pc(N['ideal_low025']['0.02'])}다. 즉 해상도를 미리 몰라도 "
            "선명도 구간 보정이 시나리오를 알고 정한 이상적인 임계값에 가까운 점에 도달한다. 다만 저해상도의 적발률 자체는 여전히 낮다.")]

story += [P("7. 현실성 사다리: 상한에서 현실 조건까지", H1), img("r_real", 3.2 / 8),
          P("그림 5. 같은 검사를 '정답에 얼마나 기대는가'를 바꿔 가며 측정(위조 vs 대조군 AUC, 테스트).", SM),
          P("규칙 검사의 상한은 품목 금액과 위치를 정답으로 쓴 조건이다. 실제 앱에서는 품목을 읽어야 하고 위치도 찾아야 해서 두 단계로 풀어 봤다."),
          tbl([head("조건(CORD)", ["판정 가능", "합계 복원 정확도", "AUC", "오탐 / 적발*"]),
               ["정답 품목 + 정답 위치", "100%", "-", f"{io['original']['auc_gt']:.3f}", "-"],
               ["읽은 품목 + 정답 위치 (원본)", pc(io["original"]["coverage"]), pc(io["original"]["accuracy"], 1), f"{io['original']['auc_ocr']:.3f}",
                f"{pc(N['items_ocr_cal5']['original']['gen'], 1)} / {pc(N['items_ocr_cal5']['original']['forged'])}"],
               ["읽은 품목 + 정답 위치 (0.5배)", pc(io["low_0.5"]["coverage"]), pc(io["low_0.5"]["accuracy"], 1), f"{io['low_0.5']['auc_ocr']:.3f}",
                f"{pc(N['items_ocr_cal5']['low_0.5']['gen'], 1)} / {pc(N['items_ocr_cal5']['low_0.5']['forged'])}"],
               ["읽은 품목 + 정답 위치 (0.25배)", pc(io["low_0.25"]["coverage"]), pc(io["low_0.25"]["accuracy"], 1), f"{io['low_0.25']['auc_ocr']:.3f}",
                f"{pc(N['items_ocr_cal5']['low_0.25']['gen'], 1)} / {pc(N['items_ocr_cal5']['low_0.25']['forged'])}"]],
              [58 * mm, 22 * mm, 34 * mm, 18 * mm, 32 * mm]),
          P(f"표 6. CORD 테스트 {io['original']['n']}장, 품목·세금 박스가 정답에 있는 영수증. '판정 가능'은 모든 필드가 안정적으로 읽혀 기대 총액을 만들 수 있는 비율(나머지는 보류), "
            "'합계 복원 정확도'는 그중 읽은 합이 정답 합계와 같은 비율. *오탐 5% 목표 보정, 판정 가능한 영수증 기준.", SM),
          P(f"<b>(a) 품목을 읽어도 원본에서는 쓸 만하다.</b> 판정 가능한 {pc(io['original']['coverage'])}에서 합계를 {pc(io['original']['accuracy'], 1)} 복원하고, AUC는 "
            f"{io['original']['auc_gt']:.2f}에서 {io['original']['auc_ocr']:.2f}로 소폭만 낮아진다. 대신 영수증의 약 {pc(1 - io['original']['coverage'])}는 필드를 안정적으로 읽지 못해 판정이 보류되고, "
            "필드가 5개를 넘으면 판정 가능 비율이 급감한다. 0.25배에서는 합계 복원이 무너진다(정확도 " + pc(io["low_0.25"]["accuracy"]) + ")."),
          P(f"<b>(b) 위치까지 OCR로 찾으면 크게 떨어진다.</b> 총액 위쪽에서 검출한 금액 상자를 읽고, 그 합으로 만든 후보 총액(연속 구간 합 + 뒤쪽 금액 최대 2개, 역할은 따지지 않음)과 "
            f"읽은 총액을 비교했다. 정답 총액이 후보 안에 있는 비율이 {pc(de['original']['cand_recall'])}뿐이고(후보 평균 {de['original']['mean_cands']:.0f}개) AUC는 {de['original']['auc']:.2f}다. "
            "후보가 많을수록 위조된 값이 우연히 맞을 수 있어서 위조를 '확정'하는 용도로는 쓸 수 없다."),
          tbl([head("검출 기반(CORD+KORIE)", ["후보 재현율", "AUC", "정상 자동 통과", "위조 새어 나감"]),
               *[[SCK[x], pc(de[x]["cand_recall"]), f"{de[x]['auc']:.3f}", pc(de[x]["pass_gen"]), pc(de[x]["pass_forged"], 1)]
                 for x in ("original", "low_0.5", "low_0.25")]],
              [50 * mm, 32 * mm, 22 * mm, 32 * mm, 32 * mm]),
          P(f"표 7. 점수 2 이하를 자동 통과로 본 결과(테스트 {de['original']['n']}장). 원본에서 CORD는 정상 {pc(de['original_cord']['pass_gen'])} 통과·위조 "
            f"{pc(de['original_cord']['pass_forged'], 1)} 새어 나가고, KORIE는 정상 {pc(de['original_korie']['pass_gen'])} 통과·위조 {pc(de['original_korie']['pass_forged'], 1)} 새어 나간다"
            "(KORIE는 후보가 많아 우연히 맞는 경우가 늘어난다). 통과 기준 점수 2는 검증 분할 미리보기에서 본 값이다.", SM),
          P("<b>정리.</b> '정답 → 읽은 품목 → 검출한 위치'로 현실에 가까워질수록 AUC가 0.99 → 0.96 → 0.77로 내려간다. 손실의 대부분은 읽기가 아니라 <b>위치 검출과 후보 만들기</b>에서 생긴다. "
            "현실 조건의 end-to-end는 사람이 확인할 영수증을 줄여 주는 선별 도구 수준이다.", WARN)]

rj = N["rejected"]
rows = [head("검증 분할 AUC(위조 vs 대조군)", ["원본", "0.25배", "판단"]),
        ["기준: 읽기 v1, 중앙값 집계", f"{rj['original']['single']:.3f}", f"{rj['low_0.25']['single']:.3f}", "-"],
        ["두 읽기 모델 앙상블(낮은 점수 사용)", f"{rj['original']['ensemble']:.3f}", f"{rj['low_0.25']['ensemble']:.3f}", "채택 안 함: 이득 없음, 비용 2배"],
        ["점수 집계를 최솟값으로", f"{rj['original']['min_agg']:.3f}", f"{rj['low_0.25']['min_agg']:.3f}", "채택 안 함: 오차 범위"],
        ["읽기 v2 (인쇄된 글자 그대로 학습)", f"{rj['original']['reader_v2']:.3f}", f"{rj['low_0.25']['reader_v2']:.3f}", "채택: 보정 후 5/6 시나리오에서 소폭 개선"],
        ["v2로 7번 → 15번 읽기", f"{rj['original']['reads15']:.3f}", f"{rj['low_0.25']['reads15']:.3f}", "채택 안 함: 변화 없음"],
        ["읽기 v3 (저해상도 가중 학습)", "-", "-", "채택 안 함: 읽기 정확도 0.664 < 0.672"]]
story += [P("8. 기각한 시도 (효과가 오차 범위)", H1), tbl(rows, [68 * mm, 20 * mm, 20 * mm, 66 * mm]),
          P("표 8. 개선 시도는 검증 분할에서만 판단했고, 오차 범위(AUC ±0.01~0.02)를 넘지 못하면 채택하지 않았다. 마지막 몇 번의 시도가 모두 이 범위 안이어서 이 방법의 개선 여지는 소진된 것으로 본다.", SM)]

mo = N["mobile"]
rows = [head("모델", ["크기(MB)", "파라미터(M)", "연산량(GFLOPs)", "CPU 지연(ms)", "ONNX 지연(ms)", "원본 AUC"])]
for m in ("classical", "mobilenetv3_large_100", "efficientnet_b0", "resnet50", "convnext_tiny", "deit_tiny_patch16_224"):
    d = mo[m]
    f = lambda k, fmt: "-" if d[k] != d[k] else format(d[k], fmt)
    rows.append([MK[m], f("size_mb", ".1f"), f("params_m", ".1f"), f("flops_g", ".2f"), f("latency_ms_cpu", ".1f"), f("onnx_latency_ms", ".1f"), f("auc", ".2f")])
rec = N["risk_mobile_recall"]
story += [P("9. 모바일 적합성과 재무 위험", H1), tbl(rows, [38 * mm] + [22 * mm] * 6),
          P("표 9. CNN 탐지기의 크기와 CPU 지연(패치 1개). 실제 스마트폰 측정이 아닌 서버 CPU 대용치다. MobileNetV3(17MB, 약 15ms)와 EfficientNet-B0는 모바일에 올릴 만한 크기지만, "
            "가벼워도 해상도가 낮으면 탐지가 안 되므로 크기보다 입력 품질이 더 큰 제약이다. 규칙 검사는 읽기 모델(약 380만 파라미터)과 CTC 확률 계산이 전부라 같은 수준으로 가볍다.", SM),
          P(f"<b>재무.</b> CNN 탐지기(MobileNetV3, 위조 발생률 5% 가정)의 위조 적발률은 원본 SROIE {pc(rec['sroie']['original'])}, CORD {pc(rec['cord']['original'])}, "
            f"KORIE {pc(rec['korie']['original'])}에 그치고 저해상도에서는 1% 이하로 떨어져 놓친 금액이 위조된 금액 전체와 같아진다(통화가 달라 합산하지 않는다). "
            "위조 발생률 1·5·10%는 가정값이다. 규칙 검사 쪽은 위조 발생률 5%를 가정하면 의심 표시 중 실제 위조 비율이 " + pc(N['final_precision5']) + "(원본, 5% 보정)라 '확정'이 아니라 '확인 요청'으로 읽어야 한다.")]

story += [P("10. 한계와 정직한 주의점", H1)]
for t in [
    "<b>위조가 합성이다.</b> 총액만, 항상 값을 바꾸는 위조라 규칙 검사에 유리하다. 실제 위조 영수증(Find it again 등)으로는 검증하지 못했다. 실제 위조는 품목도 같이 고칠 수 있다.",
    "<b>품목 금액이 정답 데이터인 조건이 상한이다.</b> 7장에서 이를 풀어 보았고 현실 조건에서는 AUC 0.77까지 내려간다. 총액 위치도 정답을 썼다(실제 앱에서는 이것도 찾아야 한다).",
    "<b>적용 범위.</b> CORD·KORIE 중 품목 합계가 총액과 정확히 같은 영수증(약 90%)에만 적용된다. SROIE는 품목이 없어 해당하지 않는다.",
    "<b>테스트 분할 사용 이력.</b> 같은 테스트 분할을 여러 구성에 적용했다. 구성과 임계값은 검증 분할로 정했지만, (1) 소수 .00·반올림 문제는 테스트 오탐 목록을 보고 찾았고(이후 검증 분할에서 같은 현상을 확인했으나 빈도는 낮았다), "
    "(2) 오탐 목표 5%는 테스트 표를 본 뒤 정했으며, (3) 자동 통과 기준(점수 2)은 검증 분할 미리보기에서 본 값이다. 5%와 2% 두 줄을 모두 실은 이유다.",
    "<b>표본이 작다.</b> 테스트 212장(CORD 126, KORIE 86). 위조 통과 0건 같은 수치는 신뢰구간이 넓다(212장 중 0건이면 실제 비율이 약 1.4%까지 가능). 시드 반복은 CNN 비교에만 했고 규칙 검사는 단일 학습이다.",
    "<b>저해상도는 한계가 있다.</b> 0.25배 이하에서는 숫자 정보가 사라져 위조 적발이 약 60%, 현실 조건에서는 사실상 불가능하다. 입력 품질이 가장 큰 제약이다.",
    "<b>대조군 의심 비율이 정상본보다 높다.</b> 합성 렌더링이 지운 흔적을 남기고 OCR이 이를 숫자로 읽는 경우가 있어서이며, 측정 쪽의 부산물이다.",
    "<b>KORIE는 이미 열화된 데이터</b>라 '원본'이 깨끗한 기준선이 아니고, 라이선스 미표기로 이미지를 재배포하지 않는다. 속도는 CPU 대용치다."]:
    story.append(P("· " + t))

story += [P("11. 결론과 다음 단계", H1),
          P("(1) 사진 해상도가 낮아지면 OCR 오독과 위조 탐지가 함께 무너진다. (2) CNN 위조 탐지기는 렌더링 흔적을 볼 뿐이라 실제 위조 탐지로 주장할 수 없고, 값의 일관성 검사로 바꿔야 지름길이 사라진다. "
            f"(3) 규칙 검사는 6단계 개선으로 대조군 AUC {st['1']['auc']:.2f} → {st['6']['auc']:.2f}까지 올랐지만 품목을 정답으로 쓴 상한이며, 품목과 위치를 읽는 현실 조건에서는 선별 도구 수준이다. "
            "(4) 마지막 몇 가지 개선 시도(앙상블, 집계 방식, 읽는 횟수, 저해상도 가중 학습)는 모두 오차 범위 안이어서 이 방법의 개선 여지는 소진된 것으로 본다."),
          P("<b>다음 단계.</b> 실제 위조 영수증으로 검증, 위치 검출 단계(후보 재현율 66%) 개선, 총액 위치까지 OCR로 찾기, 부호가 필요한 필드(할인) 처리, 실제 스마트폰 측정, 품목이 있는 더 큰 데이터."),
          Spacer(1, 6),
          P("데이터: SROIE(CC-BY-4.0), CORD(CC BY 4.0), KORIE(github.com/MahmoudSalah/KORIE, 라이선스 미표기). 선행연구: Find it again!(ICDAR 2023), DocTamper(CVPR 2023), "
            "DocForgeNet(ICDAR 2025), AIForge-Doc(2026). 모든 수치는 scripts/report_numbers.py가 results*/에서 계산한다(docs/report_numbers.json).", SM)]


def foot(c, d):
    c.saveState(); c.setFont("K", 8); c.setFillColor(colors.grey)
    c.drawString(18 * mm, 10 * mm, "ReceiptGuard 결과 보고서"); c.drawRightString(192 * mm, 10 * mm, str(d.page)); c.restoreState()


out = os.path.join(ROOT, "docs", "ReceiptGuard_결과보고서.pdf")
doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                        title="ReceiptGuard 결과 보고서", author="ReceiptGuard")
doc.build(story, onFirstPage=foot, onLaterPages=foot)
print("ok", out)

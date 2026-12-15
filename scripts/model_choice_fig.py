"""모델 선택 그림: 후보 6종(CNN·고전)과 최종(규칙 검사)을 '정상 오탐 5% 안에서 위조를 몇 %나 잡는가'로 화질별 비교한다.
같은 212장(규칙 검사 평가 대상)으로 맞춘 비교. python scripts/model_choice_fig.py → docs/report_fig/model_choice.png"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "docs", "report_numbers.json")))
fm.fontManager.addfont("/System/Library/Fonts/AppleSDGothicNeo.ttc")
plt.rcParams["font.family"] = "Apple SD Gothic Neo"; plt.rcParams["axes.unicode_minus"] = False

s = pd.read_csv(os.path.join(ROOT, "results", "scores.csv"))
ids = set(pd.read_csv(os.path.join(ROOT, "results_final", "cal_test_scores.csv"))["receipt_id"])
SC = ["original", "low_0.5"]; XL = ["원본", "0.5배"]
cands = [("classical", "고전 (ELA+SVM)", "#c8c8cc"), ("mobilenetv3_large_100", "MobileNetV3", "#9a9aa2"),
         ("efficientnet_b0", "EfficientNet-B0", "#6e6e78"), ("resnet50", "ResNet50", "#3b3b44"),
         ("deit_tiny_patch16_224", "DeiT-tiny (학습 실패)", "#d9a066"), ("convnext_tiny", "ConvNeXt-tiny (학습 실패)", "#b7794a")]
rec = {}
for m, _, _ in cands:
    rec[m] = []
    for sc in SC:
        g = s[(s.model == m) & (s.scenario == sc) & (s.receipt_id.isin(ids))]
        gen = g[g.kind == "genuine"].score.values; fo = g[g.kind == "forged"].score.values
        rec[m].append(float((fo > np.quantile(gen, 0.95)).mean() * 100))
final = [d["final_cal5"][k]["forged"] * 100 for k in SC]
size = {m: d["mobile"][m]["size_mb"] for m, _, _ in cands}
BLUE = "#0066cc"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.3), gridspec_kw={"width_ratios": [5, 3]})
for m, nm, col in cands:
    a1.plot(XL, rec[m], marker="o", lw=2, color=col, label=nm)
    pass
a1.plot(XL, final, marker="o", lw=4, color=BLUE, label="EasyOCR 미세조정 (최종)", zorder=5)
for i, v in enumerate(final): a1.text(i + (0.07 if i == 0 else 0), v + (-9 if i == 0 else 3.5), f"{v:.0f}%", color=BLUE, fontsize=13, fontweight="bold", ha="center")
for i, v in enumerate(rec["resnet50"][:2]): a1.text(i - 0.06, v + (3 if i == 0 else -6), f"{v:.0f}%", color="#3b3b44", fontsize=11, ha="right")
a1.set_ylim(0, 108); a1.set_xlim(-0.3, 1.3); a1.set_ylabel("잡아낸 위조 비율 (%)", fontsize=12)
a1.set_title("① 화질이 나빠져도 위조를 잡는가\n(정상 영수증 오탐은 5% 안으로 맞춤)", fontsize=15, loc="left", pad=14)
a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=10.5, frameon=False)
a1.spines[["top", "right"]].set_visible(False); a1.tick_params(labelsize=12)

names = [n for _, n, _ in cands] + ["EasyOCR 미세조정\n(최종, 인식기)"]
sz = [size[m] for m, _, _ in cands] + [15.1]
cols = [c for _, _, c in cands] + [BLUE]
b = a2.barh(names[::-1], sz[::-1], color=cols[::-1], height=0.6)
for r, v in zip(b, sz[::-1]): a2.text(v + 1.5, r.get_y() + r.get_height() / 2, f"{v:.0f}MB", va="center", fontsize=12)
a2.set_xlim(0, 128); a2.set_title("② 모델 크기\n(작을수록 폰에 넣기 쉬움)", fontsize=15, loc="left", pad=14)
a2.spines[["top", "right"]].set_visible(False); a2.tick_params(labelsize=11.5)
fig.suptitle("원본에서는 ResNet50이 가장 높지만, 화질이 나빠져도 버틴 것은 미세조정 EasyOCR이었다", fontsize=17, fontweight="bold", x=0.02, ha="left", y=0.99)
fig.text(0.02, 0.01, "같은 212장(CORD·KORIE, 품목 합계=총액), 위조 vs 정상본. CNN은 정상 오탐 5%, EasyOCR 방식은 3.8% 기준. EasyOCR 방식은 읽은 총액을 품목 합계와 비교하므로 품목 금액이 필요하고, 위조는 모두 합성이다.", fontsize=10.5, color="#777")
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
out = os.path.join(ROOT, "docs", "report_fig", "model_choice.png"); fig.savefig(out, dpi=130); print(out, {k: [round(x) for x in v] for k, v in rec.items()}, [round(x) for x in final])

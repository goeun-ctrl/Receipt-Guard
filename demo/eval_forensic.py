"""편집 흔적 신호 평가: 정상 / 위조(총액 숫자를 바꿈) / 대조군(같은 숫자를 다시 그림)에서 신호 크기를 비교한다."""
import json, os, sys, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import rg_demo as D
from forensic import edit_signal
from receiptguard.data import Receipt
from receiptguard.degrade import apply_scenario, scale_box
from receiptguard.ocr import detect_boxes
from receiptguard.patches import KIND_ORDER, _variant
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
D._install_reader()
sets = [("CORD", json.load(open(os.path.join(HERE, "samples/samples.json"))), lambda s: os.path.join(HERE, "samples/images", s["id"] + ".jpg"), "cord"),
        ("한글", json.load(open(os.path.join(HERE, "real_kr/samples.json"))), lambda s: os.path.join(HERE, "real_kr/images", s["id"] + ".jpg"), "cord")]
rows = []
for name, S, path, ds in sets:
    for s in S:
        r = Receipt(id=s["id"], dataset=ds, image_path=path(s), width=s["width"], height=s["height"],
                    total_text=s["total_text"], total_value=float(s["expected_total"]), box=tuple(s["box"]))
        img = r.load_image()
        for kind in ("genuine", "forged", "control"):
            rng = np.random.default_rng([0, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
            src, box, _ = _variant(r, img, kind, rng, "blended")
            for scn in ("original", "low_0.5"):
                deg = apply_scenario(src, scn)
                sb = scale_box(box, scn, img.size)
                boxes = detect_boxes(deg, "easyocr")
                z, f, n = edit_signal(deg, sb, boxes)
                rows.append((name, s["id"], kind, scn, z, f, n))
import pandas as pd
df = pd.DataFrame(rows, columns=["set", "id", "kind", "scn", "z", "feat", "n_ref"])
df.to_csv(os.path.join(HERE, "forensic_results.csv"), index=False)
print("비교 가능 비율:", df.groupby(["set", "scn"])["z"].apply(lambda x: x.notna().mean()).round(2).to_dict())
for (st, scn), g in df.dropna(subset=["z"]).groupby(["set", "scn"]):
    gen = g[g.kind == "genuine"].z; ed = g[g.kind != "genuine"].z; fo = g[g.kind == "forged"].z; co = g[g.kind == "control"].z
    auc = roc_auc_score([0]*len(gen)+[1]*len(ed), list(gen)+list(ed)) if len(gen) and len(ed) else float("nan")
    print(st, scn, "n(정상/위조/대조)=", len(gen), len(fo), len(co), "중앙값 z 정상/위조/대조 = %.1f/%.1f/%.1f" % (gen.median(), fo.median(), co.median()), "AUC(정상 vs 편집) = %.2f" % auc)

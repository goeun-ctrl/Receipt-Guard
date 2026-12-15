"""품목 금액 자동 읽기 판정 평가: 샘플(CORD 10장)과 직접 찍은 한글 영수증(7장)의 정상/위조.
python demo/eval_auto.py  →  demo/auto_results.csv"""
import json, os, sys, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rg_demo as D
from receiptguard.data import Receipt
from receiptguard.degrade import apply_scenario, scale_box
from receiptguard.ocr import detect_boxes
from receiptguard.patches import KIND_ORDER, _variant

sets = [("CORD", D.samples(), None), ("한글", json.load(open(os.path.join(D.HERE, "real_kr", "samples.json"), encoding="utf-8")), os.path.join(D.HERE, "real_kr", "images"))]
rows = []
for name, smp, imgdir in sets:
    for s in smp:
        path = os.path.join(imgdir, s["id"] + ".jpg") if imgdir else os.path.join(D.HERE, "samples", "images", s["id"] + ".jpg")
        r = Receipt(id=s["id"], dataset="cord", image_path=path, width=s["width"], height=s["height"], total_text=s["total_text"],
                    total_value=float(s["expected_total"]), box=tuple(s["box"]))
        img = r.load_image()
        for kind in ("genuine", "forged"):
            rng = np.random.default_rng([0, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
            src, box, _ = _variant(r, img, kind, rng, "blended")
            for scn in ("original", "low_0.5"):
                deg = apply_scenario(src, scn); sbox = scale_box(box, scn, img.size)
                t = time.time(); boxes = detect_boxes(deg, "easyocr")
                res = D.auto_judge(deg, sbox, boxes)
                rows.append({"set": name, "id": s["id"], "kind": kind, "scn": scn, "read": res["read"], "gt_total": s["expected_total"],
                             "expected": res["expected"], "score": round(res["score"], 1), "theta": round(res["theta"], 1), "suspect": res["suspect"],
                             "n_amounts": len(res["amounts"]), "sec": round(time.time() - t, 1)})
                print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(D.HERE, "auto_results.csv"), index=False)
print(df.groupby(["set", "scn", "kind"])["suspect"].agg(["sum", "count"]).to_string())

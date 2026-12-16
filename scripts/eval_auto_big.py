"""자동 분석(총액 위치 찾기 → 합계 비교 → 편집 흔적)을 테스트 영수증 전체에서 평가한다(서버용).
사용: SHARD=0 NSHARD=8 python scripts/eval_auto_big.py   → results_auto/auto_shard0.csv
(영수증 id를 해시로 나눠 여러 프로세스로 병렬 실행한 뒤 csv를 합친다. 시나리오는 원본만, 품목 합계가 총액과 같은 영수증만 쓴다.)"""
import json, os, sys, zlib

ROOT = os.getcwd()
sys.path[:0] = [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "demo")]
import numpy as np, pandas as pd
import rg_demo as D
from receiptguard.evaluate import _test_receipts
from receiptguard.ocr import detect_boxes
from receiptguard.patches import KIND_ORDER, _variant


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(x1 - x0, 0) * max(y1 - y0, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


shard, nshard = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
limit = int(os.environ.get("LIMIT", 0)) or None
with open("data/manifest/items.jsonl", encoding="utf-8") as f:
    items = {d["id"]: d for d in (json.loads(l) for l in f if l.strip())}
rs = [r for r in _test_receipts("data/manifest/receipts.jsonl", os.environ.get("SPLIT", "test"), 0) if r.id in items and items[r.id]["reconciled"]]
rs = [r for r in rs if zlib.crc32(r.id.encode()) % nshard == shard][:limit]
OUTD = os.environ.get("OUTD", "results_auto"); os.makedirs(OUTD, exist_ok=True)
D._verifier()
rows = []
for r in rs:
    img = r.load_image()
    for kind in ("genuine", "forged"):
        rng = np.random.default_rng([0, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
        src, box, _ = _variant(r, img, kind, rng, "blended")
        try:
            res = D.analyze(src)
        except Exception as e:  # 한 장이 실패해도 계속한다
            rows.append({"id": r.id, "dataset": r.dataset, "kind": kind, "error": str(e)[:80]}); continue
        if res.get("error"):
            rows.append({"id": r.id, "dataset": r.dataset, "kind": kind, "error": res["error"]}); continue
        tb = res["total_box"]
        rows.append({"id": r.id, "dataset": r.dataset, "kind": kind, "iou": round(iou(tb, box), 2), "found_read": res["read"],
                     "gt_total": float(items[r.id]["expected_total"]), "found_by": res["found_by"], "expected": res["expected"], "score": round(res["score"], 1),
                     "suspect": bool(res["suspect"]), "n_traces": len(res["traces"]), "evidence": res["evidence"], "max_z": max(res["all_z"] or [0]), "tot_z": max([t["z"] for t in res["traces"] if t["is_total"]] or [0]), "n_amounts": res["n_amounts"],
                     "cnn_tot": max([c["p"] for c in res["cnn"] if c["is_total"]] or [-1]), "cnn_max": max([c["p"] for c in res["cnn"]] or [-1]),
                     "cnn_gt": max([c["p"] for c in res["cnn"] if iou(c["box"], box) >= 0.3] or [-1]),
                     "cnn_other": max([c["p"] for c in res["cnn"] if iou(c["box"], box) < 0.3] or [-1])})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{OUTD}/auto_shard{shard}.csv", index=False)
print("완료", flush=True)

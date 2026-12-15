"""총액 찾기 개선용: 테스트 영수증마다 글자 상자·금액 읽기·항목 이름을 한 번만 계산해 저장한다(서버용).
SHARD=0 NSHARD=4 python scripts/cache_pools_big.py → results_auto/pool_shard0.pkl"""
import json, os, pickle, sys, zlib
ROOT = os.getcwd()
sys.path[:0] = [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "demo")]
import rg_demo as D
from receiptguard.evaluate import _test_receipts
from receiptguard.ocr import detect_boxes

shard, nshard = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
items = {d["id"]: d for d in (json.loads(l) for l in open("data/manifest/items.jsonl", encoding="utf-8") if l.strip())}
rs = [r for r in _test_receipts("data/manifest/receipts.jsonl", "test", 0) if r.id in items and items[r.id]["reconciled"]]
rs = [r for r in rs if zlib.crc32(r.id.encode()) % nshard == shard]
D._verifier(); out = []
for r in rs:
    img = r.load_image(); boxes = detect_boxes(img, "easyocr"); pool = D.read_all_amounts(img, boxes)
    out.append({"set": r.dataset, "id": r.id, "gt_box": tuple(r.box), "gt": float(items[r.id]["expected_total"]), "size": img.size,
                "boxes": boxes, "pool": pool, "labels": {b: D.box_label(img, boxes, b) for v, b in pool}})
    print(r.id, len(pool), flush=True)
    pickle.dump(out, open(f"results_auto/pool_shard{shard}.pkl", "wb"))
print("완료", flush=True)

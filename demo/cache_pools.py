"""총액 찾기 개선용: 영수증별 글자 상자·금액 읽기·항목 이름을 한 번만 계산해 저장한다(demo/pool_cache.pkl)."""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rg_demo as D
from receiptguard.data import Receipt
from receiptguard.ocr import detect_boxes

D._verifier()
sets = [("CORD", D.samples(), None), ("한글", json.load(open(os.path.join(D.HERE, "real_kr", "samples.json"), encoding="utf-8")), os.path.join(D.HERE, "real_kr", "images"))]
out = []
for name, smp, imgdir in sets:
    for s in smp:
        path = os.path.join(imgdir, s["id"] + ".jpg") if imgdir else os.path.join(D.HERE, "samples", "images", s["id"] + ".jpg")
        r = Receipt(id=s["id"], dataset="cord", image_path=path, width=s["width"], height=s["height"], total_text=s["total_text"], total_value=float(s["expected_total"]), box=tuple(s["box"]))
        img = r.load_image(); boxes = detect_boxes(img, "easyocr"); pool = D.read_all_amounts(img, boxes)
        labs = {b: D.box_label(img, boxes, b) for v, b in pool}
        out.append({"set": name, "id": s["id"], "gt_box": tuple(s["box"]), "gt": s["expected_total"], "size": img.size, "boxes": boxes, "pool": pool, "labels": labs})
        print(name, s["id"], len(pool), flush=True)
pickle.dump(out, open(os.path.join(D.HERE, "pool_cache.pkl"), "wb"))
print("done")

"""총액 위치 자동 찾기 평가(원본 영수증): 찾은 상자가 정답 총액 상자와 겹치는가(IoU>=0.3), 값이 맞는가.
python demo/eval_find_total.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rg_demo as D
from receiptguard.data import Receipt
from receiptguard.ocr import detect_boxes

def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(x1 - x0, 0) * max(y1 - y0, 0)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

D._verifier()
sets = [("CORD", D.samples(), None), ("한글", json.load(open(os.path.join(D.HERE, "real_kr", "samples.json"), encoding="utf-8")), os.path.join(D.HERE, "real_kr", "images"))]
for name, smp, imgdir in sets:
    ok = 0
    for s in smp:
        path = os.path.join(imgdir, s["id"] + ".jpg") if imgdir else os.path.join(D.HERE, "samples", "images", s["id"] + ".jpg")
        r = Receipt(id=s["id"], dataset="cord", image_path=path, width=s["width"], height=s["height"], total_text=s["total_text"], total_value=float(s["expected_total"]), box=tuple(s["box"]))
        img = r.load_image(); boxes = detect_boxes(img, "easyocr"); pool = D.read_all_amounts(img, boxes)
        ft = D.find_total(img, boxes, pool)
        if ft is None:
            print(name, s["id"], "찾지 못함"); continue
        b, v, lab, how = ft
        hit = iou(b, s["box"]) >= 0.3
        ok += hit
        print(name, s["id"], "OK" if hit else "MISS", "값", v, "정답", s["expected_total"], "|", how, repr(lab)[:20], flush=True)
    print(name, "총액 위치 맞춤", ok, "/", len(smp), flush=True)

"""최종 구성의 속도·크기 측정(맥 CPU). 영수증 1장 = 총액 크롭 7개를 읽기 모델로 점수화.
python demo/bench_final.py  →  docs/bench_final.json (장치, 중앙값, 크기)"""
import json, os, platform, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import rg_demo as D
from receiptguard.ocr import VARIANTS, crop_total, detect_boxes
from receiptguard.verify import verify_crop_scores

torch.set_num_threads(int(os.environ.get("THREADS", "4")))
s = D.samples()[0]; D._verifier(); (model, conv, dev), _ = D._STATE["v"], D._STATE["cal"]
from PIL import Image
from receiptguard.data import Receipt
r = Receipt(id=s["id"], dataset="cord", image_path=os.path.join(D.HERE, "samples", "images", s["id"] + ".jpg"), width=s["width"], height=s["height"],
            total_text=s["total_text"], total_value=s["expected_total"], box=tuple(s["box"]))
img = r.load_image()
def once():
    crops = [crop_total(img, tuple(s["box"]), a, b, c) for a, b, c in VARIANTS]
    t = time.perf_counter(); verify_crop_scores(model, conv, crops, s["expected_total"], device=dev); return (time.perf_counter() - t) * 1000
for _ in range(3): once()
v = [once() for _ in range(30)]
det = []
for _ in range(2): detect_boxes(img, "easyocr")
for _ in range(5):
    t = time.perf_counter(); detect_boxes(img, "easyocr"); det.append((time.perf_counter() - t) * 1000)
n_params = sum(p.numel() for p in model.parameters())
out = {"device": platform.platform(), "chip": platform.machine(), "threads": torch.get_num_threads(), "torch": torch.__version__,
       "verify_7crops_ms_median": round(statistics.median(v), 1), "verify_7crops_ms_p90": round(float(np.percentile(v, 90)), 1),
       "detect_boxes_ms_median": round(statistics.median(det), 1),
       "reader_params_m": round(n_params / 1e6, 2), "reader_file_mb": round(os.path.getsize(os.environ["RECEIPTGUARD_READER_WEIGHTS"]) / 1e6, 1),
       "detector_file_mb": round(os.path.getsize(os.path.expanduser("~/.EasyOCR/model/craft_mlt_25k.pth")) / 1e6, 1)}
json.dump(out, open(os.path.join(D.ROOT, "docs", "bench_final.json"), "w"), indent=1); print(json.dumps(out, indent=1))

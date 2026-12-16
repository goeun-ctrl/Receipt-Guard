import os, sys, glob, zlib, json
sys.path.insert(0, "~/Desktop/receipt/demo")
import numpy as np
import rg_demo as D
from PIL import Image, ImageOps
from receiptguard.data import Receipt
from receiptguard.patches import KIND_ORDER, _variant
H = os.path.expanduser("~/Desktop/영수증/")
_all = [f for f in sorted(glob.glob(H + "KakaoTalk_Photo_2026-12-16*")) if "12-33-37" not in f and f.lower().endswith((".jpeg",".jpg"))][:10]
fs = sorted(glob.glob(H + "KakaoTalk_Photo_2026-12-16-12-33-37*.jpeg")) + sorted(glob.glob(H + "KOREAN_RECEIPT_OTS_*.jpg")) + sorted(glob.glob("~/Desktop/receipt/demo/real_kr/images/r*.jpg")) + _all + ["SCRATCH/n1457.jpg","SCRATCH/n2353r.jpg"]
out = open("SCRATCH/combo44.jsonl", "w")
for f in fs:
    k = os.path.basename(f)[-14:-4].replace(" ","_")
    im = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); s = 1400 / max(im.size); im = im.resize((round(im.width * s), round(im.height * s)))
    row = {"id": k}
    try:
        r = D.analyze(im)
        if "error" in r: row["err"] = r["error"]; out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush(); continue
        row["orig"] = [round(c["p"], 3) for c in r["cnn"]]; row["o_sus"] = bool(r["suspect"]); row["o_ev"] = r.get("evidence", 0); row["o_z"] = max([t["z"] for t in r["traces"]] or [0])
        tb = tuple(int(v) for v in r["total_box"]); val = r.get("read")
        rc = Receipt(id="k" + k, dataset="cord", image_path=f, width=im.width, height=im.height, total_text=f"{int(val):,}" if val else "10,000", total_value=float(val or 10000), box=tb)
        rng = np.random.default_rng([0, 1, zlib.crc32(k.encode()), KIND_ORDER.index("forged")])
        fg, fb, _ = _variant(rc, im, "forged", rng, "blended")
        r2 = D.analyze(fg); row["forged"] = [round(c["p"], 3) for c in r2["cnn"]]; row["f_sus"] = bool(r2["suspect"]); row["f_ev"] = r2.get("evidence", 0); row["f_z"] = max([t["z"] for t in r2["traces"]] or [0])
        row["fbox"] = [int(v) for v in fb]; row["forged_boxes"] = [list(map(int, c["box"])) for c in r2["cnn"]]
    except Exception as e:
        row["err"] = repr(e)[:150]
    out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()

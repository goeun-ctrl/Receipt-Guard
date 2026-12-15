"""직접 촬영한 한글 영수증(demo/real_kr/)으로 판정을 돌린다. 사진은 개인정보가 있어 저장소 밖으로 내보내지 않는다.
python demo/run_real.py  →  demo/real_kr/results.csv"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import rg_demo as D

R = os.path.join(D.HERE, "real_kr")
SAMPLES = json.load(open(os.path.join(R, "samples.json"), encoding="utf-8"))
rows = []
for s in SAMPLES:
    s["image_path"] = os.path.join(R, "images", s["id"] + ".jpg")
    for kn, k in D.KINDS.items():
        for sn, sc in D.SCENARIOS.items():
            r = D.judge(s, k, sc)
            rows.append({"id": s["id"], "종류": k, "화질": sc, "읽은 값": r["read"], "기대": r["expected"], "점수": round(r["score"], 1),
                         "기준": round(r["theta"], 1), "확인요청": r["suspect"]})
df = pd.DataFrame(rows); df.to_csv(os.path.join(R, "results.csv"), index=False)
print(df[df["화질"] == "original"].to_string(index=False))
print(df.groupby(["화질", "종류"])["확인요청"].agg(["sum", "count"]).to_string())

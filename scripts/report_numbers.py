"""보고서에 들어가는 모든 수치를 results*/ 결과 파일에서 계산한다(손으로 넣은 숫자 없음).
사용: python scripts/report_numbers.py  → docs/report_numbers.json 저장 + 요약 출력
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src")]
from receiptguard.calibrate import apply_thresholds, fit_bin_thresholds  # noqa: E402

SC = ["original", "low_0.5", "low_0.25", "up_0.5_lanczos", "up_0.25_lanczos", "up_0.25_bicubic"]
M3 = ["mobilenetv3_large_100", "efficientnet_b0", "resnet50"]


def P(*a):
    return os.path.join(ROOT, *a)


def auc_ctrl(df, col="score"):
    c = df[df.kind.isin(["control", "forged"])]
    return float(roc_auc_score(c.label, c[col]))


def calibrated(val, test, col="score", fpr=0.05, feat="sharp_n", n_bins=3):
    """검증 분할 정상 점수로 구간 임계값을 정해 테스트에 한 번 적용. 시나리오별 (정상 %, 대조군 %, 위조 %)."""
    g = val[val.kind == "genuine"]
    cal = fit_bin_thresholds(np.log(g[feat] + 1e-6), g[col], n_bins=n_bins, fpr=fpr)
    fl = pd.Series(apply_thresholds(np.log(test[feat] + 1e-6), test[col], cal), index=test.index)
    out = {}
    for sc in SC:
        h = test.scenario == sc
        out[sc] = {k: float(fl[h & (test.kind == k)].mean()) for k in ("genuine", "control", "forged")}
    return out, cal


def main():
    N = {}
    res = pd.read_csv(P("results", "results.csv"))
    N["cnn_auc"] = {m: {sc: float(res[(res.model == m) & (res.scenario == sc)].auc.iloc[0]) for sc in SC}
                    for m in res.model.unique()}
    N["cnn_auc_ctrl_orig"] = {m: float(res[(res.model == m) & (res.scenario == "original")].auc_vs_control.iloc[0])
                              for m in res.model.unique()}
    N["cnn_auc_gen_orig"] = {m: float(res[(res.model == m) & (res.scenario == "original")].auc_vs_genuine.iloc[0])
                             for m in res.model.unique()}
    N["cnn_recall5"] = {m: float(res[(res.model == m) & (res.scenario == "original")].recall_at_fpr5.iloc[0])
                        for m in res.model.unique()}
    N["mobile"] = res[res.scenario == "original"].set_index("model")[
        ["size_mb", "params_m", "flops_g", "latency_ms_cpu", "onnx_latency_ms", "auc"]].to_dict("index")

    # 시드 3개 평균±표준편차
    orig = [res[res.model.isin(M3)]] + [pd.read_csv(P(f"results_orig_s{s}", "results.csv")) for s in (1, 2)]
    aug = [pd.read_csv(P("results_aug", "results.csv"))] + [pd.read_csv(P(f"results_aug_s{s}", "results.csv")) for s in (1, 2)]
    seeds = {}
    for arm, lst in (("orig", orig), ("aug", aug)):
        for col in ("auc", "auc_vs_control"):
            st = np.stack([d.pivot(index="model", columns="scenario", values=col).reindex(index=M3, columns=SC).values
                           for d in lst])
            seeds[f"{arm}_{col}"] = {"mean": st.mean(0).tolist(), "std": st.std(0, ddof=1).tolist()}
    N["seeds"] = seeds

    ocr = pd.read_csv(P("results", "ocr_results.csv"))
    N["ocr_fer_median"] = {ds: {sc: float(ocr[(ocr.dataset == ds) & (ocr.scenario == sc)].fer_median.iloc[0]) for sc in SC}
                           for ds in ("sroie", "cord", "korie")}
    N["ocr_n"] = {ds: int(ocr[ocr.dataset == ds].n.iloc[0]) for ds in ("sroie", "cord", "korie")}

    risk = pd.read_csv(P("results", "risk_results.csv"))
    x = risk[(risk.model == "mobilenetv3_large_100") & (risk.prevalence == 0.05)]
    N["risk_mobile_recall"] = {ds: {sc: float(x[(x.dataset == ds) & (x.scenario == sc)].recall.iloc[0]) for sc in SC}
                               for ds in ("sroie", "cord", "korie")}

    # 규칙 검사 단계별(원본, 테스트)
    s1 = pd.read_csv(P("results_rule_test", "rule_check.csv"))
    r = s1[(s1.dataset == "all") & (s1.scenario == "original")].iloc[0]
    st1 = dict(n=int(r.n_receipts), gen=float(r.fpr_genuine), forged=float(r.recall_exact), abstain=0.0,
               auc=float(r.auc_vs_control))

    def multi(path, tau=0.8):
        d = pd.read_csv(P(*path))
        r = d[(d.dataset == "all") & (d.scenario == "original") & (d.tau == tau)].iloc[0]
        return dict(n=int(r.n_receipts), gen=float(r.flag_genuine), forged=float(r.flag_forged),
                    abstain=float(r.abstain_genuine), auc=float(r.auc_vs_control))

    st2 = multi(("results_multi_test", "rule_multi.csv"))
    st3 = multi(("results_ft_test", "rule_multi.csv"))
    st4 = multi(("results_final", "rule_B.csv"))
    # 확률 기반(읽기 v1): 임계값은 검증 분할 정상 점수의 98분위수(오탐 2% 목표)
    vv = pd.read_csv(P("results_vfy2_val", "rule_verify_scores.csv"))
    th2 = float(np.quantile(vv[(vv.scenario == "original") & (vv.kind == "genuine")].score, 0.98))
    tv = pd.read_csv(P("results_final", "rule_verify_test_scores.csv"))
    o = tv[tv.scenario == "original"]
    st5 = dict(n=int((o.kind == "forged").sum()), gen=float((o[o.kind == "genuine"].score > th2).mean()),
               forged=float((o[o.kind == "forged"].score > th2).mean()), abstain=0.0, auc=auc_ctrl(o), theta=th2)
    # 읽기 v2 + 선명도 보정(오탐 목표 5%, 2%)
    v2v, v2t = pd.read_csv(P("results_final", "r2_val_scores.csv")), pd.read_csv(P("results_final", "r2_test_scores.csv"))
    cal5, c5 = calibrated(v2v, v2t, fpr=0.05)
    cal2, c2 = calibrated(v2v, v2t, fpr=0.02)
    st6 = dict(n=int((v2t[v2t.scenario == "original"].kind == "forged").sum()), gen=cal5["original"]["genuine"],
               forged=cal5["original"]["forged"], abstain=0.0, auc=auc_ctrl(v2t[v2t.scenario == "original"]))
    N["stages"] = {"1": st1, "2": st2, "3": st3, "4": st4, "5": st5, "6": st6}
    N["final_cal5"], N["final_cal2"] = cal5, cal2
    N["final_cal5_thetas"], N["final_cal5_edges"] = c5["thetas"], c5["edges"]
    N["final_auc_ctrl"] = {sc: auc_ctrl(v2t[v2t.scenario == sc]) for sc in SC}
    N["final_n"] = st6["n"]
    # 데이터셋별(원본, 5%)
    g = v2v[v2v.kind == "genuine"]
    cal = fit_bin_thresholds(np.log(g.sharp_n + 1e-6), g.score, n_bins=3, fpr=0.05)
    fl = pd.Series(apply_thresholds(np.log(v2t.sharp_n + 1e-6), v2t.score, cal), index=v2t.index)
    # 정밀도(발생률 5% 가정)와, 0.25배에서 시나리오별 이상적 임계값(테스트 정상 점수로 직접 정함)과의 비교
    prev = 0.05
    N["final_precision5"] = prev * cal5["original"]["forged"] / (prev * cal5["original"]["forged"] + (1 - prev) * cal5["original"]["genuine"])
    lo = v2t[v2t.scenario == "low_0.25"]
    gen_s, fo_s = lo[lo.kind == "genuine"].score.values, lo[lo.kind == "forged"].score.values
    N["ideal_low025"] = {str(f): float((fo_s > np.quantile(gen_s, 1 - f)).mean()) for f in (0.01, 0.02)}
    N["final_by_ds"] = {ds: {k: float(fl[(v2t.scenario == "original") & (v2t.dataset == ds) & (v2t.kind == k)].mean())
                             for k in ("genuine", "forged")} for ds in ("cord", "korie")}

    # 현실성 사다리
    oi = pd.read_csv(P("results_final", "oi_test_scores.csv"))
    d = {}
    for sc in ("original", "low_0.5", "low_0.25"):
        h = oi[(oi.scenario == sc)]
        ok = h[h.expected_ok]
        fo = h[h.kind == "forged"]
        d[sc] = dict(n=int(len(fo)), coverage=float(fo.expected_ok.mean()),
                     accuracy=float(fo.expected_match.sum() / max(fo.expected_ok.sum(), 1)),
                     auc_ocr=auc_ctrl(ok, "score_ocr"), auc_gt=auc_ctrl(ok, "score_gt"))
    N["items_ocr"] = d
    oiv = pd.read_csv(P("results_final", "oi_val_scores.csv"))
    oiv_ok = oiv[oiv.expected_ok]
    cal = fit_bin_thresholds(np.log(oiv_ok[oiv_ok.kind == "genuine"].sharp_n + 1e-6), oiv_ok[oiv_ok.kind == "genuine"].score_ocr,
                             n_bins=3, fpr=0.05)
    N["items_ocr_cal5"] = {}
    for sc in ("original", "low_0.5", "low_0.25"):
        ok = oi[(oi.scenario == sc) & oi.expected_ok]
        fl = pd.Series(apply_thresholds(np.log(ok.sharp_n + 1e-6), ok.score_ocr, cal), index=ok.index)
        N["items_ocr_cal5"][sc] = dict(gen=float(fl[ok.kind == "genuine"].mean()), forged=float(fl[ok.kind == "forged"].mean()))
    det = pd.read_csv(P("results_final", "det_test_scores.csv"))
    dd = {}
    for sc in ("original", "low_0.5", "low_0.25"):
        h = det[det.scenario == sc]
        fo = h[h.kind == "forged"]
        cov = h[h.score.notna()]
        dd[sc] = dict(n=int(len(fo)), cand_recall=float(fo.gt_in_cands.mean()), mean_cands=float(fo.n_cands.mean()),
                      auc=auc_ctrl(cov), pass_gen=float((h[h.kind == "genuine"].score <= 2).mean()),
                      pass_forged=float((h[h.kind == "forged"].score <= 2).mean()))
    for ds in ("cord", "korie"):
        h = det[(det.scenario == "original") & (det.dataset == ds)]
        dd[f"original_{ds}"] = dict(pass_gen=float((h[h.kind == "genuine"].score <= 2).mean()),
                                    pass_forged=float((h[h.kind == "forged"].score <= 2).mean()))
    N["detected"] = dd
    # 기각한 시도(검증 분할)
    cv = pd.read_csv(P("results_final", "cal_val_scores.csv"))
    ev = pd.read_csv(P("results_final", "ens_val_scores.csv"))
    v15 = pd.read_csv(P("results_final", "v15_val_scores.csv"))
    rej = {}
    for sc in ("original", "low_0.25"):
        rej[sc] = dict(
            single=auc_ctrl(cv[cv.scenario == sc]),
            ensemble=auc_ctrl(ev[ev.scenario == sc]),
            min_agg=auc_ctrl(cv[cv.scenario == sc], "score_min"),
            reader_v2=auc_ctrl(v2v[v2v.scenario == sc]),
            reads15=auc_ctrl(v15[v15.scenario == sc]))
    N["rejected"] = rej
    with open(P("docs", "report_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(N, f, ensure_ascii=False, indent=1, default=float)
    return N


if __name__ == "__main__":
    N = main()
    print(json.dumps({k: N[k] for k in ("stages", "final_cal5", "items_ocr", "detected", "rejected")}, ensure_ascii=False, indent=1)[:6000])

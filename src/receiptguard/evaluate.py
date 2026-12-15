"""모델 × 시나리오 평가 행렬, OCR 평가, 위험 환산, 그래프. 결과가 있으면 건너뛰어 이어서 실행한다."""
from __future__ import annotations

import json
import os
import zlib

import numpy as np
import pandas as pd

from .data import assign_splits, load_manifest
from .degrade import apply_scenario, scale_box
from sklearn.metrics import roc_auc_score

from .finance import financial_error_rate, monthly_underestimate, risk_at_prevalence
from .metrics import detection_metrics, threshold_at_fpr
from .ocr import read_total
from .patches import KIND_ORDER, _variant, crop_patch

CURRENCY = {"sroie": "RM", "cord": "Rp", "korie": "KRW"}  # 금액은 통화가 다르므로 절대 합산하지 않는다
_BENCH_COLS = ["params_m", "size_mb", "flops_g", "latency_ms_cpu", "peak_mem_mb", "onnx_latency_ms"]


def _auc(y, s) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) > 1 else float("nan")


def _test_receipts(manifest_path, split, seed):
    rs = load_manifest(manifest_path)
    sp = assign_splits(rs, seed=seed)
    return [r for r in rs if sp[r.id] == split]


def _score_scenario(receipts, scenario, seed, size, k, include_control, realism="blended"):
    """시나리오 한 개의 평가 항목(정상/대조군/위조 × 영수증)과 총액 주변 패치 k개를 만든다."""
    items = []
    for r in receipts:
        img = r.load_image()
        for kind in KIND_ORDER:
            if kind == "control" and not include_control:
                continue
            rng = np.random.default_rng([seed, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
            src, box, delta = _variant(r, img, kind, rng, realism)
            deg = apply_scenario(src, scenario)
            sbox = scale_box(box, scenario, img.size)
            prng = np.random.default_rng(0)
            patches = [crop_patch(deg, sbox, size, jitter=0 if j == 0 else size // 8, rng=prng) for j in range(k)]
            items.append({"receipt_id": r.id, "dataset": r.dataset, "kind": kind, "label": int(kind == "forged"),
                          "delta": delta, "patches": patches})
    return items


def _load_predictor(name, path, size, device="cpu"):
    """(예측 함수, 벤치마크 결과). 지연 측정은 항상 CPU에서 하고, 점수 계산만 device에서 한다."""
    from . import bench

    if name == "classical":
        from .train import load_classical

        det = load_classical(path)
        return det.predict_proba, bench.benchmark_classical(det, size)
    from .train import load_model, make_predict_fn

    model = load_model(name, path)
    bench_res = bench.benchmark_model(model, input_size=size)  # CPU 지연·크기 측정을 먼저
    return make_predict_fn(model.to(device), device=device), bench_res


def evaluate_models(manifest_path: str, weights: dict, scenarios: list, out_dir: str, split: str = "test",
                    seed: int = 0, include_control: bool = True, size: int = 224, k: int = 5,
                    realism: str = "blended", device: str | None = None) -> pd.DataFrame:
    """모델×시나리오를 평가한다. 같은 out_dir에서는 이미 끝난 칸을 건너뛴다(realism을 바꾸면 다른 out_dir 사용).
    device가 None이면 GPU가 있을 때 GPU로 점수를 계산한다(지연 측정은 항상 CPU)."""
    if device is None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    os.makedirs(out_dir, exist_ok=True)
    res_path, sc_path = os.path.join(out_dir, "results.csv"), os.path.join(out_dir, "scores.csv")
    results = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    scores = pd.read_csv(sc_path) if os.path.exists(sc_path) else pd.DataFrame()
    done = set(zip(results.get("model", []), results.get("scenario", [])))
    receipts, cache, loaded = None, {}, {}
    for scenario in scenarios:
        for name, path in weights.items():
            if (name, scenario) in done:
                continue
            if receipts is None:
                receipts = _test_receipts(manifest_path, split, seed)
            if scenario not in cache:
                cache[scenario] = _score_scenario(receipts, scenario, seed, size, k, include_control, realism)
            if name not in loaded:
                loaded[name] = _load_predictor(name, path, size, device)
            fn, bench_res = loaded[name]
            items = cache[scenario]
            s = np.array([float(np.max(fn(it["patches"]))) for it in items])
            y = np.array([it["label"] for it in items])
            kinds = np.array([it["kind"] for it in items])
            dsets = np.array([it["dataset"] for it in items])
            m = detection_metrics(y, s)
            gen, ctl = np.isin(kinds, ["genuine", "forged"]), np.isin(kinds, ["control", "forged"])
            row = {"model": name, "scenario": scenario, "realism": realism, "n_items": len(items), **m,
                   "auc_vs_genuine": _auc(y[gen], s[gen]),
                   "auc_vs_control": _auc(y[ctl], s[ctl]) if (kinds == "control").any() else float("nan"),
                   **{f"auc_{d}": _auc(y[dsets == d], s[dsets == d]) for d in sorted(set(dsets))},
                   **{c: bench_res.get(c) for c in _BENCH_COLS}}
            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
            scores = pd.concat([scores, pd.DataFrame({
                "model": name, "scenario": scenario, "receipt_id": [it["receipt_id"] for it in items],
                "dataset": [it["dataset"] for it in items], "kind": [it["kind"] for it in items], "label": y,
                "delta": [it["delta"] for it in items], "score": s})], ignore_index=True)
            results.to_csv(res_path, index=False)  # 한 칸씩 저장해 중간에 끊겨도 이어서 가능
            scores.to_csv(sc_path, index=False)
    return results


def evaluate_ocr(manifest_path: str, scenarios: list, out_dir: str, engine: str = "easyocr",
                 split: str = "test", seed: int = 0, limit: int | None = None) -> pd.DataFrame:
    """시나리오 × 데이터셋(통화)별 OCR 총액 오차. 통화가 다른 금액은 합산하지 않는다."""
    os.makedirs(out_dir, exist_ok=True)
    receipts = _test_receipts(manifest_path, split, seed)[:limit]
    rows = []
    for scenario in scenarios:
        per: dict = {}
        for r in receipts:
            img = r.load_image()
            deg = apply_scenario(img, scenario)
            v, _ = read_total(deg, scale_box(r.box, scenario, img.size), engine)
            per.setdefault(r.dataset, []).append((r.total_value, v))
        for ds, pairs in sorted(per.items()):
            valid = [(t, p) for t, p in pairs if t > 0]
            if not valid:
                continue
            fer = [financial_error_rate(p, t) for t, p in valid]
            mo = monthly_underestimate([t for t, _ in valid], [p for _, p in valid], seed=seed)
            rows.append({"scenario": scenario, "dataset": ds, "currency": CURRENCY.get(ds, ds), "engine": engine,
                         "n": len(valid), "fer_mean": float(np.mean(fer)), "fer_median": float(np.median(fer)),
                         "read_fail_rate": float(np.mean([p is None for _, p in valid])),
                         "monthly_mean": mo["mean"], "monthly_ci_low": mo["ci_low"],
                         "monthly_ci_high": mo["ci_high"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "ocr_results.csv"), index=False)
    return df


def _scores(scores_path: str) -> pd.DataFrame:
    sc = pd.read_csv(scores_path)
    if "dataset" not in sc.columns:
        sc["dataset"] = sc["receipt_id"].str.split("_").str[0]
    return sc


def evaluate_risk(scores_path: str, prevalences=(0.01, 0.05, 0.10), review_cost: float = 1.0) -> pd.DataFrame:
    """임계값은 모델별로 '원본' 시나리오의 FPR 5%로 한 번 정해 모든 시나리오에 그대로 적용한다(thresholds.json 저장).
    금액은 데이터셋(통화)별로 따로 계산한다."""
    sc = _scores(scores_path)
    out_dir = os.path.dirname(os.path.abspath(scores_path))
    rows, thresholds = [], {}
    for model, g in sc.groupby("model"):
        base = g[g["scenario"] == "original"]
        thr = threshold_at_fpr(base["label"], base["score"]) if len(base) else float("nan")
        thresholds[model] = float(thr) if np.isfinite(thr) else 0.5
        for scenario, h in g.groupby("scenario", sort=False):
            t = thr if np.isfinite(thr) else threshold_at_fpr(h["label"], h["score"])
            for ds, hd in h.groupby("dataset"):
                for p in prevalences:
                    rows.append({"model": model, "scenario": scenario, "dataset": ds,
                                 "currency": CURRENCY.get(ds, ds), "prevalence": p, "threshold": t,
                                 **risk_at_prevalence(hd["label"], hd["score"], hd["delta"], t, p, review_cost)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "risk_results.csv"), index=False)
    with open(os.path.join(out_dir, "thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(thresholds, f, ensure_ascii=False, indent=1)
    return df


def evaluate_operating_points(scores_path: str, fprs=(0.01, 0.02, 0.05, 0.10, 0.20)) -> pd.DataFrame:
    """민감도를 올리면(허용 오탐률을 키우면) 재현율과 검토 부담이 어떻게 변하는지. 임계값은 '원본'에서 정해 고정한다."""
    sc = _scores(scores_path)
    rows = []
    for model, g in sc.groupby("model"):
        base = g[g["scenario"] == "original"]
        if not len(base):
            continue
        for f in fprs:
            thr = threshold_at_fpr(base["label"], base["score"], f)
            for scenario, h in g.groupby("scenario", sort=False):
                pos, neg = h[h["label"] == 1]["score"], h[h["label"] == 0]["score"]
                fpr = float((neg >= thr).mean()) if len(neg) else float("nan")
                rows.append({"model": model, "scenario": scenario, "target_fpr": f, "threshold": float(thr),
                             "recall": float((pos >= thr).mean()) if len(pos) else float("nan"),
                             "fpr": fpr, "flagged_genuine_per_1000": 1000 * fpr})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(scores_path)), "operating_points.csv"), index=False)
    return df


def make_figures(out_dir: str) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    paths = []

    def save(fig, name):
        p = os.path.join(fig_dir, name)
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    rp = os.path.join(out_dir, "results.csv")
    if os.path.exists(rp):
        df = pd.read_csv(rp)
        piv = df.pivot(index="scenario", columns="model", values="auc").reindex(
            [s for s in df["scenario"].unique()])
        fig, ax = plt.subplots(figsize=(8, 4))
        piv.plot.bar(ax=ax)
        ax.set_ylabel("AUC")
        ax.set_ylim(0, 1.05)
        ax.set_title("Detection AUC by scenario")
        save(fig, "auc_by_scenario.png")
        orig = df[df["scenario"] == df["scenario"].iloc[0]].dropna(subset=["latency_ms_cpu"])
        if len(orig):
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(orig["latency_ms_cpu"], orig["auc"])
            for _, r in orig.iterrows():
                ax.annotate(r["model"], (r["latency_ms_cpu"], r["auc"]), fontsize=8)
            ax.set_xlabel("CPU latency per patch (ms)")
            ax.set_ylabel("AUC")
            ax.set_title("Accuracy vs CPU latency")
            save(fig, "accuracy_vs_latency.png")
    op = os.path.join(out_dir, "ocr_results.csv")
    if os.path.exists(op):
        o = pd.read_csv(op)
        piv = o.pivot(index="scenario", columns="dataset", values="fer_median").reindex(list(o["scenario"].unique()))
        fig, ax = plt.subplots(figsize=(7, 4))
        piv.plot.bar(ax=ax)
        ax.set_ylabel("Financial Error Rate (median)")
        ax.set_title("OCR financial error by scenario (per dataset)")
        save(fig, "fer_by_scenario.png")
    kp = os.path.join(out_dir, "risk_results.csv")
    if os.path.exists(kp):
        k = pd.read_csv(kp)
        k = k[k["scenario"] == k["scenario"].iloc[0]]
        for ds, kd in k.groupby("dataset"):
            fig, ax = plt.subplots(figsize=(7, 4))
            for m, g in kd.groupby("model"):
                ax.plot(g["prevalence"] * 100, g["missed_amount"], marker="o", label=m)
            ax.set_xlabel("Assumed forgery prevalence (%)")
            ax.set_ylabel(f"Missed forged amount per 1000 receipts ({kd['currency'].iloc[0]})")
            ax.set_title(f"{ds}: missed forged amount (currency is never mixed)")
            ax.legend()
            save(fig, f"missed_amount_by_prevalence_{ds}.png")
    return paths

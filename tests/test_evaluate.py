import json
import os
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from receiptguard.data import Receipt
from receiptguard.evaluate import (evaluate_models, evaluate_ocr, evaluate_operating_points,
                                   evaluate_risk, make_figures)
from receiptguard.train import train_classical


def make_manifest(tmp_path, n=20, datasets=("sroie",)):
    rs = []
    for i in range(n):
        ds = datasets[i % len(datasets)]
        img = Image.new("RGB", (300, 400), (245, 245, 240))
        d = ImageDraw.Draw(img)
        d.text((20, 20), f"SHOP {i}", fill=(20, 20, 20))
        txt = f"{10 + i}.50"
        box = (180, 300, 260, 324)
        d.text((box[0] + 2, box[1] + 4), txt, fill=(20, 20, 20))
        p = tmp_path / f"r{i}.png"
        img.save(p)
        rs.append(Receipt(f"{ds}_train_{i}", ds, str(p), 300, 400, txt, float(txt), box, []))
    m = tmp_path / "receipts.jsonl"
    with open(m, "w", encoding="utf-8") as f:
        for r in rs:
            d = asdict(r)
            d["box"] = list(r.box)
            f.write(json.dumps(d) + "\n")
    return str(m)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ev")
    man = make_manifest(tmp)
    from receiptguard.data import assign_splits, load_manifest

    rs = load_manifest(man)
    sp = assign_splits(rs, seed=0)
    w = train_classical(rs, {i for i, s in sp.items() if s == "train"}, str(tmp / "classical.pkl"), size=64)
    out = tmp / "out"
    df = evaluate_models(man, {"classical": w}, ["original", "low_0.25"], str(out), size=64, k=2)
    return man, out, df


def test_evaluate_models_writes_results_and_scores(run):
    man, out, df = run
    assert (out / "results.csv").exists() and (out / "scores.csv").exists()
    assert len(df) == 2 and set(df["scenario"]) == {"original", "low_0.25"}
    for c in ("model", "auc", "pr_auc", "f1", "recall_at_fpr5", "size_mb", "latency_ms_cpu",
              "auc_vs_genuine", "auc_vs_control", "auc_sroie", "realism"):
        assert c in df.columns
    assert set(df["realism"]) == {"blended"}
    sc = pd.read_csv(out / "scores.csv")
    assert set(sc["kind"]) == {"genuine", "control", "forged"} and set(sc["dataset"]) == {"sroie"}


def test_evaluate_models_resumes_without_recomputing(run, monkeypatch):
    man, out, df = run
    import receiptguard.evaluate as ev

    def boom(*a, **k):
        raise AssertionError("재계산하면 안 됨")

    monkeypatch.setattr(ev, "_score_scenario", boom)
    again = evaluate_models(man, {"classical": os.path.join(os.path.dirname(man), "classical.pkl")},
                            ["original", "low_0.25"], str(out), size=64, k=2)
    assert len(again) == 2


def test_evaluate_risk_scales_with_prevalence(run):
    man, out, df = run
    r = evaluate_risk(str(out / "scores.csv"), prevalences=(0.01, 0.05))
    assert set(r["prevalence"]) == {0.01, 0.05}
    assert {"model", "scenario", "dataset", "currency", "missed_amount", "false_alarms",
            "review_cost_total"} <= set(r.columns)
    assert (out / "risk_results.csv").exists()
    thr = json.loads((out / "thresholds.json").read_text(encoding="utf-8"))
    assert "classical" in thr and isinstance(thr["classical"], float)


def test_evaluate_operating_points_has_one_threshold_per_model(run):
    man, out, df = run
    op = evaluate_operating_points(str(out / "scores.csv"), fprs=(0.05, 0.2))
    assert {"model", "scenario", "target_fpr", "threshold", "recall", "fpr"} <= set(op.columns)
    for m, g in op.groupby(["model", "target_fpr"]):
        assert g["threshold"].nunique() == 1  # 모든 시나리오에 같은 임계값
    assert (out / "operating_points.csv").exists()


def test_money_is_never_mixed_across_datasets(tmp_path):
    man = make_manifest(tmp_path, n=30, datasets=("sroie", "cord"))
    from receiptguard.data import assign_splits, load_manifest

    rs = load_manifest(man)
    sp = assign_splits(rs, seed=0)
    w = train_classical(rs, {i for i, s in sp.items() if s == "train"}, str(tmp_path / "c.pkl"), size=64)
    out = tmp_path / "o"
    evaluate_models(man, {"classical": w}, ["original"], str(out), size=64, k=2)
    r = evaluate_risk(str(out / "scores.csv"), prevalences=(0.05,))
    assert set(r["dataset"]) == {"sroie", "cord"}
    assert dict(zip(r["dataset"], r["currency"])) == {"sroie": "RM", "cord": "Rp"}
    res = pd.read_csv(out / "results.csv")
    assert "auc_sroie" in res.columns and "auc_cord" in res.columns


def test_evaluate_models_records_realism(tmp_path):
    man = make_manifest(tmp_path)
    from receiptguard.data import assign_splits, load_manifest

    rs = load_manifest(man)
    sp = assign_splits(rs, seed=0)
    w = train_classical(rs, {i for i, s in sp.items() if s == "train"}, str(tmp_path / "c.pkl"), size=64)
    df = evaluate_models(man, {"classical": w}, ["original"], str(tmp_path / "o"), size=64, k=2,
                         realism="naive")
    assert set(df["realism"]) == {"naive"}


def test_evaluate_ocr_with_fake_reader(run, monkeypatch):
    man, out, df = run
    import receiptguard.evaluate as ev

    monkeypatch.setattr(ev, "read_total", lambda img, box, engine="easyocr": (None, "") if False else (9.0, "x"))
    r = evaluate_ocr(man, ["original", "low_0.25"], str(out), engine="fake")
    assert set(r["scenario"]) == {"original", "low_0.25"}
    assert {"fer_mean", "read_fail_rate", "monthly_mean", "monthly_ci_low", "monthly_ci_high",
            "dataset", "currency"} <= set(r.columns)
    assert set(r["currency"]) == {"RM"}
    assert (out / "ocr_results.csv").exists()


def test_make_figures_creates_pngs(run):
    man, out, df = run
    paths = make_figures(str(out))
    assert len(paths) >= 1 and all(p.endswith(".png") and os.path.exists(p) for p in paths)


def test_evaluate_models_passes_device_to_predictor_loader(tmp_path, monkeypatch):
    """서버에서는 점수 계산을 GPU로 해야 한다(CPU로는 한 칸에 수십 분). 지연 측정은 그대로 CPU."""
    import receiptguard.evaluate as ev

    seen = []

    def fake_loader(name, path, size, device="cpu"):
        seen.append(device)
        return (lambda patches: np.full(len(patches), 0.5)), {c: 0.0 for c in ev._BENCH_COLS}

    monkeypatch.setattr(ev, "_load_predictor", fake_loader)
    man = make_manifest(tmp_path)
    evaluate_models(man, {"m": "x"}, ["original"], str(tmp_path / "o"), size=64, k=2, device="cuda")
    assert seen == ["cuda"]


def test_load_predictor_accepts_device_cpu(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    import torch

    from receiptguard.evaluate import _load_predictor
    from receiptguard.models import build_model

    p = str(tmp_path / "mobilenetv3_large_100.pt")
    torch.save(build_model("mobilenetv3_large_100", pretrained=False).state_dict(), p)
    fn, bench = _load_predictor("mobilenetv3_large_100", p, 64, device="cpu")
    assert len(fn([Image.new("RGB", (64, 64))] * 3)) == 3 and "size_mb" in bench

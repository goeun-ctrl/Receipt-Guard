import math

import numpy as np
import pytest

from receiptguard.metrics import detection_metrics, threshold_at_fpr


def test_metrics_perfect_and_random():
    y = np.array([0] * 50 + [1] * 50)
    perfect = detection_metrics(y, np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)])
    assert perfect["auc"] == 1.0 and perfect["recall_at_fpr5"] == 1.0
    same = detection_metrics(y, np.full(100, 0.5))
    assert same["auc"] == 0.5


def test_threshold_at_fpr_respects_limit():
    rng = np.random.default_rng(0)
    neg = rng.normal(0, 1, 1000)
    pos = rng.normal(2, 1, 300)
    y = np.r_[np.zeros(1000), np.ones(300)]
    s = np.r_[neg, pos]
    thr = threshold_at_fpr(y, s, 0.05)
    assert (neg >= thr).mean() <= 0.05
    assert (neg >= thr).mean() > 0.03  # 한도에 가깝게 잡는다


def test_metrics_single_class_returns_nan_not_crash():
    m = detection_metrics(np.zeros(10), np.linspace(0, 1, 10))
    assert math.isnan(m["auc"]) and math.isnan(m["pr_auc"])


def test_metrics_given_threshold_changes_f1_only():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.6, 0.4, 0.7, 0.9])
    a = detection_metrics(y, s, threshold=0.5)
    b = detection_metrics(y, s, threshold=0.8)
    assert a["auc"] == b["auc"] and a["f1"] != b["f1"] and a["threshold"] == 0.5


def test_benchmark_model_keys():
    torch = pytest.importorskip("torch")
    from receiptguard.bench import benchmark_model

    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1),
                              torch.nn.Flatten(), torch.nn.Linear(4, 1))
    r = benchmark_model(net, input_size=32, runs=3)
    for k in ("params_m", "size_mb", "flops_g", "latency_ms_cpu", "peak_mem_mb", "onnx_latency_ms"):
        assert k in r
    assert r["params_m"] > 0 and r["latency_ms_cpu"] > 0 and r["size_mb"] > 0


def test_pr_auc_and_f1_are_balanced_to_fifty_fifty():
    rng = np.random.default_rng(0)
    pos = rng.normal(1.0, 1.0, 100)
    neg = rng.normal(0.0, 1.0, 100)
    y1 = np.r_[np.ones(100), np.zeros(100)]
    s1 = np.r_[pos, neg]
    y3 = np.r_[np.ones(100), np.zeros(300)]
    s3 = np.r_[pos, neg, neg, neg]  # 음성이 3배(1:3)지만 분포는 같다
    a = detection_metrics(y1, s1, threshold=0.5)
    b = detection_metrics(y3, s3, threshold=0.5)
    assert a["pr_auc"] == pytest.approx(b["pr_auc"], abs=1e-9)
    assert a["f1"] == pytest.approx(b["f1"], abs=1e-9)
    assert a["auc"] == pytest.approx(b["auc"], abs=1e-9)

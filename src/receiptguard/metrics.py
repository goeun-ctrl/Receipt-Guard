"""탐지 지표. 한 클래스뿐이면 NaN을 돌려주고 예외를 내지 않는다. PR-AUC와 F1은 50:50 가중치로 계산한다."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def threshold_at_fpr(y_true, y_score, fpr: float = 0.05) -> float:
    """정상(0)의 오탐 비율이 fpr 이하인 가장 낮은 임계값(점수 >= 임계값이면 위조로 본다)."""
    y, s = np.asarray(y_true), np.asarray(y_score, dtype=float)
    if len(set(y.tolist())) < 2:
        return float("nan")
    f, _, thr = roc_curve(y, s)
    idx = int(np.max(np.where(f <= fpr)[0]))
    t = float(thr[idx])
    return t if np.isfinite(t) else float(s.max()) + 1e-9


def detection_metrics(y_true, y_score, threshold: float | None = None) -> dict:
    y, s = np.asarray(y_true), np.asarray(y_score, dtype=float)
    nan = float("nan")
    if len(set(y.tolist())) < 2:
        return {"auc": nan, "pr_auc": nan, "f1": nan, "recall_at_fpr5": nan,
                "threshold": threshold if threshold is not None else nan}
    t5 = threshold_at_fpr(y, s, 0.05)
    thr = t5 if threshold is None else threshold
    pos = y == 1
    w = np.where(pos, 0.5 / pos.sum(), 0.5 / (~pos).sum())  # 정상:위조를 50:50으로 맞춘 가중치(설계서 §11)
    return {
        "auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s, sample_weight=w)),
        "f1": float(f1_score(y, (s >= thr).astype(int), sample_weight=w, zero_division=0)),
        "recall_at_fpr5": float((s[pos] >= t5).mean()),
        "threshold": float(thr),
    }

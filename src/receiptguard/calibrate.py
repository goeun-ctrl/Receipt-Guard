"""해상도(품질) 구간별 판정 임계값. 정상 영수증의 점수는 해상도가 낮을수록 같이 커지므로, 원본에서 정한 임계값 하나를
그대로 쓰면 저해상도에서 오탐이 늘어난다. 품질 지표(상자 높이, 선명도)의 구간마다 정상 점수의 분위수로 임계값을 따로 정한다."""
from __future__ import annotations

import numpy as np


def fit_bin_thresholds(feature, score, n_bins: int = 4, fpr: float = 0.02) -> dict:
    """정상 영수증의 (품질 지표, 점수)로 구간 경계(edges)와 구간별 임계값(thetas)을 정한다.
    구간은 지표의 분위수로 n_bins개, 각 구간의 임계값은 그 구간 정상 점수의 (1 - fpr) 분위수."""
    f, s = np.asarray(feature, dtype=float), np.asarray(score, dtype=float)
    edges = np.quantile(f, np.linspace(0, 1, n_bins + 1)[1:-1])
    bins = np.digitize(f, edges)
    thetas = [float(np.quantile(s[bins == b], 1 - fpr)) if (bins == b).any() else float("inf") for b in range(n_bins)]
    return {"edges": [float(e) for e in edges], "thetas": thetas, "fpr": fpr}


def apply_thresholds(feature, score, cal: dict):
    """각 항목의 구간 임계값을 넘으면 True(위조 의심)."""
    f, s = np.asarray(feature, dtype=float), np.asarray(score, dtype=float)
    bins = np.digitize(f, cal["edges"])
    return s > np.asarray(cal["thetas"])[bins]

"""재무 지표: OCR 오차율, 월 소비 시뮬레이션, 놓친 위조 금액, 발생률 가정별 위험."""
from __future__ import annotations

import numpy as np


def financial_error_rate(pred: float | None, true: float) -> float:
    """|예측−실제|/실제. 숫자를 못 읽었으면(None) 총액 0원으로 보아 1.0."""
    if true <= 0:
        raise ValueError("true total must be positive")
    if pred is None:
        return 1.0
    return abs(pred - true) / true


def monthly_underestimate(true_totals, pred_totals, n: int = 30, trials: int = 1000,
                          seed: int = 0) -> dict:
    """영수증 n장을 한 달 소비로 보고 반복 표본추출. (예측합−실제합)/실제합, 음수가 과소평가."""
    t = np.asarray(true_totals, dtype=float)
    p = np.asarray([0.0 if v is None else v for v in pred_totals], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(t), size=(trials, n))
    rate = (p[idx].sum(axis=1) - t[idx].sum(axis=1)) / t[idx].sum(axis=1)
    lo, hi = np.percentile(rate, [2.5, 97.5])
    return {"mean": float(rate.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def missed_forgery_amount(is_forged, flagged, amount_delta) -> float:
    """탐지하지 못한 위조본의 |위조 총액 − 원래 총액| 합."""
    f, g, d = (np.asarray(x) for x in (is_forged, flagged, amount_delta))
    return float(np.abs(d[(f == 1) & (g == 0)]).sum())


def risk_at_prevalence(y_true, y_score, amount_delta, threshold: float, prevalence: float,
                       review_cost: float = 1.0, n_receipts: int = 1000) -> dict:
    """위조 발생률을 가정했을 때 n_receipts장당 놓친 금액, 오탐 건수, 검토 비용(모두 기대값)."""
    y, s, d = np.asarray(y_true), np.asarray(y_score, dtype=float), np.abs(np.asarray(amount_delta, float))
    forged, genuine = y == 1, y == 0
    n_forged = n_receipts * prevalence
    n_genuine = n_receipts - n_forged
    missed_each = float((d[forged] * (s[forged] < threshold)).mean()) if forged.any() else float("nan")
    fpr = float((s[genuine] >= threshold).mean()) if genuine.any() else float("nan")
    recall = float((s[forged] >= threshold).mean()) if forged.any() else float("nan")
    false_alarms = n_genuine * fpr
    return {"missed_amount": n_forged * missed_each, "false_alarms": false_alarms,
            "review_cost_total": false_alarms * review_cost, "recall": recall, "fpr": fpr}

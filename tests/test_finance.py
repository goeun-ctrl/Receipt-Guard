import numpy as np
import pytest

from receiptguard.finance import (financial_error_rate, missed_forgery_amount, monthly_underestimate,
                                  risk_at_prevalence)


def test_financial_error_rate():
    assert financial_error_rate(18900, 48900) == pytest.approx(30000 / 48900)
    assert financial_error_rate(None, 100) == 1.0
    assert financial_error_rate(100, 100) == 0.0


def test_financial_error_rate_rejects_nonpositive_true():
    with pytest.raises(ValueError):
        financial_error_rate(10, 0)


def test_monthly_underestimate_detects_bias():
    rng = np.random.default_rng(0)
    true = rng.uniform(5000, 80000, 300)
    r = monthly_underestimate(true, true * 0.87, n=30, trials=500, seed=1)
    assert r["mean"] == pytest.approx(-0.13, abs=1e-6)
    assert r["ci_low"] <= r["mean"] <= r["ci_high"]


def test_monthly_underestimate_handles_none_as_zero():
    true = [100.0, 200.0, 300.0, 400.0]
    pred = [100.0, None, 300.0, None]
    r = monthly_underestimate(true, pred, n=4, trials=200, seed=0)
    assert -1.0 <= r["mean"] < 0


def test_missed_forgery_amount():
    is_forged = np.array([1, 1, 1, 0])
    flagged = np.array([0, 1, 0, 1])
    delta = np.array([-30000.0, 500.0, 2000.0, 0.0])
    assert missed_forgery_amount(is_forged, flagged, delta) == 32000.0


def test_risk_at_prevalence_scales_with_prevalence():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(500)]
    s = np.r_[rng.uniform(0, 0.6, 500), rng.uniform(0.3, 1, 500)]
    d = np.r_[np.zeros(500), rng.uniform(1000, 9000, 500)]
    a = risk_at_prevalence(y, s, d, threshold=0.5, prevalence=0.01)
    b = risk_at_prevalence(y, s, d, threshold=0.5, prevalence=0.05)
    assert b["missed_amount"] == pytest.approx(5 * a["missed_amount"])
    assert b["false_alarms"] < a["false_alarms"]  # 발생률이 높으면 정상 건수가 줄어든다
    assert a["review_cost_total"] == pytest.approx(a["false_alarms"] * 1.0)

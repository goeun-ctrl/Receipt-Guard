import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw, ImageFilter


def test_sharpness_is_higher_for_sharp_than_blurred_crop():
    from receiptguard.verify import sharpness

    img = Image.new("L", (120, 40), 255)
    ImageDraw.Draw(img).text((10, 10), "36,000", fill=0)
    assert sharpness(img) > 3 * sharpness(img.filter(ImageFilter.GaussianBlur(2)))
    assert sharpness(Image.new("L", (50, 20), 128)) == 0.0


def _synthetic(n=400, seed=0):
    """해상도(feature)가 낮을수록 정상 점수가 커지는 자료."""
    rng = np.random.default_rng(seed)
    feat = rng.uniform(5, 60, n)
    score = rng.gamma(1.5, 1.0 + 40.0 / feat)
    return pd.DataFrame({"feat": feat, "score": score})


def test_fit_bin_thresholds_gives_larger_thresholds_for_low_quality_bins():
    from receiptguard.calibrate import fit_bin_thresholds

    df = _synthetic()
    cal = fit_bin_thresholds(df.feat, df.score, n_bins=4, fpr=0.05)
    assert len(cal["thetas"]) == 4 and len(cal["edges"]) == 3
    assert cal["thetas"][0] > cal["thetas"][-1]  # 가장 낮은 품질 구간의 임계값이 더 크다


def test_apply_thresholds_flags_about_target_fraction_in_each_bin():
    from receiptguard.calibrate import apply_thresholds, fit_bin_thresholds

    df = _synthetic(4000)
    cal = fit_bin_thresholds(df.feat, df.score, n_bins=4, fpr=0.05)
    flagged = apply_thresholds(df.feat, df.score, cal)
    bins = np.digitize(df.feat, cal["edges"])
    for b in range(4):
        assert 0.02 < flagged[bins == b].mean() < 0.09  # 구간마다 목표(5%) 근처


def test_apply_thresholds_beats_single_threshold_on_low_quality_false_alarms():
    from receiptguard.calibrate import apply_thresholds, fit_bin_thresholds

    df = _synthetic(4000)
    single = np.quantile(df.score, 0.95)
    low = df.feat < 15
    cal = fit_bin_thresholds(df.feat, df.score, n_bins=4, fpr=0.05)
    assert apply_thresholds(df.feat, df.score, cal)[low].mean() < (df.score > single)[low].mean()


def test_sharpness_normalized_is_monotone_in_effective_resolution():
    from receiptguard.verify import sharpness_normalized

    img = Image.new("L", (360, 120), 255)
    d = ImageDraw.Draw(img)
    d.text((20, 30), "1,591,600", fill=0, font_size=60) if hasattr(d, "textlength") else d.text((20, 30), "1,591,600", fill=0)
    full = sharpness_normalized(img)
    down2 = img.resize((180, 60), Image.LANCZOS)
    down4 = img.resize((90, 30), Image.LANCZOS)
    up4 = down4.resize((360, 120), Image.LANCZOS)  # 0.25배 후 업스케일: 크기는 같지만 정보는 줄었다
    # 크롭 크기와 상관없이 실효 해상도가 낮을수록 작다
    assert full > sharpness_normalized(down2) > sharpness_normalized(down4)
    assert sharpness_normalized(up4) < 0.5 * full
    assert abs(sharpness_normalized(up4) - sharpness_normalized(down4)) < 0.5 * full  # 업스케일한 것은 축소본과 비슷한 수준

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw

from receiptguard.degrade import SCENARIOS, apply_scenario, scale_box


def sample(size=(400, 600)):
    img = Image.new("RGB", size, (240, 240, 235))
    d = ImageDraw.Draw(img)
    for i in range(20):
        d.text((20, 20 + 25 * i), f"ITEM {i} 12.34 TOTAL", fill=(10, 10, 10))
    return img


def test_original_returns_equal_image():
    img = sample()
    assert ImageChops.difference(apply_scenario(img, "original"), img).getbbox() is None


def test_low_scenarios_shrink_size():
    img = sample()
    out = apply_scenario(img, "low_0.25")
    assert abs(out.width - img.width / 4) <= 1 and abs(out.height - img.height / 4) <= 1


def test_up_scenarios_restore_size_but_lose_detail():
    img = sample()
    for sc in ("up_0.5_lanczos", "up_0.25_lanczos", "up_0.25_bicubic"):
        out = apply_scenario(img, sc)
        assert out.size == img.size
        diff = np.abs(np.asarray(out, dtype=float) - np.asarray(img, dtype=float)).mean()
        assert diff > 0


def test_scale_box_stays_inside_and_nonempty():
    img = sample()
    out = apply_scenario(img, "low_0.25")
    x0, y0, x1, y1 = scale_box((10, 10, 14, 13), "low_0.25", img.size)
    assert x1 - x0 >= 1 and y1 - y0 >= 1
    assert 0 <= x0 < x1 <= out.width and 0 <= y0 < y1 <= out.height


def test_scale_box_unchanged_for_original_and_up():
    for sc in ("original", "up_0.25_lanczos"):
        assert scale_box((10, 20, 30, 40), sc, (400, 600)) == (10, 20, 30, 40)


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_apply_scenario_accepts_gray_rgba(mode):
    out = apply_scenario(sample().convert(mode), "low_0.5")
    assert out.mode == "RGB"


def test_apply_scenario_tiny_image_does_not_crash():
    out = apply_scenario(Image.new("RGB", (3, 3), (255, 255, 255)), "low_0.25")
    assert out.width >= 1 and out.height >= 1


def test_unknown_scenario_raises_valueerror():
    with pytest.raises(ValueError):
        apply_scenario(sample(), "banana")


def test_scenarios_constant_lists_core_scenarios():
    assert SCENARIOS[0] == "original" and "low_0.25" in SCENARIOS and "up_0.25_lanczos" in SCENARIOS

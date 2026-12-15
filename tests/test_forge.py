import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFont

from receiptguard.data import parse_amount
from receiptguard.forge import forge_total, mutate_amount, rerender_total

TEXTS = ["1,591,600", "60.30", "RM 9.00", "Rp1.500"]
KINDS = ["digit_swap", "digit_insert", "digit_delete", "inflate"]


def make_receipt(text="60.30", size=(300, 200), box=(150, 120, 230, 144)):
    img = Image.new("RGB", size, (245, 245, 240))
    d = ImageDraw.Draw(img)
    d.text((20, 20), "SHOP NAME", fill=(20, 20, 20))
    d.text((box[0] + 2, box[1] + 4), text, fill=(20, 20, 20))
    return img, box


def inside(img_a, img_b, box):
    diff = ImageChops.difference(img_a.convert("RGB"), img_b.convert("RGB"))
    mask = Image.new("L", diff.size, 255)
    ImageDraw.Draw(mask).rectangle(box, fill=0)
    outside = ImageChops.multiply(diff.convert("L"), mask)
    return outside.getbbox(), diff.crop(box).getbbox()


@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize("kind", KINDS)
def test_mutate_amount_changes_value_and_keeps_format(text, kind):
    rng = np.random.default_rng(0)
    for _ in range(20):
        new = mutate_amount(text, kind, rng)
        assert parse_amount(new) != parse_amount(text)
        first_digit = next(i for i, c in enumerate(text) if c.isdigit())
        assert new.startswith(text[:first_digit])
        if text == "1,591,600" and kind == "digit_swap":
            assert [i for i, c in enumerate(new) if c == ","] == [1, 5]
        if text == "60.30" and kind == "digit_swap":
            assert new[2] == "." and len(new) == 5


@pytest.mark.parametrize("realism", ["naive", "blended"])
def test_forge_changes_only_inside_box(realism):
    img, box = make_receipt()
    res = forge_total(img, box, "60.30", "digit_swap", realism, np.random.default_rng(1))
    out_bbox, in_bbox = inside(img, res.image, box)
    assert out_bbox is None
    assert in_bbox is not None
    assert res.box == box and res.old_text == "60.30" and res.new_text != "60.30"


def test_forge_is_deterministic_for_same_seed():
    img, box = make_receipt()
    a = forge_total(img, box, "60.30", "inflate", "blended", np.random.default_rng(5))
    b = forge_total(img, box, "60.30", "inflate", "blended", np.random.default_rng(5))
    assert a.new_text == b.new_text
    assert ImageChops.difference(a.image, b.image).getbbox() is None


def test_rerender_keeps_text_but_touches_pixels_in_box():
    img, box = make_receipt()
    res = rerender_total(img, box, "60.30", "blended", np.random.default_rng(2))
    out_bbox, in_bbox = inside(img, res.image, box)
    assert res.new_text == res.old_text == "60.30"
    assert out_bbox is None
    assert in_bbox is not None


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
@pytest.mark.parametrize("box", [(0, 0, 40, 20), (260, 180, 300, 200)])
def test_forge_handles_modes_and_edge_boxes(mode, box):
    img, _ = make_receipt()
    img = img.convert(mode)
    res = forge_total(img, box, "60.30", "digit_swap", "naive", np.random.default_rng(0))
    assert res.image.mode == "RGB" and res.image.size == img.size


def test_forge_handles_tiny_box():
    img, _ = make_receipt()
    res = forge_total(img, (100, 100, 130, 103), "60.30", "digit_swap", "blended",
                      np.random.default_rng(0))
    assert res.image.size == img.size


def test_digit_delete_reduces_digit_count_and_changes_value():
    rng = np.random.default_rng(0)
    for text in ["1,591,600", "60.30", "RM 9.00", "Rp1.500", "0.00", "0", "9"]:
        for _ in range(20):
            new = mutate_amount(text, "digit_delete", rng)
            assert parse_amount(new) != parse_amount(text)


def test_control_font_fit_is_decoupled_from_content_length(monkeypatch):
    """대조군의 글자 크기가 위조본과 같은 분포가 되도록, 대조군도 (바뀐 길이의) 가상 문자열로 크기를 맞춘다."""
    import receiptguard.forge as forge

    seen = []
    real = forge._render

    def spy(img, box, text, realism, rng, fit_text=None):
        seen.append((text, fit_text))
        return real(img, box, text, realism, rng, fit_text=fit_text)

    monkeypatch.setattr(forge, "_render", spy)
    img, box = make_receipt()
    for seed in range(60):
        rerender_total(img, box, "60.30", "naive", np.random.default_rng(seed))
    assert all(t == "60.30" for t, _ in seen)  # 그려지는 글자는 항상 원래 숫자
    lens = {len(f) for _, f in seen}
    assert any(n > 5 for n in lens) and any(n < 5 for n in lens) and 5 in lens

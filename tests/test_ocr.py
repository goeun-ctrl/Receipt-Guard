import numpy as np
import pytest
from PIL import Image

from receiptguard.ocr import locate_total_from_ocr, read_total


def test_locate_total_from_ocr_picks_total_row():
    res = [([0, 0, 60, 20], "SUBTOTAL", 0.9), ([100, 0, 150, 20], "18.00", 0.9),
           ([0, 40, 60, 60], "TOTAL", 0.9), ([100, 40, 150, 60], "20.00", 0.9),
           ([0, 80, 60, 100], "CASH", 0.9), ([100, 80, 150, 100], "20.00", 0.9)]
    box, value = locate_total_from_ocr(res)
    assert tuple(box) == (100, 40, 150, 60) and value == 20.0


def test_locate_total_from_ocr_accepts_polygon_boxes():
    poly = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    res = [(poly(0, 40, 60, 60), "TOTAL", 0.9), (poly(100, 40, 150, 60), "RM 9.50", 0.9)]
    box, value = locate_total_from_ocr(res)
    assert tuple(box) == (100, 40, 150, 60) and value == 9.5


def test_locate_total_from_ocr_empty_or_no_numbers_returns_none():
    assert locate_total_from_ocr([]) is None
    assert locate_total_from_ocr([([0, 0, 50, 20], "THANK YOU", 0.9)]) is None


def test_locate_total_from_ocr_falls_back_to_largest_amount_low_on_receipt():
    res = [([0, 0, 50, 20], "ITEM", 0.9), ([100, 0, 150, 20], "3.00", 0.9),
           ([0, 500, 50, 520], "PAY", 0.9), ([100, 500, 150, 520], "45.00", 0.9)]
    box, value = locate_total_from_ocr(res)
    assert value == 45.0


def test_locate_total_ignores_integer_ids_that_are_not_amounts():
    res = [([0, 0, 90, 20], "INV 52683", 0.9), ([0, 500, 50, 520], "PAY", 0.9),
           ([100, 500, 150, 520], "45.00", 0.9), ([0, 540, 90, 560], "TEL 0123456789", 0.9)]
    box, value = locate_total_from_ocr(res)
    assert value == 45.0 and tuple(box) == (100, 500, 150, 520)


def test_locate_total_accepts_thousands_style_amounts():
    res = [([0, 40, 60, 60], "TOTAL", 0.9), ([100, 40, 170, 60], "1.591.600", 0.9),
           ([0, 80, 60, 100], "ID", 0.9), ([100, 80, 170, 100], "99999999", 0.9)]
    box, value = locate_total_from_ocr(res)
    assert value == 1591600.0


def test_read_total_returns_none_on_blank_image():
    pytest.importorskip("easyocr")
    img = Image.fromarray(np.full((80, 200, 3), 255, dtype=np.uint8))
    assert read_total(img, (20, 20, 120, 50)) == (None, "")


def test_use_gpu_follows_cuda_availability(monkeypatch):
    torch = pytest.importorskip("torch")
    import receiptguard.ocr as ocr

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert ocr._use_gpu() is True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert ocr._use_gpu() is False


def test_read_total_integer_ignores_separators_and_uses_narrow_horizontal_pad(monkeypatch):
    import receiptguard.ocr as ocr

    seen = {}

    def fake(crop, engine):
        seen["size"] = crop.size
        return seen["text"]

    monkeypatch.setattr(ocr, "_recognize_line", fake)
    img = Image.new("RGB", (400, 200), "white")
    box = (100, 80, 200, 120)  # 높이 40 → 세로 여백 16, 가로 여백은 2%
    for text, want in (("31.000", 31000.0), ("1,591,600", 1591600.0), ("29.999", 29999.0), ("Rp 44,400", 44400.0)):
        seen["text"] = text
        assert ocr.read_total_integer(img, box)[0] == want
    w, h = seen["size"]
    assert h == 40 + 2 * 16 and w <= 100 + 2 * 4  # 가로로 이웃 글자를 많이 끌어들이지 않는다
    seen["text"] = "abc"
    assert ocr.read_total_integer(img, box)[0] is None
    seen["text"] = ""
    assert ocr.read_total_integer(img, box) == (None, "")


def test_read_total_multi_reads_several_variants_with_different_crops(monkeypatch):
    import receiptguard.ocr as ocr

    sizes = []

    def fake(crop, engine):
        sizes.append(crop.size)
        return "36.000", 0.9

    monkeypatch.setattr(ocr, "_recognize_line_conf", fake)
    img = Image.new("RGB", (400, 200), "white")
    reads = ocr.read_total_multi(img, (100, 80, 200, 120))
    assert len(reads) == len(ocr.VARIANTS) >= 5
    assert all(r["value"] == 36000.0 and r["conf"] == 0.9 for r in reads)
    assert len(set(sizes)) >= 4  # 서로 다른 배율·여백으로 잘라 읽는다


def test_read_total_multi_unreadable_is_none_value(monkeypatch):
    import receiptguard.ocr as ocr

    monkeypatch.setattr(ocr, "_recognize_line_conf", lambda crop, engine: ("", 0.0))
    reads = ocr.read_total_multi(Image.new("RGB", (400, 200), "white"), (100, 80, 200, 120))
    assert all(r["value"] is None for r in reads)


def test_consensus_mode_share_and_valid_count():
    from receiptguard.ocr import consensus

    reads = [{"value": 36000.0}, {"value": 36000.0}, {"value": 35800.0}, {"value": None}]
    v, share, n = consensus(reads)
    assert v == 36000.0 and n == 3 and share == pytest.approx(2 / 3)
    assert consensus([{"value": None}]) == (None, 0.0, 0)
    assert consensus([]) == (None, 0.0, 0)


def test_integer_from_text_drops_decimal_zeros_but_keeps_thousands():
    from receiptguard.ocr import integer_from_text

    assert integer_from_text("9.500,00") == 9500.0
    assert integer_from_text("88,000.00") == 88000.0
    assert integer_from_text("1,591,600") == 1591600.0
    assert integer_from_text("31.000") == 31000.0   # .000은 천 단위 구분이지 소수가 아니다
    assert integer_from_text("3,000") == 3000.0
    assert integer_from_text("100.00") == 100.0
    assert integer_from_text("Rp 44,400") == 44400.0
    assert integer_from_text("") is None and integer_from_text("abc") is None


def test_read_total_multi_ensemble_reads_with_both_engines(monkeypatch):
    import receiptguard.ocr as ocr

    calls = []

    def fake(crop, engine):
        calls.append(engine)
        return ("36.000" if engine == "easyocr" else "35.000"), 0.9

    monkeypatch.setattr(ocr, "_recognize_line_conf", fake)
    reads = ocr.read_total_multi(Image.new("RGB", (400, 200), "white"), (100, 80, 200, 120), engine="ensemble")
    assert len(reads) == 2 * len(ocr.VARIANTS)
    assert set(calls) == {"easyocr", "easyocr_ft"}
    assert {r["value"] for r in reads} == {36000.0, 35000.0}


def test_allowlist_comes_from_environment_with_digits_default(monkeypatch):
    import receiptguard.ocr as ocr

    monkeypatch.delenv("RECEIPTGUARD_ALLOW", raising=False)
    assert ocr._allowlist() == "0123456789.,"
    monkeypatch.setenv("RECEIPTGUARD_ALLOW", "0123456789.,Rp ")
    assert ocr._allowlist() == "0123456789.,Rp "


def test_variants_15_are_distinct_and_include_the_default_geometry():
    import receiptguard.ocr as ocr

    assert len(ocr.VARIANTS_15) == 15 and len(set(ocr.VARIANTS_15)) == 15
    assert all(s >= 1.0 for s, _, _ in ocr.VARIANTS_15)


def test_detect_boxes_returns_pixel_rectangles(monkeypatch):
    import receiptguard.ocr as ocr

    class FakeReader:
        def detect(self, arr, **kw):
            return [[[10, 60, 20, 40], [100, 180, 300, 330]]], [[]]   # (xmin, xmax, ymin, ymax)

    monkeypatch.setattr(ocr, "_reader", lambda engine: FakeReader())
    boxes = ocr.detect_boxes(Image.new("RGB", (400, 400), "white"))
    assert boxes == [(10, 20, 60, 40), (100, 300, 180, 330)]   # (x0, y0, x1, y1)

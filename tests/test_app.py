import numpy as np
import pytest
from PIL import Image

import app


def receipt_image():
    return Image.new("RGB", (300, 600), (250, 250, 250))


FAKE_OCR = [([0, 500, 60, 520], "TOTAL", 0.9), ([200, 500, 260, 520], "20.00", 0.9)]


def fake_predictor(prob):
    return lambda patches: np.full(len(patches), prob)


def test_analyze_none_image_returns_not_ok():
    r = app.analyze(None, "classical")
    assert r["ok"] is False and r["message"]


def test_analyze_rejects_non_image_bytes():
    r = app.analyze(b"definitely not an image", "classical")
    assert r["ok"] is False and r["message"]


def test_analyze_blank_image_does_not_crash(monkeypatch):
    monkeypatch.setattr(app, "get_predictor", lambda name: fake_predictor(0.1))
    r = app.analyze(receipt_image(), "classical", ocr_fn=lambda img: [])
    assert r["ok"] is False and "총액" in r["message"]


def test_analyze_returns_timing_total_and_probability(monkeypatch):
    monkeypatch.setattr(app, "get_predictor", lambda name: fake_predictor(0.2))
    r = app.analyze(receipt_image(), "classical", ocr_fn=lambda img: FAKE_OCR)
    assert r["ok"] is True and r["total"] == 20.0
    assert r["fraud_prob"] == pytest.approx(0.2) and r["ms"] > 0
    assert isinstance(r["overlay"], Image.Image)


def test_analyze_missing_weights_is_a_message_not_a_crash(monkeypatch):
    def missing(name):
        raise FileNotFoundError(name)

    monkeypatch.setattr(app, "get_predictor", missing)
    r = app.analyze(receipt_image(), "classical", ocr_fn=lambda img: FAKE_OCR)
    assert r["ok"] is False and "가중치" in r["message"]


def test_analyze_ocr_engine_missing_is_a_message(monkeypatch):
    monkeypatch.setattr(app, "get_predictor", lambda name: fake_predictor(0.1))

    def no_engine(img):
        raise RuntimeError("easyocr가 필요합니다")

    r = app.analyze(receipt_image(), "classical", ocr_fn=no_engine)
    assert r["ok"] is False and "OCR" in r["message"]


def test_analyze_handles_rgba_and_tiny_images(monkeypatch):
    monkeypatch.setattr(app, "get_predictor", lambda name: fake_predictor(0.1))
    tiny = Image.new("RGBA", (20, 20), (255, 255, 255, 255))
    r = app.analyze(tiny, "classical", ocr_fn=lambda img: [([2, 2, 10, 8], "TOTAL 5.00", 0.9)])
    assert r["ok"] in (True, False) and r["message"] is not None


def test_analyze_with_known_box_skips_full_ocr(monkeypatch):
    monkeypatch.setattr(app, "get_predictor", lambda name: fake_predictor(0.7))

    def must_not_run(img):
        raise AssertionError("전체 OCR을 돌리면 안 됨")

    r = app.analyze(receipt_image(), "classical", ocr_fn=must_not_run, box=(200, 500, 260, 520),
                    read_fn=lambda img, box: (20.0, "20.00"))
    assert r["ok"] is True and r["total"] == 20.0 and r["fraud_prob"] == pytest.approx(0.7)


def test_analyze_with_known_box_and_unreadable_total_still_scores(monkeypatch):
    monkeypatch.setattr(app, "get_predictor", lambda name: fake_predictor(0.4))
    r = app.analyze(receipt_image(), "classical", box=(200, 500, 260, 520),
                    read_fn=lambda img, box: (None, ""))
    assert r["ok"] is True and r["total"] is None and "읽지 못" in r["message"]


def test_sample_receipts_lists_ids_and_boxes(tmp_path):
    import json

    m = tmp_path / "receipts.jsonl"
    m.write_text(json.dumps({"id": "sroie_test_1", "dataset": "sroie", "image_path": "a.jpg", "width": 10,
                             "height": 10, "total_text": "1.00", "total_value": 1.0, "box": [1, 2, 3, 4],
                             "row_texts": []}) + "\n", encoding="utf-8")
    assert [r.id for r in app.sample_receipts(str(m), limit=3)] == ["sroie_test_1"]
    assert app.sample_receipts(str(tmp_path / "missing.jsonl")) == []


def test_verdict_uses_the_saved_operating_threshold(monkeypatch):
    monkeypatch.setattr(app, "get_predictor", lambda name: fake_predictor(0.2))
    monkeypatch.setattr(app, "get_threshold", lambda name: 0.15)
    r = app.analyze(receipt_image(), "classical", box=(200, 500, 260, 520), read_fn=lambda img, box: (20.0, "20"))
    assert "위조 의심" in r["message"]
    monkeypatch.setattr(app, "get_threshold", lambda name: 0.6)
    r = app.analyze(receipt_image(), "classical", box=(200, 500, 260, 520), read_fn=lambda img, box: (20.0, "20"))
    assert "정상" in r["message"]


def test_get_threshold_reads_thresholds_json(tmp_path, monkeypatch):
    import json

    (tmp_path / "thresholds.json").write_text(json.dumps({"classical": 0.37}), encoding="utf-8")
    monkeypatch.setattr(app, "WEIGHTS_DIR", str(tmp_path))
    assert app.get_threshold("classical") == pytest.approx(0.37)
    assert app.get_threshold("efficientnet_b0") == app.THRESHOLD  # 없는 모델은 기본값


def test_sample_variants_gives_genuine_and_forged_versions(tmp_path):
    from PIL import ImageChops, ImageDraw

    from receiptguard.data import Receipt

    img = Image.new("RGB", (300, 200), (245, 245, 240))
    ImageDraw.Draw(img).text((152, 124), "60.30", fill=(20, 20, 20))
    p = tmp_path / "r.png"
    img.save(p)
    r = Receipt("sroie_test_1", "sroie", str(p), 300, 200, "60.30", 60.3, (150, 120, 230, 144), [])
    variants = dict((name, (im, box)) for name, im, box in app.sample_variants(r))
    assert set(variants) == {"정상", "위조"}
    diff = ImageChops.difference(variants["정상"][0], variants["위조"][0]).getbbox()
    assert diff is not None and diff[0] >= 149 and diff[2] <= 231 and diff[1] >= 119 and diff[3] <= 145
    assert variants["위조"][1] == variants["정상"][1]

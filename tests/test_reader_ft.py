import json
from dataclasses import asdict

import numpy as np
import pytest
from PIL import Image, ImageDraw

from receiptguard.data import Receipt


def make_receipts(tmp_path, n=6):
    rs = []
    for i in range(n):
        img = Image.new("RGB", (300, 400), (245, 245, 240))
        d = ImageDraw.Draw(img)
        txt = f"{10 + i},500"
        d.text((182, 304), txt, fill=(20, 20, 20))
        p = tmp_path / f"r{i}.png"
        img.save(p)
        ds = "sroie" if i == 0 else ("cord" if i % 2 else "korie")
        rs.append(Receipt(f"{ds}_train_{i}", ds, str(p), 300, 400, txt, float(10500 + i * 1000), (180, 300, 260, 324)))
    return rs


def test_digit_label_is_integer_digits_only():
    from receiptguard.reader_ft import digit_label

    assert digit_label(1591600.0) == "1591600"
    assert digit_label(44400.0) == "44400"


def test_crop_total_returns_expected_geometry():
    from receiptguard.ocr import crop_total

    img = Image.new("RGB", (400, 200), "white")
    c = crop_total(img, (100, 80, 200, 120), scale=1.0, dx=0.0, py=0.4, pad_x_ratio=0.02)
    assert c.size[1] == 40 + 2 * 16
    c2 = crop_total(img, (100, 80, 200, 120), scale=2.0, dx=0.0, py=0.4, pad_x_ratio=0.02)
    assert c2.size == (c.size[0] * 2, c.size[1] * 2)


def test_total_crop_dataset_uses_integer_currencies_and_requested_split(tmp_path):
    from receiptguard.reader_ft import TotalCropDataset

    rs = make_receipts(tmp_path)
    ids = {r.id for r in rs}
    ds = TotalCropDataset(rs, ids)
    assert len(ds) == 5  # sroie는 소수 통화라 제외
    img, label = ds[0]
    # 라벨은 상자에 인쇄된 모양 그대로(숫자·쉼표·점). 구분 기호까지 읽도록 학습해야 사전학습 모델을 해치지 않는다.
    assert isinstance(img, Image.Image) and img.mode == "L" and set(label) <= set("0123456789.,") and "," in label
    assert len(TotalCropDataset(rs, {rs[1].id})) == 1


def test_total_crop_dataset_skips_receipts_whose_printed_text_and_value_disagree(tmp_path):
    from receiptguard.reader_ft import TotalCropDataset

    rs = make_receipts(tmp_path)
    cord = [r for r in rs if r.dataset in ("cord", "korie")]
    cord[0].total_text = "226,500.00"  # 소수점 .00까지 인쇄 → 숫자열이 값과 달라 정답이 애매
    ds = TotalCropDataset(rs, {r.id for r in rs})
    assert len(ds) == 4


def test_total_crop_dataset_applies_a_degradation_scenario(tmp_path, monkeypatch):
    import receiptguard.reader_ft as rf

    seen = set()
    real = rf.apply_scenario
    monkeypatch.setattr(rf, "apply_scenario", lambda img, s: (seen.add(s), real(img, s))[1])
    rs = make_receipts(tmp_path)
    ds = rf.TotalCropDataset(rs, {r.id for r in rs})
    for _ in range(4):
        for i in range(len(ds)):
            ds[i]
    assert len(seen) >= 3  # 호출마다 여러 열화 시나리오가 섞여 나온다


class TinyRecognizer:
    """EasyOCR 인식기와 같은 호출 규약(model(image, text) → (배치, 시간, 클래스))의 작은 대역."""

    @staticmethod
    def build(num_class):
        import torch

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Sequential(torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.ReLU(),
                                                torch.nn.AdaptiveAvgPool2d((1, None)))
                self.fc = torch.nn.Linear(8, num_class)

            def forward(self, x, text=None):
                f = torch.nn.functional.adaptive_avg_pool2d(self.conv(x), (1, 32))  # (B,8,1,32)
                return self.fc(f.squeeze(2).permute(0, 2, 1))  # (B,32,C)

        return M()


def test_finetune_ctc_reduces_loss_and_exact_match_helper_runs(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("easyocr")
    from easyocr.utils import CTCLabelConverter

    from receiptguard.reader_ft import TotalCropDataset, exact_match_rate, finetune_ctc

    rs = make_receipts(tmp_path)
    ids = {r.id for r in rs}
    conv = CTCLabelConverter("0123456789.,")
    model = TinyRecognizer.build(len(conv.character))
    ds = TotalCropDataset(rs, ids)
    hist = finetune_ctc(model, conv, ds, epochs=3, lr=1e-2, batch_size=4, device="cpu", num_workers=0,
                        img_h=32, img_w=128)
    assert len(hist) == 3 and hist[-1] < hist[0]
    acc = exact_match_rate(model, conv, ds, device="cpu", img_h=32, img_w=128)
    assert 0.0 <= acc <= 1.0


def test_printed_label_keeps_currency_prefix_and_decimal_zeros():
    from receiptguard.reader_ft import printed_label

    mk = lambda text, value: Receipt("cord_x", "cord", "x.jpg", 10, 10, text, value, (0, 0, 5, 5))
    assert printed_label(mk("Rp 59.400", 59400.0)) == "Rp 59.400"
    assert printed_label(mk("Rp. 91,000", 91000.0)) == "Rp. 91,000"
    assert printed_label(mk("Rp29000.00", 29000.0)) == "Rp29000.00"
    assert printed_label(mk("9.500,00", 9500.0)) == "9.500,00"          # 소수 .00까지 인쇄된 총액도 학습에 쓴다
    assert printed_label(mk("88,000.00", 8800000.0)) is None             # 값과 숫자열이 안 맞으면 제외
    assert printed_label(mk("226,500.00", 11500.0)) is None
    assert printed_label(mk("55,834 55,800", 55834.0)) is None           # 숫자가 둘 이상 섞인 건 정답이 애매


def test_total_crop_dataset_samples_scenarios_by_weight(tmp_path, monkeypatch):
    import receiptguard.reader_ft as rf

    seen = []
    real = rf.apply_scenario
    monkeypatch.setattr(rf, "apply_scenario", lambda img, s: (seen.append(s), real(img, s))[1])
    rs = make_receipts(tmp_path)
    ds = rf.TotalCropDataset(rs, {r.id for r in rs}, scenarios=["original", "low_0.25"],
                             scenario_weights=[1.0, 9.0])
    for _ in range(40):
        for i in range(len(ds)):
            ds[i]
    share = seen.count("low_0.25") / len(seen)
    assert 0.8 < share < 0.97  # 가중치 9:1 → 약 90%가 저해상도


def test_default_scenario_weights_are_uniform(tmp_path, monkeypatch):
    import receiptguard.reader_ft as rf

    seen = []
    real = rf.apply_scenario
    monkeypatch.setattr(rf, "apply_scenario", lambda img, s: (seen.append(s), real(img, s))[1])
    rs = make_receipts(tmp_path)
    ds = rf.TotalCropDataset(rs, {r.id for r in rs}, scenarios=["original", "low_0.25"])
    for _ in range(40):
        for i in range(len(ds)):
            ds[i]
    assert 0.35 < seen.count("low_0.25") / len(seen) < 0.65

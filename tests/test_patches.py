import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw

import receiptguard.patches as patches
from receiptguard.data import Receipt
from receiptguard.patches import crop_patch, make_samples


def make_receipt(tmp_path, size=(300, 400), box=(180, 300, 260, 324), rid="sroie_train_0", text="60.30"):
    img = Image.new("RGB", size, (245, 245, 240))
    d = ImageDraw.Draw(img)
    d.text((20, 20), "SHOP", fill=(20, 20, 20))
    d.text((box[0] + 2, box[1] + 4), text, fill=(20, 20, 20))
    p = tmp_path / f"{rid}.png"
    img.save(p)
    return Receipt(rid, "sroie", str(p), size[0], size[1], text, 60.30, box, [])


def test_crop_patch_size_and_edge_padding():
    img = Image.new("RGB", (100, 100), (10, 20, 30))
    for box in [(0, 0, 10, 10), (90, 90, 100, 100), (40, 40, 60, 60)]:
        p = crop_patch(img, box, size=64)
        assert p.size == (64, 64) and p.mode == "RGB"
    # 가장자리 복제 패딩: 모서리 박스의 패치 모서리 픽셀이 이미지 색과 같다
    assert crop_patch(img, (0, 0, 10, 10), size=64).getpixel((0, 0)) == (10, 20, 30)


def test_crop_patch_jitter_changes_window_but_keeps_size():
    img = Image.effect_noise((200, 200), 40).convert("RGB")
    a = crop_patch(img, (90, 90, 110, 110), size=64, jitter=20, rng=np.random.default_rng(0))
    b = crop_patch(img, (90, 90, 110, 110), size=64, jitter=0)
    assert a.size == b.size == (64, 64)
    assert ImageChops.difference(a, b).getbbox() is not None


def test_make_samples_labels_and_order(tmp_path):
    r = make_receipt(tmp_path)
    ss = make_samples(r, "original", np.random.default_rng(0), size=64, n_jitter=2)
    kinds = [s.kind for s in ss]
    assert kinds.count("genuine") == 2 and kinds.count("control") == 2 and kinds.count("forged") == 2
    for s in ss:
        assert s.receipt_id == r.id and s.patch.size == (64, 64)
        if s.kind == "forged":
            assert s.label == 1 and s.amount_delta != 0
        else:
            assert s.label == 0 and s.amount_delta == 0


def test_make_samples_applies_degradation_after_forging(tmp_path, monkeypatch):
    r = make_receipt(tmp_path)
    orig = r.load_image()
    seen = []
    real = patches.apply_scenario

    def spy(img, scenario, *a, **k):
        seen.append(img.copy())
        return real(img, scenario, *a, **k)

    monkeypatch.setattr(patches, "apply_scenario", spy)
    make_samples(r, "low_0.25", np.random.default_rng(0), size=64, n_jitter=1)
    assert len(seen) == 3  # genuine, control, forged 각각 한 번
    assert ImageChops.difference(seen[0], orig).getbbox() is None  # 정상본은 원본 그대로 입력
    assert ImageChops.difference(seen[2], orig).getbbox() is not None  # 위조본은 위조된 뒤 열화로 들어간다
    x0, y0, x1, y1 = r.box
    assert ImageChops.difference(seen[2], orig).getbbox() is not None
    d = ImageChops.difference(seen[2], seen[0]).getbbox()
    assert d is not None and d[0] >= x0 - 1 and d[2] <= x1 + 1 and d[1] >= y0 - 1 and d[3] <= y1 + 1


def test_make_samples_without_control(tmp_path):
    r = make_receipt(tmp_path)
    ss = make_samples(r, "original", np.random.default_rng(0), size=64, n_jitter=1, include_control=False)
    assert {s.kind for s in ss} == {"genuine", "forged"}


def test_make_samples_tiny_image_and_low_scenario(tmp_path):
    r = make_receipt(tmp_path, size=(30, 30), box=(5, 5, 25, 15), rid="cord_train_1")
    ss = make_samples(r, "low_0.25", np.random.default_rng(0), size=32, n_jitter=1)
    assert len(ss) == 3 and all(s.patch.size == (32, 32) for s in ss)


def test_make_samples_is_deterministic(tmp_path):
    r = make_receipt(tmp_path)
    a = make_samples(r, "original", np.random.default_rng(7), size=64, n_jitter=1)
    b = make_samples(r, "original", np.random.default_rng(7), size=64, n_jitter=1)
    for x, y in zip(a, b):
        assert ImageChops.difference(x.patch, y.patch).getbbox() is None


def test_patch_dataset_len_and_item(tmp_path):
    torch = pytest.importorskip("torch")
    from receiptguard.patches import PatchDataset

    rs = [make_receipt(tmp_path, rid=f"sroie_train_{i}") for i in range(3)]
    ds = PatchDataset(rs, {r.id for r in rs[:2]}, "original", size=64, seed=0)
    assert len(ds) == 2 * 3  # 영수증 2장 × (정상, 대조군, 위조)
    x, y = ds[0]
    assert tuple(x.shape) == (3, 64, 64) and float(y) in (0.0, 1.0)
    labels = sorted(float(ds[i][1]) for i in range(len(ds)))
    assert labels == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]


def test_patch_dataset_mixed_scenarios_same_for_all_kinds_of_a_receipt(tmp_path):
    pytest.importorskip("torch")
    from receiptguard.patches import PatchDataset

    rs = [make_receipt(tmp_path, rid=f"sroie_train_{i}") for i in range(12)]
    scens = ["original", "low_0.25"]
    ds = PatchDataset(rs, {r.id for r in rs}, scens, size=64, seed=0)
    assert len(ds) == 12 * 3  # 시나리오를 섞어도 크기는 그대로
    per_receipt = {}
    for r, kind in ds.items:
        per_receipt.setdefault(r.id, set()).add(ds.scenario_for(r.id))
    assert all(len(v) == 1 for v in per_receipt.values())  # 한 영수증의 세 종류는 같은 시나리오(시나리오가 라벨 단서가 되지 않게)
    used = {next(iter(v)) for v in per_receipt.values()}
    assert used == set(scens)
    assert ds.scenario_for("sroie_train_3") == ds.scenario_for("sroie_train_3")  # 결정적


def test_patch_dataset_mixed_applies_each_scenarios_degradation(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from receiptguard.patches import PatchDataset

    seen = []
    real = patches.apply_scenario
    monkeypatch.setattr(patches, "apply_scenario", lambda img, s: (seen.append(s), real(img, s))[1])
    rs = [make_receipt(tmp_path, rid=f"sroie_train_{i}") for i in range(8)]
    ds = PatchDataset(rs, {r.id for r in rs}, ["original", "low_0.25"], size=64, seed=0)
    for i in range(len(ds)):
        ds[i]
    assert set(seen) == {"original", "low_0.25"}


def test_patch_dataset_single_scenario_string_still_works(tmp_path):
    pytest.importorskip("torch")
    from receiptguard.patches import PatchDataset

    rs = [make_receipt(tmp_path, rid="sroie_train_0")]
    ds = PatchDataset(rs, {"sroie_train_0"}, "low_0.5", size=64, seed=0)
    assert ds.scenario_for("sroie_train_0") == "low_0.5"

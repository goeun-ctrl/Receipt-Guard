import os
from receiptguard.data import Receipt, assign_splits, locate_sroie_total, parse_amount


def test_parse_amount_formats():
    assert parse_amount("60.30") == 60.30
    assert parse_amount("1,591,600") == 1591600.0
    assert parse_amount("RM 9.00") == 9.0
    assert parse_amount("Rp1.500") == 1500.0
    assert parse_amount("abc") is None


def _row(words_y):
    # words_y: list of (word, row_index); 같은 row_index는 y범위가 겹치고, 행끼리는 떨어져 있다
    words, boxes = [], []
    x = 0
    for w, r in words_y:
        words.append(w)
        boxes.append([x, 100 + r * 40, x + 30, 120 + r * 40])
        x += 40
    return words, boxes


def test_locate_sroie_total_prefers_total_row_over_cash():
    words, boxes = _row([("GRAND", 0), ("TOTAL", 0), (":", 0), ("20.00", 0),
                         ("CASH", 1), (":", 1), ("20.00", 1)])
    assert locate_sroie_total(words, boxes, "20.00") == tuple(boxes[3])


def test_locate_sroie_total_returns_none_when_all_rows_are_cash_like():
    words, boxes = _row([("CASH", 0), (":", 0), ("20.00", 0),
                         ("CHANGE", 1), (":", 1), ("20.00", 1)])
    assert locate_sroie_total(words, boxes, "20.00") is None


def _fake(n_sroie=100, n_cord=100):
    out = []
    for ds, n in (("sroie", n_sroie), ("cord", n_cord)):
        for i in range(n):
            out.append(Receipt(id=f"{ds}_{i}", dataset=ds, image_path="x.jpg", width=10,
                               height=10, total_text="1.00", total_value=1.0,
                               box=(0, 0, 5, 5), row_texts=[]))
    return out


def test_assign_splits_no_leak_and_ratio():
    rs = _fake()
    sp = assign_splits(rs, seed=0)
    assert set(sp) == {r.id for r in rs}
    by = {s: {i for i, v in sp.items() if v == s} for s in ("train", "val", "test")}
    assert not (by["train"] & by["val"]) and not (by["train"] & by["test"]) and not (by["val"] & by["test"])
    for ds in ("sroie", "cord"):
        ids = [r.id for r in rs if r.dataset == ds]
        frac = sum(sp[i] == "train" for i in ids) / len(ids)
        assert abs(frac - 0.70) <= 0.03


def test_assign_splits_is_deterministic():
    rs = _fake(30, 30)
    assert assign_splits(rs, seed=3) == assign_splits(rs, seed=3)


# ---- 최종 검토 후 수정: 경로 이식성, 중복 영수증 그룹, 원자적 매니페스트 ----
import json
import numpy as np
from PIL import Image

from receiptguard.data import compute_dup_groups, load_manifest, write_manifest


def _rec(i, path, ds="sroie", total="1.00", group=""):
    return Receipt(id=i, dataset=ds, image_path=path, width=64, height=64, total_text=total,
                   total_value=1.0, box=(1, 1, 5, 5), row_texts=[], dup_group=group)


def test_load_manifest_resolves_windows_style_relative_paths(tmp_path):
    (tmp_path / "images").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "images" / "a.jpg")
    row = {"id": "x", "dataset": "sroie", "image_path": r"data/manifest\images\a.jpg", "width": 8,
           "height": 8, "total_text": "1.00", "total_value": 1.0, "box": [0, 0, 2, 2], "row_texts": []}
    m = tmp_path / "receipts.jsonl"
    m.write_text(json.dumps(row) + "\n", encoding="utf-8")
    r = load_manifest(str(m))[0]
    assert os.path.exists(r.image_path) and r.load_image().size == (8, 8)


def test_write_manifest_stores_relative_forward_slash_paths_atomically(tmp_path):
    (tmp_path / "images").mkdir()
    p = tmp_path / "images" / "a.jpg"
    Image.new("RGB", (8, 8)).save(p)
    m = tmp_path / "receipts.jsonl"
    write_manifest([_rec("x", str(p))], str(m))
    row = json.loads(m.read_text(encoding="utf-8").splitlines()[0])
    assert row["image_path"] == "images/a.jpg"
    assert not (tmp_path / "receipts.jsonl.tmp").exists()
    assert load_manifest(str(m))[0].load_image().size == (8, 8)


def _noise_img(seed, size=(120, 160)):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def test_compute_dup_groups_groups_identical_and_near_identical_images(tmp_path):
    a, c = _noise_img(1), _noise_img(2)
    a.save(tmp_path / "a.jpg", quality=95)
    Image.open(tmp_path / "a.jpg").save(tmp_path / "b.jpg", quality=80)  # 재압축한 같은 영수증
    c.save(tmp_path / "c.jpg", quality=95)
    rs = [_rec("a", str(tmp_path / "a.jpg")), _rec("b", str(tmp_path / "b.jpg")),
          _rec("c", str(tmp_path / "c.jpg"))]
    g = compute_dup_groups(rs)
    assert g["a"] == g["b"] and g["a"] != g["c"]


def test_compute_dup_groups_different_totals_are_not_merged(tmp_path):
    _noise_img(1).save(tmp_path / "a.jpg", quality=95)
    Image.open(tmp_path / "a.jpg").save(tmp_path / "b.jpg", quality=95)
    rs = [_rec("a", str(tmp_path / "a.jpg"), total="1.00"), _rec("b", str(tmp_path / "b.jpg"), total="2.00")]
    g = compute_dup_groups(rs)
    assert g["a"] != g["b"]


def test_compute_dup_groups_missing_file_is_its_own_group():
    g = compute_dup_groups([_rec("a", "nope1.jpg"), _rec("b", "nope2.jpg")])
    assert g["a"] != g["b"]


def test_assign_splits_keeps_duplicate_groups_together():
    rs = []
    for i in range(60):
        rs.append(_rec(f"s_{i}_a", "x.jpg", group=f"g{i}"))
        rs.append(_rec(f"s_{i}_b", "x.jpg", group=f"g{i}"))  # 각 그룹은 영수증 2장(중복)
    sp = assign_splits(rs, seed=0)
    for i in range(60):
        assert sp[f"s_{i}_a"] == sp[f"s_{i}_b"]
    assert len(set(sp.values())) == 3

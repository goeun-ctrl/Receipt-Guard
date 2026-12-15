import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from receiptguard.data import Receipt


def test_cord_expected_sums_items_and_extras():
    from receiptguard.rulecheck import cord_expected

    gt = {"menu": [{"nm": "a", "cnt": "1 x", "price": "75,000"}, {"nm": "b", "cnt": "2", "price": "125,000"}],
          "sub_total": {"subtotal_price": "200,000", "service_price": "10,000", "tax_price": "21,000",
                        "discount_price": "-1,000", "etc": "-45"},
          "total": {"total_price": "229,955"}}
    # 200,000 + 10,000 + 21,000 - 1,000 - 45
    assert cord_expected(gt) == pytest.approx(229955.0)


def test_cord_expected_handles_single_menu_dict_and_missing_parts():
    from receiptguard.rulecheck import cord_expected

    assert cord_expected({"menu": {"nm": "x", "cnt": "1", "price": "3.000"}, "total": {"total_price": "3.000"}}) == 3000.0
    assert cord_expected({"menu": [], "total": {"total_price": "5"}}) is None
    assert cord_expected({"menu": [{"nm": "x", "price": "abc"}], "total": {"total_price": "5"}}) is None
    assert cord_expected({"menu": [{"nm": "x", "price": ["1", "2"]}], "total": {}}) is None  # 리스트 값도 죽지 않는다


def test_korie_expected_sums_total_price_and_rejects_missing():
    from receiptguard.rulecheck import korie_expected

    assert korie_expected(pd.Series([1000.0, 2980.0, 990.0])) == 4970.0
    assert korie_expected(pd.Series([1000.0, float("nan")])) is None
    assert korie_expected(pd.Series([], dtype=float)) is None


def test_mismatch_score():
    from receiptguard.rulecheck import mismatch_score

    assert mismatch_score(1000.0, 1000.0) == 0.0
    assert mismatch_score(1500.0, 1000.0) == pytest.approx(0.5)
    assert mismatch_score(None, 1000.0) == 0.0  # 읽지 못하면 검증 불가 → 의심하지 않는다
    assert mismatch_score(10 ** 9, 1000.0) == 10.0  # 상한


def test_build_items_marks_reconciled_and_skips_sroie(tmp_path):
    from receiptguard.rulecheck import build_items_korie

    rs = [Receipt("korie_IMG1", "korie", "x.jpg", 10, 10, "3,000", 3000.0, (0, 0, 5, 5)),
          Receipt("korie_IMG2", "korie", "y.jpg", 10, 10, "9,000", 9000.0, (0, 0, 5, 5)),
          Receipt("sroie_train_0", "sroie", "z.jpg", 10, 10, "1.00", 1.0, (0, 0, 5, 5))]
    ie = tmp_path / "ie"
    ie.mkdir()
    pd.DataFrame({"image_name": ["IMG1", "IMG1", "IMG2"], "Total Price": [1000.0, 2000.0, 4000.0]}).to_csv(
        ie / "train.bin", index=False, encoding="utf-8")
    rows = build_items_korie(rs, str(ie))
    by = {r["id"]: r for r in rows}
    assert set(by) == {"korie_IMG1", "korie_IMG2"}
    assert by["korie_IMG1"]["expected_total"] == 3000.0 and by["korie_IMG1"]["reconciled"] is True
    assert by["korie_IMG2"]["reconciled"] is False  # 4,000 ≠ 9,000


def _manifest(tmp_path, n=12, integer=False):
    rs = []
    for i in range(n):
        img = Image.new("RGB", (300, 400), (245, 245, 240))
        d = ImageDraw.Draw(img)
        txt = f"{(10 + i) * 1000}" if integer else f"{10 + i}.50"
        d.text((182, 304), txt, fill=(20, 20, 20))
        p = tmp_path / f"r{i}.png"
        img.save(p)
        rs.append(Receipt(f"korie_IMG{i}", "korie", str(p), 300, 400, txt, float(txt), (180, 300, 260, 324)))
    m = tmp_path / "receipts.jsonl"
    with open(m, "w", encoding="utf-8") as f:
        for r in rs:
            d = asdict(r)
            d["box"] = list(r.box)
            f.write(json.dumps(d) + chr(10))
    items = tmp_path / "items.jsonl"
    with open(items, "w", encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps({"id": r.id, "dataset": "korie", "expected_total": r.total_value, "reconciled": True}) + chr(10))
    return str(m), str(items), rs


def test_evaluate_rule_check_separates_forged_from_genuine_and_control(tmp_path, monkeypatch):
    import receiptguard.rulecheck as rc

    man, items, rs = _manifest(tmp_path)
    truth = {r.id: r.total_value for r in rs}
    state = {}

    # OCR 대역: 이미지에 실제로 그려진 값을 돌려주는 대신, 호출 순서대로 정답을 알려 주는 가짜.
    # 위조 판별은 patches._variant가 만든 이미지가 아니라 "읽은 값"으로만 하므로,
    # 가짜 OCR은 variant 종류별로 값을 정해 준다.
    def fake_read(img, box, engine="easyocr"):
        rid, kind = state["rid"], state["kind"]
        v = truth[rid] * (1.0 if kind != "forged" else 10.0)
        return v, str(v)

    real_variant = rc._variant

    def spy_variant(receipt, img, kind, rng, realism):
        state["rid"], state["kind"] = receipt.id, kind
        return real_variant(receipt, img, kind, rng, realism)

    monkeypatch.setattr(rc, "read_total_integer", fake_read)
    monkeypatch.setattr(rc, "_variant", spy_variant)
    df = rc.evaluate_rule_check(man, items, ["original"], str(tmp_path / "out"), split="train", seed=0)
    row = df[(df.scenario == "original") & (df.dataset == "all")].iloc[0]
    assert row.n_receipts > 0
    assert row.auc_vs_genuine == 1.0 and row.auc_vs_control == 1.0
    assert row.recall_exact == 1.0 and row.fpr_genuine == 0.0 and row.fpr_control == 0.0
    assert (tmp_path / "out" / "rule_check.csv").exists()


def test_evaluate_rule_check_unreadable_total_is_not_flagged(tmp_path, monkeypatch):
    import receiptguard.rulecheck as rc

    man, items, rs = _manifest(tmp_path)
    monkeypatch.setattr(rc, "read_total_integer", lambda img, box, engine="easyocr": (None, ""))
    df = rc.evaluate_rule_check(man, items, ["original"], str(tmp_path / "out"), split="train", seed=0)
    row = df[df.dataset == "all"].iloc[0]
    assert row.read_ok_rate == 0.0 and row.recall_exact == 0.0 and row.fpr_genuine == 0.0


def test_cord_expected_skips_unexpected_structures_instead_of_crashing():
    from receiptguard.rulecheck import cord_expected

    menu = [{"nm": "a", "cnt": "1", "price": "1,000"}]
    assert cord_expected({"menu": menu, "sub_total": [{"subtotal_price": "1,000"}]}) is None  # 실제 CORD에 있는 형태
    assert cord_expected({"menu": ["문자열 항목"], "sub_total": {}}) is None
    assert cord_expected({"menu": menu, "sub_total": None}) == 1000.0


def test_decide_pass_flag_or_abstain():
    from receiptguard.rulecheck import decide

    assert decide(36000.0, 0.9, 5, 36000.0, tau=0.6) == "pass"      # 기대값과 같게 읽힘
    assert decide(18000.0, 0.8, 5, 36000.0, tau=0.6) == "flag"      # 다른 값으로 안정적으로 읽힘 → 위조 의심
    assert decide(18000.0, 0.4, 5, 36000.0, tau=0.6) == "abstain"   # 읽을 때마다 흔들림 → 보류
    assert decide(None, 0.0, 0, 36000.0, tau=0.6) == "abstain"      # 못 읽음 → 보류
    assert decide(36000.0, 0.3, 5, 36000.0, tau=0.6) == "abstain"   # 기대값이 최빈값이어도 흔들리면 통과로 단정하지 않는다


def test_evaluate_rule_check_multi_flags_stable_forgery_and_abstains_when_noisy(tmp_path, monkeypatch):
    import receiptguard.rulecheck as rc

    man, items, rs = _manifest(tmp_path)
    truth = {r.id: r.total_value for r in rs}
    state = {}
    real_variant = rc._variant

    def spy_variant(receipt, img, kind, rng, realism):
        state["rid"], state["kind"] = receipt.id, kind
        return real_variant(receipt, img, kind, rng, realism)

    def fake_multi(img, box, engine="easyocr", variants=None):
        t, kind = truth[state["rid"]], state["kind"]
        if kind == "forged":
            return [{"value": t * 10, "text": "", "conf": 0.9}] * 7           # 위조: 항상 같은 값으로 읽힘
        if kind == "control":
            return [{"value": t + i, "text": "", "conf": 0.5} for i in range(7)]  # 잡음: 읽을 때마다 다름
        return [{"value": t, "text": "", "conf": 0.9}] * 7                    # 정상: 기대값

    monkeypatch.setattr(rc, "_variant", spy_variant)
    monkeypatch.setattr(rc, "read_total_multi", fake_multi)
    df = rc.evaluate_rule_check_multi(man, items, ["original"], str(tmp_path / "out"), split="train", taus=(0.6,))
    r = df[(df.dataset == "all") & (df.tau == 0.6)].iloc[0]
    assert r.flag_forged == 1.0 and r.flag_genuine == 0.0
    assert r.flag_control == 0.0 and r.abstain_control == 1.0   # 흔들리는 읽기는 위조로 단정하지 않고 보류
    assert r.auc_vs_genuine == 1.0
    assert (tmp_path / "out" / "rule_multi.csv").exists()


def test_build_items_requires_exact_match_not_half_percent_tolerance(tmp_path):
    from receiptguard.rulecheck import build_items_korie

    rs = [Receipt("korie_IMG1", "korie", "x.jpg", 10, 10, "29,500", 29500.0, (0, 0, 5, 5)),
          Receipt("korie_IMG2", "korie", "y.jpg", 10, 10, "29,500", 29500.0, (0, 0, 5, 5))]
    ie = tmp_path / "ie"
    ie.mkdir()
    pd.DataFrame({"image_name": ["IMG1", "IMG2"], "Total Price": [29499.0, 29500.0]}).to_csv(
        ie / "train.bin", index=False, encoding="utf-8")
    by = {r["id"]: r for r in build_items_korie(rs, str(ie))}
    assert by["korie_IMG1"]["reconciled"] is False  # 1원 차이: 반올림인지 위조인지 구분할 수 없어 대상에서 뺀다
    assert by["korie_IMG2"]["reconciled"] is True


def test_evaluate_rule_check_verify_scores_forged_higher_than_genuine_and_control(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("easyocr")
    from easyocr.utils import CTCLabelConverter

    import receiptguard.rulecheck as rc
    from tests.test_verify import CHARS, _peaked_logp

    man, items, rs = _manifest(tmp_path, integer=True)
    truth = {r.id: r.total_value for r in rs}
    conv = CTCLabelConverter(CHARS)
    state = {}
    real_variant = rc._variant

    def spy_variant(receipt, img, kind, rng, realism):
        state["rid"], state["kind"] = receipt.id, kind
        return real_variant(receipt, img, kind, rng, realism)

    class Fake(torch.nn.Module):
        def forward(self, x, text=None):
            v = int(truth[state["rid"]])
            shown = v * 10 if state["kind"] == "forged" else v  # 위조는 화면의 글자가 다르다(총액이 바뀜)
            from tests.test_verify import _peaked_logp as pk
            return pk(f"{shown:,}", conv, T=32).unsqueeze(0).repeat(x.size(0), 1, 1)

    monkeypatch.setattr(rc, "_variant", spy_variant)
    monkeypatch.setattr(rc, "_load_verifier", lambda engine: (Fake(), conv, "cpu"))
    df = rc.evaluate_rule_check_verify(man, items, ["original"], str(tmp_path / "out"), split="train", seed=0)
    r = df[df.dataset == "all"].iloc[0]
    assert r.auc_vs_genuine == 1.0 and r.auc_vs_control == 1.0
    sc = pd.read_csv(tmp_path / "out" / "rule_verify_scores.csv")
    assert sc[sc.kind == "forged"].score.min() > sc[sc.kind != "forged"].score.max()
    assert {"score", "score_min", "score_max", "n_reads"} <= set(sc.columns)
    assert {"box_h", "sharp", "sharp_n"} <= set(sc.columns) and (sc.box_h > 0).all() and (sc.sharp_n >= 0).all()  # 해상도 보정용 품질 지표


def test_verify_ensemble_takes_the_lower_score_of_the_two_readers(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("easyocr")
    from easyocr.utils import CTCLabelConverter

    import receiptguard.rulecheck as rc
    from tests.test_verify import CHARS, _peaked_logp

    man, items, rs = _manifest(tmp_path, integer=True)
    truth = {r.id: r.total_value for r in rs}
    conv = CTCLabelConverter(CHARS)
    state = {}
    real_variant = rc._variant

    def spy_variant(receipt, img, kind, rng, realism):
        state["rid"], state["kind"] = receipt.id, kind
        return real_variant(receipt, img, kind, rng, realism)

    def make(reader_good):
        class Fake(torch.nn.Module):
            def forward(self, x, text=None):
                v = int(truth[state["rid"]])
                kind = state["kind"]
                if kind == "forged":
                    shown = v * 10                      # 두 읽기 모델 모두 위조된 글자를 그대로 읽는다
                else:
                    shown = v if reader_good else v * 7  # 약한 읽기 모델은 정상도 틀리게 읽는다
                return _peaked_logp(f"{shown:,}", conv, T=32).unsqueeze(0).repeat(x.size(0), 1, 1)
        return Fake()

    monkeypatch.setattr(rc, "_variant", spy_variant)
    monkeypatch.setattr(rc, "_load_verifier",
                        lambda engine: (make(engine == "easyocr_ft"), conv, "cpu"))
    df = rc.evaluate_rule_check_verify(man, items, ["original"], str(tmp_path / "out"), split="train", engine="ensemble")
    sc = pd.read_csv(tmp_path / "out" / "rule_verify_scores.csv")
    assert {"score_easyocr", "score_easyocr_ft"} <= set(sc.columns)
    g = sc[sc.kind == "genuine"]
    assert (g.score_easyocr > 3).all() and (g.score_easyocr_ft < 0.5).all()   # 약한 읽기 모델은 정상에도 높은 점수
    assert (g.score < 0.5).all()                                               # 앙상블은 더 낮은 쪽을 따른다
    f = sc[sc.kind == "forged"]
    assert (f.score > 3).all()                                                 # 위조는 둘 다 높아 그대로 높다
    assert df[df.dataset == "all"].iloc[0].auc_vs_genuine == 1.0


def _cord_gt(extra_lines=(), with_etc=False):
    def line(cat, text, box, key=False):
        return {"category": cat, "words": [{"text": "Sub", "is_key": 1, "quad": {"x1": 0, "y1": 0, "x2": 5, "y2": 0, "x3": 5, "y3": 5, "x4": 0, "y4": 5}},
                                           {"text": text, "is_key": 0,
                                            "quad": {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[1], "x3": box[2], "y3": box[3], "x4": box[0], "y4": box[3]}}]}

    lines = [line("menu.price", "75,000", (540, 360, 620, 388)), line("menu.price", "125,000", (534, 388, 620, 414)),
             line("sub_total.tax_price", "20,000", (556, 1026, 648, 1052)), line("total.total_price", "220,000", (418, 1117, 649, 1153))]
    gt = {"menu": [{"nm": "a", "price": "75,000"}, {"nm": "b", "price": "125,000"}],
          "sub_total": {"subtotal_price": "200,000", "tax_price": "20,000"}, "total": {"total_price": "220,000"}}
    if with_etc:
        gt["sub_total"]["etc"] = "-45"
        lines.append(line("sub_total.etc", "-45", (500, 1060, 560, 1080)))
    return {"valid_line": lines + list(extra_lines), "gt_parse": gt}


def test_cord_fields_extracts_item_and_tax_boxes_and_checks_the_sum():
    from receiptguard.rulecheck import cord_fields

    f = cord_fields(_cord_gt())
    assert [x["role"] for x in f] == ["item", "item", "tax"]
    assert f[0]["box"] == [540, 360, 620, 388] and f[2]["text"] == "20,000"


def test_cord_fields_rejects_signed_extras_and_inconsistent_sums():
    from receiptguard.rulecheck import cord_fields

    assert cord_fields(_cord_gt(with_etc=True)) is None          # 부호가 필요한 필드는 숫자 읽기로 다룰 수 없다
    bad = _cord_gt()
    bad["gt_parse"]["menu"][0]["price"] = "70,000"               # 정답 값과 박스 글자의 합이 안 맞으면 제외
    assert cord_fields(bad) is None


def test_expected_from_reads_needs_every_field_stable():
    from receiptguard.rulecheck import expected_from_reads

    stable = [[{"value": 75000.0}] * 7, [{"value": 125000.0}] * 7, [{"value": 20000.0}] * 7]
    assert expected_from_reads(stable, tau=0.6) == (220000.0, True)
    noisy = [[{"value": 75000.0}] * 7, [{"value": 125000.0 + i} for i in range(7)], [{"value": 20000.0}] * 7]
    assert expected_from_reads(noisy, tau=0.6) == (None, False)   # 한 필드라도 흔들리면 기대 총액을 만들 수 없다
    assert expected_from_reads([[{"value": None}] * 7], tau=0.6) == (None, False)


def test_ocr_items_expected_total_is_built_from_reads_and_unstable_fields_abstain(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("easyocr")
    from easyocr.utils import CTCLabelConverter

    import receiptguard.rulecheck as rc
    from tests.test_verify import CHARS, _peaked_logp

    man, items_path, rs = _manifest(tmp_path, integer=True)
    truth = {r.id: r.total_value for r in rs}
    conv = CTCLabelConverter(CHARS)
    rows = []
    for r in rs:
        a = r.total_value - 3000.0
        rows.append({"id": r.id, "dataset": "cord", "expected_total": r.total_value, "reconciled": True,
                     "fields": [{"role": "item", "box": [10, 10, 60, 30], "text": f"{int(a):,}"},
                                {"role": "item", "box": [10, 40, 60, 60], "text": "3,000"}]})
    with open(items_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + chr(10))
    state = {}
    real_variant = rc._variant

    def spy_variant(receipt, img, kind, rng, realism):
        state["rid"], state["kind"] = receipt.id, kind
        return real_variant(receipt, img, kind, rng, realism)

    unstable_id = rs[0].id

    def fake_reads(img, box, engine="easyocr", variants=None):
        rid = state["rid"]
        if list(box)[1] == 10:   # 첫 품목 박스
            if rid == unstable_id:
                return [{"value": truth[rid] - 3000.0 + i, "text": "", "conf": 0.5} for i in range(7)]  # 흔들림
            return [{"value": truth[rid] - 3000.0, "text": "", "conf": 0.9}] * 7
        return [{"value": 3000.0, "text": "", "conf": 0.9}] * 7

    class Fake(torch.nn.Module):
        def forward(self, x, text=None):
            v = int(truth[state["rid"]])
            shown = v * 10 if state["kind"] == "forged" else v
            return _peaked_logp(f"{shown:,}", conv, T=32).unsqueeze(0).repeat(x.size(0), 1, 1)

    monkeypatch.setattr(rc, "_variant", spy_variant)
    monkeypatch.setattr(rc, "read_total_multi", fake_reads)
    monkeypatch.setattr(rc, "_load_verifier", lambda engine: (Fake(), conv, "cpu"))
    df = rc.evaluate_rule_check_ocr_items(man, items_path, ["original"], str(tmp_path / "out"), split="train", seed=0)
    sc = pd.read_csv(tmp_path / "out" / "rule_ocr_items_scores.csv")
    assert {"expected_gt", "expected_ocr", "expected_ok", "expected_match", "score_ocr", "score_gt"} <= set(sc.columns)
    ok = sc[sc.expected_ok]
    assert (ok.expected_ocr == ok.expected_gt).all() and (ok.expected_match).all()
    bad = sc[sc.receipt_id == unstable_id] if unstable_id in set(sc.receipt_id) else sc.iloc[0:0]
    assert (~bad.expected_ok).all() and bad.score_ocr.isna().all()   # 흔들리는 필드가 있으면 보류(NaN)
    g, f = ok[ok.kind == "genuine"], ok[ok.kind == "forged"]
    assert g.score_ocr.max() < f.score_ocr.min()
    s = df[df.dataset == "all"].iloc[0]
    assert 0 < s.coverage <= 1.0 and s.expected_accuracy == 1.0 and s.auc_vs_genuine == 1.0


def test_candidate_sums_cover_item_runs_with_trailing_extras():
    from receiptguard.rulecheck import candidate_sums

    vals = [75000.0, 125000.0, 37000.0, 20000.0]   # 품목 3개 뒤에 세금
    c = candidate_sums(vals)
    assert 237000.0 in c           # 품목 전체
    assert 257000.0 in c           # 품목 전체 + 세금(뒤에 붙은 금액)
    assert 200000.0 in c           # 앞 두 품목
    assert 99999.0 not in c
    assert candidate_sums([]) == set()


def test_candidate_sums_limit_the_number_of_extras_and_amounts():
    from receiptguard.rulecheck import candidate_sums

    vals = [float(1000 * (i + 1)) for i in range(40)]
    c = candidate_sums(vals, max_values=12)
    assert len(c) < 20000   # 금액이 많으면 앞쪽 일부만 써서 후보가 폭발하지 않게 한다


def test_digit_edit_distance_and_near_candidates():
    from receiptguard.rulecheck import digit_edit_distance, near_candidates

    assert digit_edit_distance("36300", "36300") == 0
    assert digit_edit_distance("36300", "6300") == 1      # 한 자리 빠짐
    assert digit_edit_distance("36300", "36800") == 1     # 한 자리 바뀜
    assert digit_edit_distance("1", "999") == 3
    near = near_candidates({36300.0, 99999.0, 36800.0}, "6300", max_dist=1)
    assert near == [36300.0]   # 편집거리 1 이내만 (36800은 2, 99999는 5)
    assert sorted(near_candidates({36300.0, 36800.0}, "6300", max_dist=2)) == [36300.0, 36800.0]

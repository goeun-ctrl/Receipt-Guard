import json
from dataclasses import asdict

import pandas as pd
import pytest
from PIL import Image, ImageDraw

from receiptguard.data import Receipt

torch = pytest.importorskip("torch")
pytest.importorskip("easyocr")
from easyocr.utils import CTCLabelConverter  # noqa: E402

from tests.test_verify import CHARS, _peaked_logp  # noqa: E402


def _manifest(tmp_path, n=12):
    rs = []
    for i in range(n):
        img = Image.new("RGB", (300, 400), (245, 245, 240))
        d = ImageDraw.Draw(img)
        txt = f"{(10 + i) * 1000}"
        d.text((182, 304), txt, fill=(20, 20, 20))
        p = tmp_path / f"r{i}.png"
        img.save(p)
        rs.append(Receipt(f"cord_train_{i}", "cord", str(p), 300, 400, txt, float(txt), (180, 300, 260, 324)))
    m = tmp_path / "receipts.jsonl"
    with open(m, "w", encoding="utf-8") as f:
        for r in rs:
            d = asdict(r)
            d["box"] = list(r.box)
            f.write(json.dumps(d) + chr(10))
    items = tmp_path / "items.jsonl"
    with open(items, "w", encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps({"id": r.id, "dataset": "cord", "expected_total": r.total_value, "reconciled": True}) + chr(10))
    return str(m), str(items), rs


A, B, TOT = (10, 10, 60, 30), (10, 40, 60, 60), (180, 300, 260, 324)


def test_candidate_sums_cover_item_runs_with_trailing_extras():
    from receiptguard.detected import candidate_sums

    c = candidate_sums([75000.0, 125000.0, 37000.0, 20000.0])   # 품목 3개 뒤에 세금
    assert 237000.0 in c and 257000.0 in c and 200000.0 in c and 99999.0 not in c
    assert candidate_sums([]) == set()
    assert len(candidate_sums([float(1000 * (i + 1)) for i in range(40)], max_values=12)) < 20000


def test_digit_edit_distance_and_near_candidates():
    from receiptguard.detected import digit_edit_distance, near_candidates

    assert digit_edit_distance("36300", "36300") == 0 and digit_edit_distance("36300", "6300") == 1
    assert digit_edit_distance("36300", "36800") == 1 and digit_edit_distance("1", "999") == 3
    assert near_candidates({36300.0, 99999.0, 36800.0}, "6300", max_dist=1) == [36300.0]
    assert sorted(near_candidates({36300.0, 36800.0}, "6300", max_dist=2)) == [36300.0, 36800.0]


def _setup(tmp_path, monkeypatch, detect, reads, forged_factor=1000):
    import receiptguard.detected as det

    man, items_path, rs = _manifest(tmp_path)
    truth = {r.id: r.total_value for r in rs}
    conv = CTCLabelConverter(CHARS)
    state = {}
    real_variant = det._variant

    def spy_variant(receipt, img, kind, rng, realism):
        state["rid"], state["kind"] = receipt.id, kind
        return real_variant(receipt, img, kind, rng, realism)

    class Fake(torch.nn.Module):
        def forward(self, x, text=None):
            v = int(truth[state["rid"]])
            shown = v * forged_factor if state["kind"] == "forged" else v
            return _peaked_logp(f"{shown:,}", conv, T=32).unsqueeze(0).repeat(x.size(0), 1, 1)

    monkeypatch.setattr(det, "_variant", spy_variant)
    monkeypatch.setattr(det, "detect_boxes", detect)
    monkeypatch.setattr(det, "read_total_multi", lambda img, box, engine="easyocr", variants=None: reads(state, truth, box))
    monkeypatch.setattr(det, "_load_verifier", lambda engine: (Fake(), conv, "cpu"))
    return det, man, items_path


def test_detected_pipeline_matches_sum_of_detected_amounts_and_flags_forged(tmp_path, monkeypatch):
    def reads(state, truth, box):
        rid = state["rid"]
        if tuple(box) == A:
            return [{"value": truth[rid] - 3000.0, "text": "", "conf": 0.9}] * 7
        if tuple(box) == B:
            return [{"value": 3000.0, "text": "", "conf": 0.9}] * 7
        return [{"value": None, "text": "abc", "conf": 0.2}] * 7  # 글자 줄은 금액이 아니다

    det, man, items_path = _setup(tmp_path, monkeypatch, lambda img, engine="easyocr": [A, B, TOT, (10, 100, 250, 120)], reads)
    df = det.evaluate_rule_check_detected(man, items_path, ["original"], str(tmp_path / "out"), split="train", seed=0)
    sc = pd.read_csv(tmp_path / "out" / "rule_detected_scores.csv")
    assert {"n_tokens", "n_cands", "gt_in_cands", "score", "score_gt"} <= set(sc.columns)
    assert (sc.n_tokens == 2).all() and sc.gt_in_cands.all()        # 총액 자신과 글자 줄은 후보에서 빠진다
    assert sc[sc.kind == "genuine"].score.max() < 1.0
    assert (sc[sc.kind == "forged"].score >= det.NO_MATCH_SCORE).all()  # 크게 바뀐 값은 가까운 후보가 없어 위조 의심 점수
    s = df[df.dataset == "all"].iloc[0]
    assert s.candidate_recall == 1.0 and s.auc_vs_genuine == 1.0


def test_detected_pipeline_without_amount_tokens_abstains(tmp_path, monkeypatch):
    det, man, items_path = _setup(tmp_path, monkeypatch, lambda img, engine="easyocr": [],
                                  lambda state, truth, box: [{"value": None, "text": "", "conf": 0.0}] * 7)
    det.evaluate_rule_check_detected(man, items_path, ["original"], str(tmp_path / "out"), split="train", seed=0)
    sc = pd.read_csv(tmp_path / "out" / "rule_detected_scores.csv")
    assert (sc.n_tokens == 0).all() and sc.score.isna().all()  # 금액을 하나도 못 찾으면 판정 보류(NaN)


def test_one_digit_forgery_scores_above_genuine_even_though_the_true_sum_is_a_near_candidate(tmp_path, monkeypatch):
    def reads(state, truth, box):
        rid = state["rid"]
        if tuple(box) == A:
            return [{"value": truth[rid] - 3000.0, "text": "", "conf": 0.9}] * 7
        if tuple(box) == B:
            return [{"value": 3000.0, "text": "", "conf": 0.9}] * 7
        return [{"value": None, "text": "", "conf": 0.0}] * 7

    det, man, items_path = _setup(tmp_path, monkeypatch, lambda img, engine="easyocr": [A, B, TOT], reads, forged_factor=10)
    df = det.evaluate_rule_check_detected(man, items_path, ["original"], str(tmp_path / "out"), split="train", seed=0)
    sc = pd.read_csv(tmp_path / "out" / "rule_detected_scores.csv")
    f, g = sc[sc.kind == "forged"].score, sc[sc.kind == "genuine"].score
    assert f.min() > g.max() + 1.0 and f.max() < det.NO_MATCH_SCORE   # 진짜 합계가 가까운 후보로 잡혀 우도로 가려진다
    assert df[df.dataset == "all"].iloc[0].auc_vs_genuine == 1.0

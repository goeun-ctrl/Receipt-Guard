"""필드 위치까지 OCR로 찾는 규칙 검사 평가.

총액 위쪽에서 검출한 금액 상자를 읽고, 그 합으로 만들 수 있는 후보 총액(연속한 구간의 합 + 뒤쪽 금액 최대 2개)과
읽은 총액을 비교한다. 상자의 역할(품목/세금/봉사료)은 따지지 않으므로 영수증 형식이 달라도 쓸 수 있다.
총액 상자의 위치는 정답을 쓴다(실제 앱에서는 총액 위치도 찾아야 한다).
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np
import pandas as pd

from .degrade import apply_scenario, scale_box
from .evaluate import _auc, _test_receipts
from .ocr import VARIANTS, consensus, crop_total, detect_boxes, integer_from_text, read_total_multi
from .patches import KIND_ORDER, _variant
from .rulecheck import _load_verifier, candidate_sums, digit_edit_distance, near_candidates  # noqa: F401
from .verify import min_candidate_score, score_from_logp, sharpness_normalized, verify_crop_logps

NO_MATCH_SCORE = 60.0  # 읽은 총액과 가까운 후보가 하나도 없을 때의 점수(위조 의심 쪽 상한)


def _amount_tokens(deg, boxes, total_box, engine, variants, tau_field, min_value=100.0):
    """총액 상자보다 위에 있는 상자들을 읽어 금액 값만 위에서 아래 순서로 돌려준다."""
    top = total_box[1]
    above = [b for b in boxes if b[3] <= top + 2]
    values = []
    for b in sorted(above, key=lambda b: (b[1] + b[3]) / 2):
        mode, share, n = consensus(read_total_multi(deg, b, engine, variants))
        if n and mode is not None and share >= tau_field and mode >= min_value:
            values.append(float(mode))
    return values


def evaluate_rule_check_detected(manifest_path: str, items_path: str, scenarios: list, out_dir: str,
                                 engine: str = "easyocr_ft", split: str = "test", seed: int = 0,
                                 realism: str = "blended", limit: int | None = None, tau_field: float = 0.6,
                                 variants=VARIANTS, max_dist: int = 2) -> pd.DataFrame:
    """점수 = 읽은 총액과 편집 거리 max_dist 이내인 후보들 중 가장 잘 맞는 후보의 불일치 점수.
    가까운 후보가 없으면 NO_MATCH_SCORE, 금액을 하나도 못 찾으면 NaN(판정 보류).
    score_gt는 같은 영수증에서 정답 총액(품목 합계)을 기대값으로 쓴 점수로 비교용이다."""
    os.makedirs(out_dir, exist_ok=True)
    with open(items_path, encoding="utf-8") as f:
        items = {d["id"]: d for d in (json.loads(l) for l in f if l.strip())}
    receipts = [r for r in _test_receipts(manifest_path, split, seed)
                if r.id in items and items[r.id]["reconciled"]][:limit]
    model, conv, dev = _load_verifier(engine)
    rows = []
    for scenario in scenarios:
        for r in receipts:
            img = r.load_image()
            exp_gt = items[r.id]["expected_total"]
            cands, values = None, []
            for kind in KIND_ORDER:
                rng = np.random.default_rng([seed, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
                src, box, _ = _variant(r, img, kind, rng, realism)
                deg = apply_scenario(src, scenario)
                sbox = scale_box(box, scenario, img.size)
                if cands is None:  # 금액 상자는 세 종류에서 같으므로 정상본에서 한 번만 찾고 읽는다
                    values = _amount_tokens(deg, detect_boxes(deg, engine), sbox, engine, variants, tau_field)
                    cands = candidate_sums(values)
                crops = [crop_total(deg, sbox, sc_, dx, py) for sc_, dx, py in variants]
                logps = verify_crop_logps(model, conv, crops, device=dev)
                per, per_gt = [], []
                for lp in logps:
                    per_gt.append(score_from_logp(lp, exp_gt, conv))
                    if not cands:
                        continue
                    text = conv.decode_greedy(lp.argmax(1).cpu().numpy(), [lp.size(0)])[0]
                    v = integer_from_text(text)
                    near = near_candidates(cands, str(int(v)) if v is not None else "", max_dist)
                    s_ = min_candidate_score(lp, near, conv) if near else None
                    per.append(NO_MATCH_SCORE if s_ is None else s_)
                rows.append({"scenario": scenario, "receipt_id": r.id, "dataset": r.dataset, "kind": kind,
                             "label": int(kind == "forged"), "expected_gt": exp_gt, "n_tokens": len(values),
                             "n_cands": len(cands), "gt_in_cands": bool(exp_gt in cands),
                             "score": float(np.median(per)) if per else float("nan"),
                             "score_gt": float(np.median(per_gt)), "box_h": float(sbox[3] - sbox[1]),
                             "sharp_n": sharpness_normalized(crops[0])})
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(out_dir, "rule_detected_scores.csv"), index=False)
    out = []
    for scenario, g in sc.groupby("scenario", sort=False):
        for ds, h in [("all", g)] + [(d, g[g.dataset == d]) for d in sorted(g.dataset.unique())]:
            fo = h[h.kind == "forged"]
            cov = h[h.score.notna()]
            gf, cf = cov[cov.kind.isin(["genuine", "forged"])], cov[cov.kind.isin(["control", "forged"])]
            out.append({"scenario": scenario, "dataset": ds, "n_receipts": int(len(fo)),
                        "coverage": float(fo.score.notna().mean()), "candidate_recall": float(fo.gt_in_cands.mean()),
                        "mean_cands": float(fo.n_cands.mean()),
                        "auc_vs_genuine": _auc(gf.label, gf.score) if len(gf) else float("nan"),
                        "auc_vs_control": _auc(cf.label, cf.score) if len(cf) else float("nan")})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(out_dir, "rule_detected.csv"), index=False)
    return df

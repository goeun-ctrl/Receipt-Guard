"""규칙 기반 일관성 검사: OCR로 읽은 총액이 품목 합계(+세금·봉사료−할인)와 맞는지 본다.

위조는 이미지의 총액만 바꾸므로 품목 합계와 어긋난다. 같은 숫자를 다시 그린 정상본(대조군)은 값이 같아 걸리지 않는다.
즉 '글자를 다시 그린 흔적'이 아니라 '값이 맞는가'를 보므로 지름길 문제를 우회한다.
전제: 품목 금액은 정답 데이터를 쓴다(품목을 완벽히 읽었을 때의 상한). 총액만 실제 OCR로 읽는다.
"""
from __future__ import annotations

import glob
import json
import os
import zlib

import numpy as np
import pandas as pd

from .data import load_manifest, parse_amount
from .degrade import apply_scenario, scale_box
from .evaluate import _auc, _test_receipts
from .ocr import VARIANTS, consensus, crop_total, read_total_integer, read_total_multi
from .verify import sharpness, sharpness_normalized, verify_crop_scores
from .patches import KIND_ORDER, _variant

RECONCILE_TOL = 0.005  # 판정 허용 오차(상대). 대상 선정은 아래처럼 정확히 같은 영수증만 쓴다
SCORE_CAP = 10.0


def _signed(x):
    """문자열이면 부호를 살린 금액, 그 외(리스트 등)는 None."""
    if not isinstance(x, str):
        return None
    v = parse_amount(x)
    if v is None:
        return None
    return -v if x.strip().startswith("-") else v


def cord_expected(gt_parse: dict):
    """CORD 정답에서 기대 총액 = 품목 합계 + 봉사료 + 세금 + 기타 − 할인. 계산할 수 없으면 None."""
    menu = gt_parse.get("menu")
    if isinstance(menu, dict):
        menu = [menu]
    if not menu:
        return None
    total = 0.0
    for m in menu:
        p = _signed(m.get("price")) if isinstance(m, dict) else None
        if p is None:
            return None
        total += p
    sub = gt_parse.get("sub_total") or {}
    if not isinstance(sub, dict):  # 실제 CORD에는 sub_total이 리스트인 영수증이 있다 → 구조를 모르니 제외
        return None
    for key, sign in (("service_price", 1), ("tax_price", 1), ("etc", 1)):
        v = _signed(sub.get(key))
        if v is not None:
            total += sign * v
    d = _signed(sub.get("discount_price"))
    if d is not None:
        total -= abs(d)
    return float(total)


def korie_expected(total_prices: pd.Series):
    """KORIE 품목별 Total Price의 합. 비어 있거나 빠진 값이 있으면 None."""
    s = pd.to_numeric(total_prices, errors="coerce")
    if len(s) == 0 or s.isna().any():
        return None
    return float(s.sum())


def _row(r, expected):
    # 정답 품목 합계가 총액과 정확히 같을 때만 대상으로 쓴다: 1~3원 차이는 반올림인지 위조인지 구분할 수 없다
    ok = r.total_value > 0 and abs(expected - r.total_value) < 0.5
    return {"id": r.id, "dataset": r.dataset, "expected_total": float(expected), "reconciled": bool(ok)}


FIELD_ROLES = {"menu.price": "item", "sub_total.tax_price": "tax", "sub_total.service_price": "service"}


def cord_fields(gt: dict):
    """기대 총액을 이루는 금액 필드(품목, 세금, 봉사료)의 위치와 글자. 정답 합계가 맞지 않거나, 부호가 필요한 필드
    (etc, 할인)가 있으면 None. 숫자만 읽는 구조로는 부호를 다룰 수 없어 제외한다."""
    parse = gt.get("gt_parse", {})
    sub = parse.get("sub_total")
    if isinstance(sub, dict) and any(k in sub for k in ("etc", "discount_price")):
        return None
    fields = []
    for line in gt.get("valid_line", []):
        role = FIELD_ROLES.get(line.get("category"))
        words = [w for w in line.get("words", []) if not w.get("is_key", 0)]
        if not role or not words:
            continue
        xs = [w["quad"][k] for w in words for k in ("x1", "x2", "x3", "x4")]
        ys = [w["quad"][k] for w in words for k in ("y1", "y2", "y3", "y4")]
        fields.append({"role": role, "box": [min(xs), min(ys), max(xs), max(ys)],
                       "text": " ".join(w["text"] for w in words)})
    expected = cord_expected(parse)
    vals = [parse_amount(f["text"]) for f in fields]
    if expected is None or not fields or any(v is None for v in vals):
        return None
    return fields if abs(sum(vals) - expected) < 0.5 else None


def expected_from_reads(reads_per_field: list, tau: float = 0.6):
    """필드별 읽기 결과([{value}...] 목록)의 합의값을 더해 기대 총액을 만든다. 한 필드라도 못 읽었거나
    합의 비율이 tau보다 낮으면 (None, False)."""
    total = 0.0
    for reads in reads_per_field:
        mode, share, n = consensus(reads)
        if n == 0 or mode is None or share < tau:
            return None, False
        total += mode
    return float(total), True


def build_items_korie(receipts, ie_dir: str) -> list:
    frames = [pd.read_csv(p, encoding="utf-8") for p in sorted(glob.glob(os.path.join(ie_dir, "*.bin")))]
    if not frames:
        return []
    items = pd.concat(frames, ignore_index=True)
    by = {name: korie_expected(g["Total Price"]) for name, g in items.groupby("image_name")}
    rows = []
    for r in receipts:
        if r.dataset != "korie":
            continue
        exp = by.get(r.id.split("_", 1)[1])
        if exp is not None:
            rows.append(_row(r, exp))
    return rows


def build_items_cord(receipts) -> list:
    """CORD 정답(Hugging Face cord-v2)에서 기대 총액을 만든다. 영수증 id는 cord_{split}_{index}."""
    from datasets import Image as HFImage
    from datasets import load_dataset

    cache, rows = {}, []
    for r in receipts:
        if r.dataset != "cord":
            continue
        _, sp, i = r.id.split("_")
        if sp not in cache:
            cache[sp] = load_dataset("naver-clova-ix/cord-v2", split=sp).cast_column("image", HFImage(decode=False))
        full = json.loads(cache[sp][int(i)]["ground_truth"])
        exp = cord_expected(full["gt_parse"])
        if exp is not None:
            row = _row(r, exp)
            fields = cord_fields(full)
            if fields is not None:
                row["fields"] = fields  # 값을 정답 대신 읽기 모델로 읽는 실험에 쓴다
            rows.append(row)
    return rows


def build_items(manifest_path: str, korie_ie_dir: str, out_path: str) -> dict:
    rs = load_manifest(manifest_path)
    rows = build_items_korie(rs, korie_ie_dir) + build_items_cord(rs)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + chr(10))
    return {d: (sum(1 for x in rows if x["dataset"] == d and x["reconciled"]),
                sum(1 for x in rows if x["dataset"] == d)) for d in ("cord", "korie")}


def mismatch_score(read_value, expected: float) -> float:
    """읽은 총액과 기대 총액의 상대 차이. 읽지 못하면 검증할 수 없으므로 0(의심하지 않음)."""
    if read_value is None or expected <= 0:
        return 0.0
    return float(min(abs(float(read_value) - expected) / expected, SCORE_CAP))


def _metrics(g: pd.DataFrame) -> dict:
    ge, co, fo = (g[g.kind == k] for k in ("genuine", "control", "forged"))
    gf, cf = pd.concat([ge, fo]), pd.concat([co, fo])
    flag = lambda d, t: float((d.score > t).mean()) if len(d) else float("nan")
    return {"n_receipts": int(fo.shape[0]), "read_ok_rate": float(g.read_ok.mean()),
            "auc_vs_genuine": _auc(gf.label, gf.score) if len(ge) and len(fo) else float("nan"),
            "auc_vs_control": _auc(cf.label, cf.score) if len(co) and len(fo) else float("nan"),
            "recall_exact": flag(fo, 0.0), "recall_tol": flag(fo, RECONCILE_TOL),
            "fpr_genuine": flag(ge, 0.0), "fpr_control": flag(co, 0.0),
            "fpr_genuine_tol": flag(ge, RECONCILE_TOL), "fpr_control_tol": flag(co, RECONCILE_TOL)}


def evaluate_rule_check(manifest_path: str, items_path: str, scenarios: list, out_dir: str, engine: str = "easyocr",
                        split: str = "test", seed: int = 0, realism: str = "blended",
                        limit: int | None = None) -> pd.DataFrame:
    """시나리오 × 데이터셋별로 '읽은 총액 ≠ 품목 합계' 규칙의 탐지력을 잰다(정상·대조군·위조 각 1건씩)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(items_path, encoding="utf-8") as f:
        items = {d["id"]: d for d in (json.loads(l) for l in f if l.strip())}
    receipts = [r for r in _test_receipts(manifest_path, split, seed)
                if r.id in items and items[r.id]["reconciled"]][:limit]
    rows = []
    for scenario in scenarios:
        for r in receipts:
            img = r.load_image()
            exp = items[r.id]["expected_total"]
            for kind in KIND_ORDER:
                rng = np.random.default_rng([seed, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
                src, box, _ = _variant(r, img, kind, rng, realism)
                deg = apply_scenario(src, scenario)
                v, _ = read_total_integer(deg, scale_box(box, scenario, img.size), engine)
                rows.append({"scenario": scenario, "receipt_id": r.id, "dataset": r.dataset, "kind": kind,
                             "label": int(kind == "forged"), "read_value": v, "expected": exp,
                             "read_ok": v is not None, "score": mismatch_score(v, exp)})
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(out_dir, "rule_scores.csv"), index=False)
    out = []
    for scenario, g in sc.groupby("scenario", sort=False):
        for ds, h in [("all", g)] + [(d, g[g.dataset == d]) for d in sorted(g.dataset.unique())]:
            out.append({"scenario": scenario, "dataset": ds, **_metrics(h)})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(out_dir, "rule_check.csv"), index=False)
    return df


def decide(mode_value, mode_share: float, n_valid: int, expected: float, tau: float = 0.6) -> str:
    """'pass'(기대값과 같게 안정적으로 읽힘), 'flag'(다른 값으로 안정적으로 읽힘 → 위조 의심), 'abstain'(못 읽었거나 읽을 때마다 흔들림)."""
    if n_valid == 0 or mode_value is None or mode_share < tau:
        return "abstain"  # 통과든 위조 의심이든, 안정적으로 읽혔을 때만 판정한다
    return "pass" if mode_value == expected else "flag"


def _multi_metrics(g: pd.DataFrame, tau: float) -> dict:
    d = g.assign(decision=[decide(r.mode_value if pd.notna(r.mode_value) else None, r.mode_share, int(r.n_valid),
                                  r.expected, tau) for r in g.itertuples()])
    out = {"n_receipts": int((d.kind == "forged").sum()), "tau": tau}
    for k in ("genuine", "control", "forged"):
        x = d[d.kind == k]
        for name in ("flag", "abstain", "pass"):
            out[f"{name}_{k}"] = float((x.decision == name).mean()) if len(x) else float("nan")
        dec = x[x.decision != "abstain"]  # 판정한 것만 놓고 본 오탐/적발률
        out[f"flag_decided_{k}"] = float((dec.decision == "flag").mean()) if len(dec) else float("nan")
    gf, cf = d[d.kind.isin(["genuine", "forged"])], d[d.kind.isin(["control", "forged"])]
    out["auc_vs_genuine"] = _auc(gf.label, gf.soft_score) if len(gf) else float("nan")
    out["auc_vs_control"] = _auc(cf.label, cf.soft_score) if (d.kind == "control").any() else float("nan")
    return out


def evaluate_rule_check_multi(manifest_path: str, items_path: str, scenarios: list, out_dir: str,
                              engine: str = "easyocr", split: str = "test", seed: int = 0,
                              realism: str = "blended", limit: int | None = None,
                              taus=(0.5, 0.6, 0.8, 1.0)) -> pd.DataFrame:
    """총액을 여러 번 읽어 합의(최빈값과 그 비율)로 판정한다. soft_score = 유효 읽기 중 기대값과 다른 읽기의 비율."""
    os.makedirs(out_dir, exist_ok=True)
    with open(items_path, encoding="utf-8") as f:
        items = {d["id"]: d for d in (json.loads(l) for l in f if l.strip())}
    receipts = [r for r in _test_receipts(manifest_path, split, seed)
                if r.id in items and items[r.id]["reconciled"]][:limit]
    rows = []
    for scenario in scenarios:
        for r in receipts:
            img = r.load_image()
            exp = items[r.id]["expected_total"]
            for kind in KIND_ORDER:
                rng = np.random.default_rng([seed, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
                src, box, _ = _variant(r, img, kind, rng, realism)
                deg = apply_scenario(src, scenario)
                reads = read_total_multi(deg, scale_box(box, scenario, img.size), engine)
                mv, ms, nv = consensus(reads)
                vals = [x["value"] for x in reads if x["value"] is not None]
                confs = [x["conf"] for x in reads if x.get("conf") is not None]
                rows.append({"scenario": scenario, "receipt_id": r.id, "dataset": r.dataset, "kind": kind,
                             "label": int(kind == "forged"), "expected": exp, "mode_value": mv, "mode_share": ms,
                             "n_valid": nv, "mean_conf": float(np.mean(confs)) if confs else float("nan"),
                             "soft_score": float(np.mean([v != exp for v in vals])) if vals else 0.0})
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(out_dir, "rule_multi_scores.csv"), index=False)
    out = []
    for scenario, g in sc.groupby("scenario", sort=False):
        for ds, h in [("all", g)] + [(d, g[g.dataset == d]) for d in sorted(g.dataset.unique())]:
            for tau in taus:
                out.append({"scenario": scenario, "dataset": ds, **_multi_metrics(h, tau)})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(out_dir, "rule_multi.csv"), index=False)
    return df


def _load_verifier(engine: str):
    """(인식 모델, 변환기, 장치). 평가와 같은 읽기 모델을 쓴다."""
    from . import ocr

    rd = ocr._reader(engine)
    dev = "cuda" if ocr._use_gpu() else "cpu"
    return rd.recognizer, rd.converter, dev


def evaluate_rule_check_verify(manifest_path: str, items_path: str, scenarios: list, out_dir: str,
                               engine: str = "easyocr_ft", split: str = "test", seed: int = 0,
                               realism: str = "blended", limit: int | None = None,
                               variants=VARIANTS) -> pd.DataFrame:
    """확률 기반 검증 점수(기대 총액이 이미지와 맞지 않는 정도)를 정상·대조군·위조 각각에 대해 계산한다.
    점수는 여러 크롭 점수의 중앙값(score), 최솟값(score_min), 최댓값(score_max). 판정 임계값은 밖에서 정한다."""
    os.makedirs(out_dir, exist_ok=True)
    with open(items_path, encoding="utf-8") as f:
        items = {d["id"]: d for d in (json.loads(l) for l in f if l.strip())}
    receipts = [r for r in _test_receipts(manifest_path, split, seed)
                if r.id in items and items[r.id]["reconciled"]][:limit]
    engines = ["easyocr", "easyocr_ft"] if engine == "ensemble" else [engine]  # 앙상블: 두 읽기 모델 중 낮은 점수를 쓴다
    verifiers = [(e, *_load_verifier(e)) for e in engines]
    rows = []
    for scenario in scenarios:
        for r in receipts:
            img = r.load_image()
            exp = items[r.id]["expected_total"]
            for kind in KIND_ORDER:
                rng = np.random.default_rng([seed, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
                src, box, _ = _variant(r, img, kind, rng, realism)
                deg = apply_scenario(src, scenario)
                sbox = scale_box(box, scenario, img.size)
                crops = [crop_total(deg, sbox, sc_, dx, py) for sc_, dx, py in variants]
                per = {e: verify_crop_scores(model, conv, crops, exp, device=dev) for e, model, conv, dev in verifiers}
                s = np.min(np.array(list(per.values())), axis=0)  # 크롭마다 읽기 모델 점수의 최솟값
                rows.append({"scenario": scenario, "receipt_id": r.id, "dataset": r.dataset, "kind": kind,
                             "label": int(kind == "forged"), "expected": exp, "n_reads": len(s),
                             "score": float(np.median(s)), "score_min": float(np.min(s)), "score_max": float(np.max(s)),
                             **({f"score_{e}": float(np.median(v)) for e, v in per.items()} if len(per) > 1 else {}),
                             "box_h": float(sbox[3] - sbox[1]), "sharp": sharpness(crops[0]),
                             "sharp_n": sharpness_normalized(crops[0])})
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(out_dir, "rule_verify_scores.csv"), index=False)
    out = []
    for scenario, g in sc.groupby("scenario", sort=False):
        for ds, h in [("all", g)] + [(d, g[g.dataset == d]) for d in sorted(g.dataset.unique())]:
            gf, cf = h[h.kind.isin(["genuine", "forged"])], h[h.kind.isin(["control", "forged"])]
            out.append({"scenario": scenario, "dataset": ds, "n_receipts": int((h.kind == "forged").sum()),
                        "auc_vs_genuine": _auc(gf.label, gf.score), "auc_vs_control": _auc(cf.label, cf.score)})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(out_dir, "rule_verify.csv"), index=False)
    return df


def evaluate_rule_check_ocr_items(manifest_path: str, items_path: str, scenarios: list, out_dir: str,
                                  engine: str = "easyocr_ft", split: str = "test", seed: int = 0,
                                  realism: str = "blended", limit: int | None = None, tau_field: float = 0.6,
                                  variants=VARIANTS) -> pd.DataFrame:
    """기대 총액을 정답 대신 읽기 모델로 읽은 품목·세금·봉사료 금액의 합으로 만든다(필드 위치는 정답 박스).
    한 필드라도 읽기가 흔들리면 기대 총액을 만들 수 없어 판정을 보류한다(score_ocr = NaN).
    score_gt는 같은 영수증에서 정답 품목 합계를 쓴 점수로, 둘을 비교하면 '품목을 읽어야 하는' 비용이 보인다."""
    os.makedirs(out_dir, exist_ok=True)
    with open(items_path, encoding="utf-8") as f:
        items = {d["id"]: d for d in (json.loads(l) for l in f if l.strip())}
    receipts = [r for r in _test_receipts(manifest_path, split, seed)
                if r.id in items and items[r.id]["reconciled"] and items[r.id].get("fields")][:limit]
    model, conv, dev = _load_verifier(engine)
    rows = []
    for scenario in scenarios:
        for r in receipts:
            img = r.load_image()
            exp_gt = items[r.id]["expected_total"]
            field_reads = None
            for kind in KIND_ORDER:
                rng = np.random.default_rng([seed, 1, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
                src, box, _ = _variant(r, img, kind, rng, realism)
                deg = apply_scenario(src, scenario)
                if field_reads is None:  # 필드 영역은 세 종류에서 같으므로 정상본에서 한 번만 읽는다
                    field_reads = [read_total_multi(deg, scale_box(f["box"], scenario, img.size), engine, variants)
                                   for f in items[r.id]["fields"]]
                    exp_ocr, ok = expected_from_reads(field_reads, tau_field)
                sbox = scale_box(box, scenario, img.size)
                crops = [crop_total(deg, sbox, sc_, dx, py) for sc_, dx, py in variants]
                s_gt = float(np.median(verify_crop_scores(model, conv, crops, exp_gt, device=dev)))
                s_ocr = float(np.median(verify_crop_scores(model, conv, crops, exp_ocr, device=dev))) if ok else float("nan")
                rows.append({"scenario": scenario, "receipt_id": r.id, "dataset": r.dataset, "kind": kind,
                             "label": int(kind == "forged"), "expected_gt": exp_gt,
                             "expected_ocr": exp_ocr if ok else float("nan"), "expected_ok": bool(ok),
                             "expected_match": bool(ok and exp_ocr == exp_gt), "n_fields": len(field_reads),
                             "score_gt": s_gt, "score_ocr": s_ocr, "box_h": float(sbox[3] - sbox[1]),
                             "sharp_n": sharpness_normalized(crops[0])})
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(out_dir, "rule_ocr_items_scores.csv"), index=False)
    out = []
    for scenario, g in sc.groupby("scenario", sort=False):
        fo = g[g.kind == "forged"]
        cov = g[g.expected_ok]
        gf, cf = cov[cov.kind.isin(["genuine", "forged"])], cov[cov.kind.isin(["control", "forged"])]
        out.append({"scenario": scenario, "dataset": "all", "n_receipts": int(len(fo)),
                    "coverage": float(fo.expected_ok.mean()),
                    "expected_accuracy": float(fo.expected_match.sum() / max(fo.expected_ok.sum(), 1)),
                    "expected_exact_overall": float(fo.expected_match.mean()),
                    "auc_vs_genuine": _auc(gf.label, gf.score_ocr) if len(gf) else float("nan"),
                    "auc_vs_control": _auc(cf.label, cf.score_ocr) if len(cf) else float("nan"),
                    "auc_vs_control_gt_same_subset": _auc(cf.label, cf.score_gt) if len(cf) else float("nan")})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(out_dir, "rule_ocr_items.csv"), index=False)
    return df


def candidate_sums(values: list, max_values: int = 12, max_extras: int = 2) -> set:
    """위에서 아래 순서로 읽은 금액들로 만들 수 있는 '기대 총액' 후보.
    연속한 구간의 합(품목 전체, 앞쪽 일부 등)과, 그 뒤에 나오는 금액을 최대 max_extras개 더한 값(세금·봉사료).
    역할을 따지지 않으므로 영수증 형식이 달라도 쓸 수 있다. 금액이 많으면 앞쪽 max_values개만 쓴다."""
    v = [float(x) for x in values[:max_values] if x is not None]
    n = len(v)
    out = set()
    for i in range(n):
        acc = 0.0
        for j in range(i, n):
            acc += v[j]
            out.add(acc)
            rest = v[j + 1:]
            for k in range(len(rest)):
                out.add(acc + rest[k])
                if max_extras >= 2:
                    for l in range(k + 1, len(rest)):
                        out.add(acc + rest[k] + rest[l])
    return out


def digit_edit_distance(a: str, b: str) -> int:
    """두 숫자열의 편집 거리(삽입·삭제·교체 각 1)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def near_candidates(cands, read_digits: str, max_dist: int = 2) -> list:
    """읽은 숫자열과 편집 거리 max_dist 이내인 후보 값들."""
    return sorted(c for c in cands if digit_edit_distance(str(int(round(c))), read_digits) <= max_dist)

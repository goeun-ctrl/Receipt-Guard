"""ReceiptGuard 데모: 영수증 이미지를 올리면 읽은 총액, 위조 확률, 의심 영역, 처리 시간을 보여준다."""
from __future__ import annotations

import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from PIL import Image, ImageDraw  # noqa: E402

from receiptguard.models import MODEL_NAMES, score_receipt
from receiptguard.ocr import locate_total_from_ocr, ocr_image, read_total

WEIGHTS_DIR = os.environ.get("RECEIPTGUARD_WEIGHTS", os.path.join(os.path.dirname(__file__), "results", "weights"))
THRESHOLD = float(os.environ.get("RECEIPTGUARD_THRESHOLD", "0.5"))
_PREDICTORS: dict = {}


def get_threshold(name: str) -> float:
    """평가에서 '원본' 시나리오의 FPR 5%로 정한 모델별 운영 임계값(thresholds.json). 없으면 기본값."""
    path = os.path.join(WEIGHTS_DIR, "thresholds.json")
    try:
        with open(path, encoding="utf-8") as f:
            return float(json.load(f)[name])
    except (OSError, KeyError, ValueError, TypeError):
        return THRESHOLD


def _weight_path(name: str) -> str:
    return os.path.join(WEIGHTS_DIR, "classical.pkl" if name == "classical" else f"{name}.pt")


def available_models() -> list:
    return [n for n in MODEL_NAMES if os.path.exists(_weight_path(n))]


def get_predictor(name: str):
    """학습된 가중치를 한 번만 불러와 PIL 패치 리스트 → 위조 확률 함수를 돌려준다."""
    if name not in _PREDICTORS:
        path = _weight_path(name)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        if name == "classical":
            from receiptguard.train import load_classical

            _PREDICTORS[name] = load_classical(path).predict_proba
        else:
            from receiptguard.train import load_model, make_predict_fn

            _PREDICTORS[name] = make_predict_fn(load_model(name, path))
    return _PREDICTORS[name]


def _to_image(image):
    if image is None:
        return None, "이미지를 올려 주세요."
    if isinstance(image, Image.Image):
        return image.convert("RGB"), ""
    try:
        data = image if isinstance(image, (bytes, bytearray)) else open(image, "rb").read()
        return Image.open(io.BytesIO(data)).convert("RGB"), ""
    except Exception:
        return None, "이미지 파일을 읽을 수 없습니다."


def analyze(image, model_name: str, ocr_fn=None, box=None, read_fn=None) -> dict:
    """box를 알면(예시 영수증 등) 전체 OCR을 건너뛰고 총액 영역만 읽는다. 모르면 전체 OCR로 총액을 찾는다."""
    t0 = time.perf_counter()
    out = {"ok": False, "message": "", "total": None, "fraud_prob": None, "overlay": None, "ms": 0.0}

    def done(msg, **kw):
        out.update(kw, message=msg, ms=(time.perf_counter() - t0) * 1000 + 1e-6)
        return out

    img, err = _to_image(image)
    if img is None:
        return done(err)
    total, note = None, ""
    if box is not None:
        box = tuple(int(v) for v in box)
        try:
            total, _ = (read_fn or read_total)(img, box)
        except Exception as e:
            return done(f"OCR을 실행할 수 없습니다: {e}")
        if total is None:
            note = " 총액 숫자를 읽지 못했지만 위조 확률은 계산했습니다."
    else:
        try:
            results = (ocr_fn or ocr_image)(img)
        except Exception as e:
            return done(f"OCR을 실행할 수 없습니다: {e}")
        found = locate_total_from_ocr(results)
        if found is None:
            return done("총액을 찾지 못했습니다. 더 선명한 사진으로 다시 시도하거나 예시 영수증을 선택해 주세요.")
        box, total = found
        note = " (총액 위치는 자동 탐색이라 틀릴 수 있으니 붉은/초록 박스가 총액인지 확인하세요.)"
    try:
        predict = get_predictor(model_name)
    except FileNotFoundError:
        return done(f"'{model_name}' 모델의 가중치가 없습니다. 먼저 노트북에서 학습해 주세요.",
                    total=None if total is None else float(total))
    try:
        prob = score_receipt(predict, img, box)
    except Exception as e:
        return done(f"모델을 실행할 수 없습니다(가중치 파일 확인 필요): {e}",
                    total=None if total is None else float(total))
    thr = get_threshold(model_name)
    overlay = img.copy()
    color = (220, 30, 30) if prob >= thr else (30, 150, 60)
    ImageDraw.Draw(overlay).rectangle(box, outline=color, width=max(2, img.width // 200))
    verdict = "위조 의심" if prob >= thr else "정상으로 판단"
    return done(f"{verdict} (위조 확률 {prob:.0%}).{note}".replace(").(", ")."), ok=True,
                total=None if total is None else float(total), fraud_prob=float(prob), overlay=overlay)


def sample_receipts(manifest_path: str | None = None, limit: int = 6) -> list:
    """총액 위치를 아는 예시 영수증(테스트 분할). 매니페스트가 없으면 빈 리스트."""
    from receiptguard.data import assign_splits, load_manifest

    path = manifest_path or os.environ.get("RECEIPTGUARD_MANIFEST", os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "manifest", "receipts.jsonl"))
    if not os.path.exists(path):
        return []
    rs = load_manifest(path)
    sp = assign_splits(rs, seed=0)
    test = [r for r in rs if sp[r.id] == "test"] or rs
    return test[:limit]


def sample_variants(receipt) -> list:
    """예시 영수증의 (이름, 이미지, 총액 박스): 원본(정상)과 총액을 한 자리 고친 위조본. 항상 같은 결과."""
    import zlib

    import numpy as np

    from receiptguard.forge import forge_total

    img = receipt.load_image()
    rng = np.random.default_rng(zlib.crc32(receipt.id.encode()))
    f = forge_total(img, receipt.box, receipt.total_text, "digit_swap", "blended", rng)
    return [("정상", img, tuple(receipt.box)), ("위조", f.image, f.box)]


def build_demo():
    import gradio as gr

    models = available_models() or ["classical"]
    samples = {f"{r.id} · {name}": (r, name) for r in sample_receipts() for name in ("정상", "위조")}
    none = "(직접 업로드, 총액 자동 탐색: 느리고 틀릴 수 있음)"

    def run(image, model_name, sample_id):
        if sample_id in samples:
            r, name = samples[sample_id]
            _, im, box = next(v for v in sample_variants(r) if v[0] == name)
            res = analyze(im, model_name, box=box)
        else:
            res = analyze(image, model_name)
        total = f"{res['total']:,.2f}" if res["total"] is not None else "-"
        prob = res["fraud_prob"] if res["fraud_prob"] is not None else 0.0
        return res["overlay"], total, {"위조 확률": prob}, f"{res['ms']:.0f} ms", res["message"]

    with gr.Blocks(title="ReceiptGuard") as demo:
        gr.Markdown("# ReceiptGuard\n영수증 총액이 변조되었는지 확인합니다. 예시 영수증은 총액 위치를 알고 있어 빠르고 정확하며, "
                    "직접 올린 사진은 전체 OCR로 총액을 찾기 때문에 CPU에서 수십 초가 걸리고 틀릴 수 있습니다.")
        with gr.Row():
            with gr.Column():
                sample = gr.Dropdown([none] + list(samples), value=none, label="예시 영수증")
                img = gr.Image(type="pil", label="영수증 이미지")
                model = gr.Dropdown(models, value=models[0], label="모델")
                btn = gr.Button("분석", variant="primary")
            with gr.Column():
                overlay = gr.Image(label="총액 위치(박스)")
                total = gr.Textbox(label="읽은 총액")
                prob = gr.Label(label="위조 확률")
                ms = gr.Textbox(label="처리 시간")
                msg = gr.Textbox(label="결과")
        btn.click(run, [img, model, sample], [overlay, total, prob, ms, msg])
    return demo


if __name__ == "__main__":
    build_demo().launch()

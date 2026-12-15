"""컴퓨팅 자원 측정: 파라미터, 모델 크기, 연산량, CPU 지연, 메모리, ONNX 지연."""
from __future__ import annotations

import io
import pickle
import time

import numpy as np

_KEYS = ("params_m", "size_mb", "flops_g", "latency_ms_cpu", "peak_mem_mb", "onnx_latency_ms")


def _rss_mb():
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return None


def benchmark_model(model, input_size: int = 224, runs: int = 30) -> dict:
    """torch 모델 한 개를 CPU에서 측정한다(입력 [1,3,S,S]).

    peak_mem_mb는 추론 전후 프로세스 RSS 증가량의 근사치이고, flops_g는 torch FlopCounterMode의
    값(곱셈-덧셈을 각각 센 FLOPs)이다. ONNX 변환 실패 시 onnx_latency_ms는 None, 사유는 onnx_error."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    model = model.to("cpu").eval()
    x = torch.rand(1, 3, input_size, input_size)
    out = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6}
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    out["size_mb"] = buf.tell() / 1e6
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            model(x)
        out["flops_g"] = fc.get_total_flops() / 1e9
        for _ in range(5):
            model(x)
        before, times, peak = _rss_mb(), [], 0.0
        for _ in range(runs):
            t = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t) * 1000)
            now = _rss_mb()
            if now is not None and before is not None:
                peak = max(peak, now - before)
        out["latency_ms_cpu"] = float(np.median(times))
        out["peak_mem_mb"] = peak if before is not None else None
    out["onnx_latency_ms"], out["onnx_error"] = None, ""
    try:
        import onnxruntime as ort

        ob = io.BytesIO()
        try:
            torch.onnx.export(model, x, ob, opset_version=17, dynamo=False)
        except TypeError:
            torch.onnx.export(model, x, ob, opset_version=17)
        sess = ort.InferenceSession(ob.getvalue(), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        feed = {name: x.numpy()}
        for _ in range(3):
            sess.run(None, feed)
        ts = []
        for _ in range(runs):
            t = time.perf_counter()
            sess.run(None, feed)
            ts.append((time.perf_counter() - t) * 1000)
        out["onnx_latency_ms"] = float(np.median(ts))
    except Exception as e:  # ONNX 변환/실행 실패는 측정 실패일 뿐 전체를 막지 않는다
        out["onnx_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return out


def benchmark_classical(det, size: int = 224, runs: int = 5) -> dict:
    """고전 검출기: 패치 1장 예측 지연(CPU)과 pickle 크기. 파라미터/FLOPs/ONNX는 해당 없음(None)."""
    from PIL import Image

    patch = Image.fromarray(np.random.default_rng(0).integers(0, 255, (size, size, 3), dtype=np.uint8))
    det.predict_proba([patch])
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        det.predict_proba([patch])
        ts.append((time.perf_counter() - t) * 1000)
    return {"params_m": None, "size_mb": len(pickle.dumps(det)) / 1e6, "flops_g": None,
            "latency_ms_cpu": float(np.median(ts)), "peak_mem_mb": None, "onnx_latency_ms": None,
            "onnx_error": "n/a"}

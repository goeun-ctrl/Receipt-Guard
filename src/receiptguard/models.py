"""모델 목록, 고전 검출기(ELA+LBP+SVM), 영수증 단위 점수."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from .patches import crop_patch

MODEL_NAMES = ["classical", "mobilenetv3_large_100", "efficientnet_b0", "resnet50", "convnext_tiny",
               "deit_tiny_patch16_224"]
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(name: str, pretrained: bool = True):
    """입력 0~1 RGB [B,3,224,224] → 로짓 [B,1]. ImageNet 정규화는 모델 안에 포함한다."""
    if name not in MODEL_NAMES or name == "classical":
        raise ValueError(f"unknown model: {name}")
    import timm
    import torch
    from torch import nn

    net = timm.create_model(name, pretrained=pretrained, num_classes=1)

    class WithNorm(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

        def forward(self, x):
            return self.inner((x - self.mean) / self.std)

    return WithNorm(net)


def _features(patch: Image.Image) -> np.ndarray:
    rgb = patch.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    re = np.asarray(Image.open(buf).convert("L"), dtype=np.float32)
    ela = np.abs(gray - re)
    ela_f = [ela.mean(), ela.std(), *np.percentile(ela, [50, 90, 99]), ela.max()]
    g = np.pad(gray, 1, mode="edge")
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.int32)
    for bit, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        nb = g[1 + dy: g.shape[0] - 1 + dy, 1 + dx: g.shape[1] - 1 + dx]
        code |= (nb >= c).astype(np.int32) << bit
    hist = np.bincount(code.ravel(), minlength=256).astype(np.float32)
    hist = hist.reshape(64, 4).sum(axis=1) / max(hist.sum(), 1)
    gy, gx = np.gradient(gray)
    grad = np.hypot(gx, gy)
    return np.concatenate([ela_f, hist, [grad.mean(), grad.std(), gray.std()]]).astype(np.float32)


class ClassicalDetector:
    """ELA 통계 + LBP 히스토그램 + 기울기 통계 → 표준화 → RBF SVM."""

    def __init__(self):
        self.pipe = None

    def fit(self, patches, labels):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        y = np.asarray(labels)
        cv = int(max(2, min(3, np.bincount(y).min())))
        svc = SVC(kernel="rbf", class_weight="balanced", random_state=0)
        self.pipe = make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, method="sigmoid", cv=cv))
        self.pipe.fit(np.stack([_features(p) for p in patches]), y)
        return self

    def predict_proba(self, patches) -> np.ndarray:
        X = np.stack([_features(p) for p in patches])
        return self.pipe.predict_proba(X)[:, list(self.pipe.classes_).index(1)]


def score_receipt(predict_fn, img: Image.Image, box, size: int = 224, k: int = 5) -> float:
    """총액 주변 지터 패치 k개의 위조 확률 최댓값. img와 box는 받은 그대로(이미 열화된 좌표계)."""
    rng = np.random.default_rng(0)
    patches = [crop_patch(img, box, size, jitter=0 if j == 0 else size // 8, rng=rng) for j in range(k)]
    return float(np.max(predict_fn(patches)))

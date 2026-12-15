import numpy as np
import pytest
from PIL import Image, ImageDraw

from receiptguard.models import ClassicalDetector, MODEL_NAMES, score_receipt


def white_patch(n=64):
    return Image.new("RGB", (n, n), (240, 240, 240))


def stripe_patch(n=64, seed=0):
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (n, n), (240, 240, 240))
    d = ImageDraw.Draw(img)
    for x in range(0, n, int(rng.integers(3, 6))):
        d.line((x, 0, x, n), fill=(10, 10, 10), width=2)
    return img


def test_classical_detector_separates_toy_classes():
    from sklearn.metrics import roc_auc_score

    patches = [white_patch() for _ in range(20)] + [stripe_patch(seed=i) for i in range(20)]
    labels = [0] * 20 + [1] * 20
    det = ClassicalDetector()
    det.fit(patches, labels)
    p = det.predict_proba(patches)
    assert p.shape == (40,)
    assert roc_auc_score(labels, p) > 0.9


def test_classical_detector_handles_tiny_patch():
    det = ClassicalDetector()
    det.fit([white_patch(16)] * 4 + [stripe_patch(16)] * 4, [0] * 4 + [1] * 4)
    assert det.predict_proba([white_patch(16)]).shape == (1,)


def test_score_receipt_is_max_of_patch_scores():
    img = Image.new("RGB", (300, 300), (255, 255, 255))
    seen = {}

    def fake(patches):
        seen["n"] = len(patches)
        return np.array([0.1, 0.9, 0.3][: len(patches)])

    assert score_receipt(fake, img, (100, 100, 140, 120), size=64, k=3) == pytest.approx(0.9)
    assert seen["n"] == 3


def test_model_names_core_first():
    assert MODEL_NAMES[:3] == ["classical", "mobilenetv3_large_100", "efficientnet_b0"]


@pytest.mark.parametrize("name", [n for n in MODEL_NAMES if n != "classical"])
def test_build_model_outputs_one_logit(name):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from receiptguard.models import build_model

    m = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, 224, 224))
    assert tuple(out.shape) == (2, 1)


def test_build_model_rejects_unknown():
    from receiptguard.models import build_model

    with pytest.raises(ValueError):
        build_model("banana", pretrained=False)


def test_train_model_smoke(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from torch.utils.data import TensorDataset

    from receiptguard.train import train_model

    x = torch.rand(32, 3, 224, 224)
    y = torch.tensor([0.0, 1.0] * 16)
    ds = TensorDataset(x, y)
    path = train_model("mobilenetv3_large_100", ds, ds, str(tmp_path), epochs=1, batch_size=16,
                       device="cpu", pretrained=False)
    assert path.endswith(".pt") and (tmp_path / "mobilenetv3_large_100.pt").exists()


def test_interrupted_training_does_not_leave_a_finished_weight_file(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from torch.utils.data import Dataset

    from receiptguard.train import train_model

    class Flaky(Dataset):
        calls = 0

        def __len__(self):
            return 32

        def __getitem__(self, i):
            Flaky.calls += 1
            if Flaky.calls > 70:  # 1에폭(학습 32 + 검증 32)이 끝난 뒤 둘째 에폭 중간에 끊긴다
                raise RuntimeError("연결 끊김")
            return torch.rand(3, 224, 224), torch.tensor(float(i % 2))

    ds = Flaky()
    with pytest.raises(RuntimeError):
        train_model("mobilenetv3_large_100", ds, ds, str(tmp_path), epochs=2, batch_size=16, device="cpu",
                    pretrained=False)
    assert not (tmp_path / "mobilenetv3_large_100.pt").exists()  # 노트북의 '있으면 건너뜀'에 걸리지 않는다


def test_train_model_accepts_num_workers(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from torch.utils.data import TensorDataset

    from receiptguard.train import train_model

    ds = TensorDataset(torch.rand(16, 3, 224, 224), torch.tensor([0.0, 1.0] * 8))
    path = train_model("mobilenetv3_large_100", ds, ds, str(tmp_path), epochs=1, batch_size=8,
                       device="cpu", pretrained=False, num_workers=2)
    assert (tmp_path / "mobilenetv3_large_100.pt").exists() and path.endswith(".pt")

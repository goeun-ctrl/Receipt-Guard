"""패치 분류기 학습 루프와 예측 함수."""
from __future__ import annotations

import os

import numpy as np


def _device(device):
    import torch

    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    print("경고: GPU가 없어 CPU로 학습합니다(작은 입력, 적은 에폭 권장).")
    return "cpu"


def train_model(name: str, train_ds, val_ds, out_dir: str, epochs: int = 5, lr: float = 3e-4,
                batch_size: int = 32, device: str | None = None, pretrained: bool = True,
                num_workers: int = 0) -> str:
    """최고 검증 AUC의 가중치를 out_dir/{name}.pt로 저장하고 경로를 돌려준다."""
    import torch
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader

    from .models import build_model

    dev = _device(device)
    os.makedirs(out_dir, exist_ok=True)
    model = build_model(name, pretrained=pretrained).to(dev)
    items = getattr(train_ds, "items", None)
    pos_weight = 1.0
    if items:
        n_pos = sum(k == "forged" for _, k in items)
        pos_weight = max(len(items) - n_pos, 1) / max(n_pos, 1)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                    persistent_workers=num_workers > 0)
    vl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                    persistent_workers=num_workers > 0)
    path = os.path.join(out_dir, f"{name}.pt")
    part = path + ".part"  # 끝나기 전에는 완성 파일 이름으로 두지 않는다(중단된 학습을 완료로 오인 방지)
    best = -1.0
    for ep in range(epochs):
        model.train()
        for x, y in tl:
            x = (x * float(np.random.uniform(0.9, 1.1))).clamp(0, 1).to(dev)  # 약한 밝기 증강
            opt.zero_grad()
            loss = loss_fn(model(x).squeeze(1), y.to(dev))
            loss.backward()
            opt.step()
        ys, ps = [], []
        model.eval()
        with torch.no_grad():
            for x, y in vl:
                ps += torch.sigmoid(model(x.to(dev)).squeeze(1)).cpu().tolist()
                ys += y.tolist()
        auc = roc_auc_score(ys, ps) if len(set(ys)) > 1 else 0.0
        print(f"[{name}] epoch {ep + 1}/{epochs} val_auc={auc:.4f}")
        if auc >= best:
            best = auc
            torch.save(model.state_dict(), part)
    if not os.path.exists(part):
        torch.save(model.state_dict(), part)
    os.replace(part, path)
    return path


def load_model(name: str, path: str, device: str = "cpu"):
    import torch

    from .models import build_model

    m = build_model(name, pretrained=False)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


def make_predict_fn(model, device: str = "cpu", batch_size: int = 32):
    """PIL 패치 리스트 → 위조 확률 배열."""
    import torch

    def fn(patches):
        out = []
        for i in range(0, len(patches), batch_size):
            x = torch.from_numpy(np.stack([np.asarray(p.convert("RGB")) for p in patches[i:i + batch_size]]))
            x = x.permute(0, 3, 1, 2).float().div(255).to(device)
            with torch.no_grad():
                out += torch.sigmoid(model(x).squeeze(1)).cpu().tolist()
        return np.asarray(out)

    return fn


def train_classical(receipts, split_ids, out_path: str, scenario: str = "original", seed: int = 0,
                    include_control: bool = True, size: int = 224, n_jitter: int = 2) -> str:
    """고전 검출기(ELA+LBP+SVM)를 학습해 out_path(pickle)에 저장한다."""
    import pickle
    import zlib

    from .models import ClassicalDetector
    from .patches import make_samples

    patches, labels = [], []
    for r in receipts:
        if r.id not in split_ids:
            continue
        rng = np.random.default_rng([seed, zlib.crc32(r.id.encode())])
        for s in make_samples(r, scenario, rng, size=size, n_jitter=n_jitter, include_control=include_control):
            patches.append(s.patch)
            labels.append(s.label)
    det = ClassicalDetector().fit(patches, labels)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(det, f)
    return out_path


def load_classical(path: str):
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)

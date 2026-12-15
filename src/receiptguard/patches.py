"""총액 주변 패치 추출과 학습/평가용 샘플. 순서는 항상 위조 → 열화 → 패치 자르기."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .data import Receipt, parse_amount
from .degrade import apply_scenario, scale_box
from .forge import KINDS, forge_total, rerender_total

try:  # torch가 없어도 make_samples는 동작해야 한다
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    Dataset = object

KIND_ORDER = ("genuine", "control", "forged")


@dataclass
class Sample:
    receipt_id: str
    label: int
    kind: str
    amount_delta: float
    patch: Image.Image


def crop_patch(img: Image.Image, box, size: int = 224, jitter: int = 0, rng=None) -> Image.Image:
    """박스 중심 기준 size×size 패치. 이미지 밖은 가장자리 색을 복제해 채운다."""
    rgb = img.convert("RGB")
    W, H = rgb.size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if jitter:
        rng = rng if rng is not None else np.random.default_rng()
        cx += int(rng.integers(-jitter, jitter + 1))
        cy += int(rng.integers(-jitter, jitter + 1))
    cx, cy = min(max(cx, 0), W - 1), min(max(cy, 0), H - 1)
    x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x0 + size, W), min(y0 + size, H)
    arr = np.asarray(rgb)[iy0:iy1, ix0:ix1]
    pad = ((iy0 - y0, y0 + size - iy1), (ix0 - x0, x0 + size - ix1), (0, 0))
    return Image.fromarray(np.pad(arr, pad, mode="edge"))


def _variant(receipt: Receipt, img: Image.Image, kind: str, rng, realism: str):
    """(위조가 반영된 이미지, 박스, 금액 변화량)"""
    if kind == "genuine":
        return img, tuple(receipt.box), 0.0
    if kind == "control":
        r = rerender_total(img, receipt.box, receipt.total_text, realism, rng)
        return r.image, r.box, 0.0
    k = str(rng.choice(KINDS))
    r = forge_total(img, receipt.box, receipt.total_text, k, realism, rng)
    delta = (parse_amount(r.new_text) or 0.0) - (parse_amount(r.old_text) or 0.0)
    return r.image, r.box, float(delta)


def make_samples(receipt: Receipt, scenario: str, rng, size: int = 224, n_jitter: int = 3,
                 realism: str = "blended", include_control: bool = True) -> list[Sample]:
    img = receipt.load_image()
    kinds = KIND_ORDER if include_control else ("genuine", "forged")
    out = []
    for kind in kinds:
        src, box, delta = _variant(receipt, img, kind, rng, realism)
        deg = apply_scenario(src, scenario)
        sbox = scale_box(box, scenario, img.size)
        for j in range(n_jitter):
            patch = crop_patch(deg, sbox, size, jitter=0 if j == 0 else size // 8, rng=rng)
            out.append(Sample(receipt.id, int(kind == "forged"), kind, delta, patch))
    return out


class PatchDataset(Dataset):
    """영수증 한 장당 (정상, 대조군, 위조) 각 1개 패치. 인덱스가 같으면 항상 같은 샘플."""

    def __init__(self, receipts, split_ids, scenario, size: int = 224, seed: int = 0,
                 include_control: bool = True, realism: str = "blended"):
        """scenario가 문자열이면 모두 그 시나리오, 리스트면 영수증마다 하나를 고정해 섞는다(열화 인식 학습).
        한 영수증의 정상·대조군·위조는 같은 시나리오를 써서, 시나리오가 라벨 단서가 되지 않게 한다."""
        self.kinds = KIND_ORDER if include_control else ("genuine", "forged")
        self.items = [(r, k) for r in receipts if r.id in split_ids for k in self.kinds]
        self.scenarios = [scenario] if isinstance(scenario, str) else list(scenario)
        self.size, self.seed, self.realism = size, seed, realism

    @property
    def scenario(self):
        return self.scenarios[0] if len(self.scenarios) == 1 else self.scenarios

    def scenario_for(self, receipt_id: str) -> str:
        if len(self.scenarios) == 1:
            return self.scenarios[0]
        return self.scenarios[zlib.crc32(f"{self.seed}:{receipt_id}".encode()) % len(self.scenarios)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch

        r, kind = self.items[i]
        rng = np.random.default_rng([self.seed, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])
        img = r.load_image()
        src, box, _ = _variant(r, img, kind, rng, self.realism)
        scen = self.scenario_for(r.id)
        deg = apply_scenario(src, scen)
        patch = crop_patch(deg, scale_box(box, scen, img.size), self.size,
                           jitter=self.size // 8, rng=rng)
        x = torch.from_numpy(np.asarray(patch).copy()).permute(2, 0, 1).float() / 255.0
        return x, torch.tensor(float(kind == "forged"))

"""총액 숫자 읽기 모델 미세조정: EasyOCR 인식기(VGG+BiLSTM+CTC)를 총액 크롭으로 학습한다.

학습 데이터는 학습 분할 영수증의 실제 총액 크롭뿐이다(합성 위조·대조군 이미지는 쓰지 않는다).
합성 위조의 렌더링 스타일에 읽기 모델이 맞춰져 평가가 부풀려지는 것을 막기 위해서다.
호출마다 열화 시나리오와 크롭 방식(배율·위치·여백)을 무작위로 섞어 저해상도에서도 읽게 한다.
정수 통화(원, 루피아)만 쓴다. 정답은 인쇄된 모양(구분 기호 포함)으로 학습하고, 정확도는 숫자만 비교한다.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image

from .degrade import SCENARIOS, apply_scenario, scale_box
from .ocr import VARIANTS, crop_total

try:  # torch가 없어도 digit_label 등은 동작해야 한다
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    Dataset = object

INTEGER_DATASETS = ("cord", "korie")


def digit_label(value: float) -> str:
    return str(int(round(value)))


def printed_label(receipt) -> str | None:
    """상자에 인쇄된 모양 그대로의 정답(숫자·쉼표·점과 Rp 접두어·공백). 정답 값과 숫자열이 다르면 None.
    소수 부분(,00 / .00)은 값 비교에서만 뗀다. 숫자 덩어리가 둘 이상 섞인 글자는 정답이 애매해 제외한다.
    사전학습된 인식기는 구분 기호까지 출력하므로, 숫자만 정답으로 주면 학습이 모델을 해친다."""
    raw = re.sub(r"[^0-9.,Rp ]", "", receipt.total_text or "").strip(" .,")
    txt = re.sub(r"\s+", " ", raw)
    core = re.sub(r"^R?p?\.?\s*", "", txt)
    if not txt or re.search(r"\d\s+\d", core):
        return None
    value_digits = re.sub(r"\D", "", re.sub(r"[.,]0{2}$", "", core))
    return txt if value_digits == digit_label(receipt.total_value) else None


class TotalCropDataset(Dataset):
    """(회색조 크롭, 숫자열 정답). 읽을 때마다 시나리오와 크롭 방식이 바뀐다."""

    def __init__(self, receipts, split_ids, datasets=INTEGER_DATASETS, scenarios=SCENARIOS, variants=VARIANTS,
                 fixed_scenario: str | None = None, fixed_variant=None, scenario_weights=None):
        self.items = [r for r in receipts if r.id in split_ids and r.dataset in datasets and r.total_value > 0
                      and printed_label(r) is not None]
        self.scenarios = list(scenarios)
        self.variants = list(variants)
        self.fixed_scenario, self.fixed_variant = fixed_scenario, fixed_variant
        w = np.asarray(scenario_weights if scenario_weights is not None else np.ones(len(self.scenarios)), dtype=float)
        self.p = w / w.sum()  # 시나리오를 뽑는 확률(기본은 균등). 저해상도를 더 자주 보여 주는 데 쓴다

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        rng = np.random.default_rng()
        scen = self.fixed_scenario or str(rng.choice(self.scenarios, p=self.p))
        scale, dx, py = self.fixed_variant or self.variants[int(rng.integers(len(self.variants)))]
        img = r.load_image()
        deg = apply_scenario(img, scen)
        crop = crop_total(deg, scale_box(r.box, scen, img.size), scale, dx, py)
        return crop.convert("L"), printed_label(r)


class _Collate:
    """워커 프로세스로 넘길 수 있게 클래스로 둔다(EasyOCR와 같은 전처리: 높이 맞춤, 오른쪽 패딩, 정규화)."""

    def __init__(self, img_h, img_w):
        self.img_h, self.img_w = img_h, img_w

    def __call__(self, batch):
        from easyocr.recognition import AlignCollate

        imgs = AlignCollate(imgH=self.img_h, imgW=self.img_w, keep_ratio_with_pad=True)([b[0] for b in batch])
        return imgs, [b[1] for b in batch]


def _loader(dataset, batch_size, shuffle, num_workers, img_h, img_w):
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=_Collate(img_h, img_w), persistent_workers=num_workers > 0)


def finetune_ctc(model, converter, dataset, epochs: int = 15, lr: float = 1e-4, batch_size: int = 32,
                 device: str = "cpu", num_workers: int = 0, img_h: int = 64, img_w: int = 512, log=None) -> list:
    """CTC 손실로 model(image, text) → (배치, 시간, 클래스)를 미세조정한다. 에폭별 평균 손실을 돌려준다."""
    import torch

    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    loader = _loader(dataset, batch_size, True, num_workers, img_h, img_w)
    hist = []
    for ep in range(epochs):
        total, n = 0.0, 0
        for x, labels in loader:
            x = x.to(device)
            preds = model(x, torch.zeros(x.size(0), 1, dtype=torch.long, device=device))
            logp = preds.log_softmax(2).permute(1, 0, 2)
            targets, lengths = converter.encode(labels)
            in_len = torch.full((x.size(0),), preds.size(1), dtype=torch.long)
            loss = ctc(logp, targets, in_len, lengths)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach()) * x.size(0)
            n += x.size(0)
        hist.append(total / max(n, 1))
        if log:
            log(f"[reader] epoch {ep + 1}/{epochs} loss={hist[-1]:.4f}")
    return hist


def exact_match_rate(model, converter, dataset, device: str = "cpu", batch_size: int = 64,
                     img_h: int = 64, img_w: int = 512) -> float:
    """탐욕 디코딩으로 읽은 숫자열이 정답과 정확히 같은 비율."""
    import torch

    model.to(device).eval()
    ok = tot = 0
    with torch.no_grad():
        for x, labels in _loader(dataset, batch_size, False, 0, img_h, img_w):
            x = x.to(device)
            preds = model(x, torch.zeros(x.size(0), 1, dtype=torch.long, device=device))
            idx = preds.argmax(2).view(-1).cpu().numpy()
            texts = converter.decode_greedy(idx, [preds.size(1)] * x.size(0))
            for t, y in zip(texts, labels):
                ok += "".join(c for c in t if c.isdigit()) == "".join(c for c in y if c.isdigit())
                tot += 1
    return ok / max(tot, 1)

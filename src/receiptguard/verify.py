"""확률 기반 총액 검증: '읽은 값이 기대값과 같은가' 대신 '이 이미지가 기대 총액일 확률이 얼마나 되는가'를 본다.

읽기 모델(CTC)이 글자별 확률을 내므로, 기대 총액의 표기 후보(9500, 9,500, 9.500, 소수 포함 등)가 나올 확률을
구하고 모델이 가장 그럴듯하다고 본 읽기의 확률과 비교한다. 점수 = 기대값의 음의 로그우도 − 모델 읽기의 음의 로그우도.
- 정상: 읽기가 조금 흔들려도 기대값의 확률이 충분히 높아 점수가 낮다.
- 위조: 이미지의 글자가 기대값과 달라 점수가 높다.
연속 점수라 보류 없이 임계값 하나로 판정할 수 있다.
"""
from __future__ import annotations

import numpy as np

_BIG = 1e4  # 불가능한 정렬(무한대 손실)의 상한


PREFIXES = ("", "Rp", "Rp ", "Rp.", "Rp. ")  # 인도네시아 영수증은 총액 앞에 Rp가 인쇄되는 경우가 많다


def candidate_strings(value: float) -> list:
    """기대 총액의 흔한 인쇄 표기들: 통화 접두어(없음/Rp/Rp./공백) × 구분 기호(없음/쉼표/점) × 소수(없음/,00/.00)."""
    v = int(round(value))
    plain, comma = str(v), f"{v:,}"
    dot = comma.replace(",", ".")
    out = []
    for prefix in PREFIXES:
        for base in (plain, comma, dot):
            for suffix in ("", ",00", ".00"):
                s = prefix + base + suffix
                if s not in out:
                    out.append(s)
    return out


def ctc_nll(logp, targets: list, converter):
    """logp (T, C)는 로그확률. 각 후보 문자열의 CTC 음의 로그우도(N,)를 돌려준다. 불가능하면 큰 값."""
    import torch
    import torch.nn.functional as F

    T = logp.size(0)
    n = len(targets)
    enc, lengths = converter.encode(list(targets))
    lp = logp.unsqueeze(1).expand(T, n, logp.size(1))
    in_len = torch.full((n,), T, dtype=torch.long)
    loss = F.ctc_loss(lp, enc, in_len, lengths, blank=0, reduction="none", zero_infinity=False)
    return torch.nan_to_num(loss, nan=_BIG, posinf=_BIG)


def score_from_logp(logp, expected_value: float, converter) -> float:
    """기대값의 가장 그럴듯한 표기의 NLL − 모델이 읽은 글자(탐욕 디코딩)의 NLL. 0 이상, 클수록 불일치."""
    cands = candidate_strings(expected_value)
    cands = [c for c in cands if all(ch in converter.dict for ch in c)]
    nll_exp = float(ctc_nll(logp, cands, converter).min())
    idx = logp.argmax(1).cpu().numpy()
    greedy = "".join(ch for ch in converter.decode_greedy(idx, [logp.size(0)])[0] if ch in converter.dict)
    nll_greedy = float(ctc_nll(logp, [greedy], converter)[0])
    return max(nll_exp - nll_greedy, 0.0)


def verify_crop_logps(model, converter, crops, device: str = "cpu", img_h: int = 64, img_w: int = 512) -> list:
    """크롭(PIL)마다 CTC 로그확률 행렬 (시간, 클래스)."""
    import torch

    from .reader_ft import _Collate

    model.to(device).eval()
    x, _ = _Collate(img_h, img_w)([(c.convert("L"), "") for c in crops])
    with torch.no_grad():
        preds = model(x.to(device), torch.zeros(x.size(0), 1, dtype=torch.long, device=device))
        logp = preds.log_softmax(2).cpu()
    return [logp[i] for i in range(logp.size(0))]


def verify_crop_scores(model, converter, crops, expected_value: float, device: str = "cpu",
                       img_h: int = 64, img_w: int = 512) -> list:
    """크롭 여러 개 각각의 불일치 점수. model(image, text) → (배치, 시간, 클래스) 로짓."""
    return [score_from_logp(lp, expected_value, converter)
            for lp in verify_crop_logps(model, converter, crops, device, img_h, img_w)]


def min_candidate_score(logp, values, converter):
    """여러 기대값 후보 중 이미지와 가장 잘 맞는 후보의 점수(최솟값). 후보가 없으면 None."""
    scores = [score_from_logp(logp, v, converter) for v in values]
    return min(scores) if scores else None


def sharpness(img) -> float:
    """회색조 크롭의 선명도: 4방향 라플라시안의 분산. 해상도가 낮거나 흐릿할수록 작다."""
    a = np.asarray(img.convert("L"), dtype=np.float64)
    if a.shape[0] < 3 or a.shape[1] < 3:
        return 0.0
    lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(lap.var())


def sharpness_normalized(img, height: int = 48) -> float:
    """크롭을 같은 높이로 맞춘 뒤 선명도를 잰다. 크롭 크기와 무관하게 '실효 해상도'를 반영한다:
    원본은 높고, 축소본과 축소 후 업스케일한 것은 모두 낮다."""
    from PIL import Image

    g = img.convert("L")
    w = max(int(round(g.width * height / max(g.height, 1))), 3)
    return sharpness(g.resize((w, height), Image.BICUBIC))

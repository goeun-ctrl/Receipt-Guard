import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("easyocr")
from easyocr.utils import CTCLabelConverter  # noqa: E402

CHARS = "0123456789.,"


def test_candidate_strings_cover_common_printed_formats():
    from receiptguard.verify import candidate_strings

    c = set(candidate_strings(9500))
    assert {"9500", "9,500", "9.500", "9,500.00", "9.500,00"} <= c
    assert "1,591,600" in set(candidate_strings(1591600)) and "1.591.600" in set(candidate_strings(1591600))
    assert "950" in set(candidate_strings(950)) and "950,00" in set(candidate_strings(950))  # 세 자리 이하는 구분 기호 없음


def _peaked_logp(text, conv, T=24, p=0.9):
    """text를 높은 확률로 내는 CTC 로그확률(T, C). 같은 글자 사이에는 블랭크를 넣는다."""
    C = len(conv.character)
    logp = np.full((T, C), np.log((1 - p) / (C - 1)))
    path, prev = [], None
    for ch in text:
        if ch == prev:
            path.append(0)
        path.append(conv.dict[ch])
        prev = ch
    for t in range(T):
        k = path[t] if t < len(path) else 0
        logp[t, :] = np.log((1 - p) / (C - 1))
        logp[t, k] = np.log(p)
    return torch.tensor(logp, dtype=torch.float32)


def test_ctc_nll_prefers_the_string_the_model_emits():
    from receiptguard.verify import ctc_nll

    conv = CTCLabelConverter(CHARS)
    logp = _peaked_logp("9,500", conv)
    nll = ctc_nll(logp, ["9,500", "8,500", "9500"], conv)
    assert nll[0] < nll[1] and nll[0] < nll[2]


def test_verify_score_is_small_when_expected_matches_and_large_when_not():
    from receiptguard.verify import score_from_logp

    conv = CTCLabelConverter(CHARS)
    logp = _peaked_logp("9,500", conv)
    same = score_from_logp(logp, 9500, conv)
    diff = score_from_logp(logp, 8500, conv)
    assert same < 0.5 and diff > 5 * max(same, 0.1) and diff > 3.0


def test_verify_score_accepts_other_printed_formats_of_the_expected_value():
    from receiptguard.verify import score_from_logp

    conv = CTCLabelConverter(CHARS)
    for printed in ("9.500,00", "9500", "9.500"):
        assert score_from_logp(_peaked_logp(printed, conv), 9500, conv) < 0.5  # 표기가 달라도 기대값이면 낮다


def test_verify_crop_scores_runs_model_per_crop(monkeypatch):
    from receiptguard.verify import verify_crop_scores

    conv = CTCLabelConverter(CHARS)
    logp = _peaked_logp("9,500", conv, T=32)

    class Fake(torch.nn.Module):
        def forward(self, x, text=None):
            return logp.unsqueeze(0).repeat(x.size(0), 1, 1)  # 로그확률도 softmax에 넣어도 같은 순위가 되도록 로짓으로 사용

    crops = [Image.new("L", (160, 40), 255) for _ in range(3)]
    s = verify_crop_scores(Fake(), conv, crops, 9500, device="cpu", img_h=32, img_w=128)
    s2 = verify_crop_scores(Fake(), conv, crops, 8500, device="cpu", img_h=32, img_w=128)
    assert len(s) == 3 and all(a < b for a, b in zip(s, s2))


def test_candidates_include_currency_prefixes_and_scores_stay_low_for_printed_prefix():
    from receiptguard.verify import candidate_strings, score_from_logp

    c = set(candidate_strings(39600))
    assert {"Rp 39.600", "Rp39.600", "Rp. 39,600", "Rp29000.00"} - c == {"Rp29000.00"}  # 값이 다른 후보는 없다
    assert {"Rp 39.600", "Rp39.600", "Rp. 39,600", "Rp 39600.00", "39.600"} <= c
    conv = CTCLabelConverter("0123456789.,Rp ")
    for printed in ("Rp 39.600", "Rp29000.00".replace("29000", "39600"), "Rp. 39,600"):
        assert score_from_logp(_peaked_logp(printed, conv), 39600, conv) < 0.5
    assert score_from_logp(_peaked_logp("Rp 39.600", conv), 38600, conv) > 3.0  # 접두어가 있어도 다른 값은 높다


def test_min_candidate_score_picks_the_best_matching_value():
    from receiptguard.verify import min_candidate_score

    conv = CTCLabelConverter(CHARS)
    logp = _peaked_logp("9,500", conv)
    assert min_candidate_score(logp, [8500.0, 9500.0, 7000.0], conv) < 0.5
    assert min_candidate_score(logp, [8500.0, 7000.0], conv) > 3.0
    assert min_candidate_score(logp, [], conv) is None


def test_verify_crop_logps_returns_one_logprob_matrix_per_crop():
    from receiptguard.verify import verify_crop_logps

    conv = CTCLabelConverter(CHARS)
    logp = _peaked_logp("9,500", conv, T=32)

    class Fake(torch.nn.Module):
        def forward(self, x, text=None):
            return logp.unsqueeze(0).repeat(x.size(0), 1, 1)

    out = verify_crop_logps(Fake(), conv, [Image.new("L", (160, 40), 255)] * 3, device="cpu", img_h=32, img_w=128)
    assert len(out) == 3 and tuple(out[0].shape) == (32, len(conv.character))

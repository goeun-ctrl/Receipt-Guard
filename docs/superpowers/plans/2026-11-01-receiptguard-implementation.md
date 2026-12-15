# ReceiptGuard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 영수증 총액을 위조한 이미지를 합성하고, 5개 안팎의 모델을 원본/저해상도/업스케일링 시나리오에서 비교하며, OCR 오류와 위조 위험을 금액으로 환산하고, Gradio 데모와 노션용 결과물까지 만든다.

**Architecture:** `src/receiptguard/` 패키지가 데이터 매니페스트 → 위조 합성 → 열화 → 패치 → 모델/학습 → 평가/벤치마크 → OCR/재무 → 앱 순으로 쌓인다. 각 모듈은 이미지(PIL)와 박스 좌표만 주고받아 서로 독립적으로 테스트된다. 무거운 실행(학습, 평가)은 Colab 노트북이 순서대로 호출한다.

**Tech Stack:** Python 3.10+, PIL, numpy, OpenCV, scikit-learn, datasets, torch + timm, onnx/onnxruntime, easyocr 또는 pytesseract, pandas, matplotlib, gradio, pytest

**Spec:** `docs/superpowers/specs/2026-11-01-receiptguard-design.md`

## Global Constraints

- 데이터: SROIE(`jsdnrs/ICDAR2019-SROIE`, train 626 / test 361), CORD v2(`naver-clova-ix/cord-v2`, 800/100/100). WildReceipt와 Find it again은 선택 확장.
- 분할은 **원본 영수증 단위** 70/15/15, 데이터셋별 층화. 같은 원본에서 나온 정상본·위조본·대조군·열화본은 같은 분할.
- 위조는 **총액 영역만**. 위치 정답(박스)을 함께 저장. 현실감 2단계(`naive`, `blended`), 대조군(같은 숫자를 다시 그린 정상본) 포함.
- 열화는 **위조를 만든 뒤** 적용. 대조군도 같은 열화를 거친다. 모델은 원본에서만 학습하고 모든 시나리오에서 테스트.
- 시나리오 3종: 원본 / 저해상도(0.5배, 0.25배 + JPEG 재압축) / 업스케일링(bicubic·Lanczos, 선택적 초해상).
- 헤드라인 측정은 총액 위치를 아는 상태에서 총액 주변 패치(224px 안팎)로, 영수증 점수는 패치 점수의 최댓값. 음성은 정상 영수증의 같은 위치 패치.
- 속도 측정은 CPU 기준. GPU는 학습에만(없으면 CPU로 작은 입력·적은 에폭).
- 재무: Financial Error Rate = |예측−실제|/실제. 위조 발생률 1%, 5%, 10% 가정별 환산, 건당 검토 비용 기본값 상대 단위 1(파라미터). 숫자를 못 읽으면 총액 0원(오차 100%)으로 치고 읽기 실패율을 따로 보고.
- 모든 보고 수치는 코드가 낸 값. 손으로 쓴 숫자 금지. 난수는 `numpy.random.Generator`에 시드를 넘겨 재현 가능하게.
- 이 폴더는 git 저장소가 아니다. 계획의 "체크포인트" 단계는 git이 있으면 커밋, 없으면 건너뛴다.

## Review Focus

1. 이미지가 RGBA, 그레이스케일, EXIF 회전, 아주 작은 크기일 때 위조·열화·패치가 죽지 않고 RGB로 통일된다 (Task 2, 3, 4).
2. 총액 박스가 이미지 가장자리에 닿거나 열화로 1~2px로 줄어들 때 렌더·패치가 경계 밖으로 나가거나 빈 이미지를 만들지 않는다 (Task 2, 4).
3. 금액 형식(`60.30`, `1,591,600`, `RM 9.00`, `Rp1.500`)에서 숫자 변조 후 자릿수 구분 기호와 접두어가 유지되고 값이 실제로 달라진다 (Task 2).
4. 같은 원본이 train과 test에 섞이지 않는다 (Task 1).
5. OCR 결과가 비었거나 숫자가 없을 때, 그리고 이미지가 아닌 파일이 올라왔을 때 앱과 재무 계산이 죽지 않고 실패로 처리된다 (Task 7, 9).

## File Structure

```
receipt/
  requirements.txt
  README.md
  src/receiptguard/
    __init__.py
    data.py        # 매니페스트 생성/로딩, 총액 위치 찾기, 분할
    forge.py       # 총액 위조 합성, 대조군
    degrade.py     # 시나리오 열화
    patches.py     # 총액 주변 패치 추출, 패치 데이터셋
    models.py      # 모델 생성(timm), 고전 검출기(ELA+LBP+SVM), 영수증 점수
    train.py       # 학습 루프
    metrics.py     # 탐지 지표
    bench.py       # 크기/연산량/지연/메모리, ONNX
    ocr.py         # 총액 읽기, OCR에서 총액 위치 찾기
    finance.py     # 재무 지표
    evaluate.py    # 모델×시나리오 행렬 실행, 표/그래프
  app.py           # Gradio 데모
  notebooks/receiptguard_colab.ipynb
  tests/           # test_data.py, test_forge.py, test_degrade.py, test_patches.py,
                   # test_metrics.py, test_finance.py, test_ocr.py, test_app.py
  docs/notion_draft.md
```

---

### Task 1: 데이터 매니페스트와 총액 위치, 분할

**Files:**
- Create: `requirements.txt`, `src/receiptguard/__init__.py`, `src/receiptguard/data.py`, `tests/test_data.py`

**Interfaces:**
- Produces:
  - `@dataclass Receipt`: `id: str, dataset: str ("sroie"|"cord"), image_path: str, width: int, height: int, total_text: str, total_value: float, box: tuple[int,int,int,int], row_texts: list[str]` + `load_image(self) -> PIL.Image.Image` (항상 RGB, EXIF 회전 적용)
  - `parse_amount(text: str) -> float | None`: `"1,591,600"→1591600.0`, `"RM 9.00"→9.0`, `"Rp1.500"→1500.0`(점이 천 단위인 경우 처리), 숫자 없으면 `None`
  - `locate_sroie_total(words: list[str], boxes: list[list[int]], total_text: str) -> tuple[int,int,int,int] | None`
  - `build_manifest(out_dir: str, limit: int | None = None) -> str` (이미지를 `out_dir/images/`에 저장하고 `receipts.jsonl` 경로를 반환, 제외율을 출력)
  - `load_manifest(path: str) -> list[Receipt]`
  - `assign_splits(receipts: list[Receipt], seed: int = 0) -> dict[str, str]` (id → "train"|"val"|"test")

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/test_data.py`)
  - `test_parse_amount_formats`: `parse_amount("60.30")==60.30`, `parse_amount("1,591,600")==1591600.0`, `parse_amount("RM 9.00")==9.0`, `parse_amount("Rp1.500")==1500.0`, `parse_amount("abc") is None`
  - `test_locate_sroie_total_prefers_total_row_over_cash`: 단어 `["GRAND","TOTAL",":","20.00","CASH",":","20.00"]`와 행이 겹치는 박스 7개를 만들어 총액 20.00을 주면, 결과 박스가 4번째 단어(`TOTAL` 줄)의 박스와 같다
  - `test_locate_sroie_total_returns_none_when_all_rows_are_cash_like`: 후보가 전부 CASH/CHANGE 줄이면 `None`
  - `test_assign_splits_no_leak_and_ratio`: 가짜 `Receipt` 200개(sroie 100, cord 100)로 호출하면 세 분할의 id 집합이 서로소이고, 각 데이터셋에서 train 비율이 0.70±0.03
  - `test_assign_splits_is_deterministic`: 같은 시드로 두 번 호출한 결과가 같다

- [ ] **Step 2: 실패 확인**
  Run: `python -m pytest tests/test_data.py -v`
  Expected: FAIL (모듈 없음)

- [ ] **Step 3: `data.py` 구현**
  - SROIE 위치 규칙(이미 `scratchpad`에서 검증한 규칙): 총액 문자열의 숫자와 같은 값을 가진 단어가 후보. 후보가 1개면 그것. 여러 개면 같은 행(박스 y 범위가 겹치는 단어들)의 텍스트에 `TOTAL|AMOUNT|AMT|DUE|PAYABLE|ROUND|NETT|NET|SUM|GRAND`가 있고 `CASH|CHANGE|TENDER|PAID|PAYMENT|VISA|MASTER|CARD|DEBIT|CREDIT|BALANCE|GST|TAX|SUBTOTAL|SUB-TOTAL|SUB TOTAL|DISC`가 없는 후보를 우선(여럿이면 첫 번째). 없으면 BAD 행이 아닌 후보가 하나일 때 그것. 그 외 `None`.
  - CORD: `ground_truth` JSON에서 `category == "total.total_price"`인 `valid_line`의 단어 중 `is_key == 0`인 것의 quad를 감싸는 박스. `gt_parse.total.total_price`가 총액 문자열.
  - `build_manifest`는 위치를 못 찾은 영수증을 제외하고 데이터셋별 제외 수와 비율을 출력. `load_dataset`은 `datasets` 라이브러리, CORD 이미지는 디코딩이 필요할 때만 한다.
  - 분할: 데이터셋별로 id를 시드로 섞어 70/15/15.

- [ ] **Step 4: 통과 확인**
  Run: `python -m pytest tests/test_data.py -v`
  Expected: PASS

- [ ] **Step 5: 실데이터 감사 (자동 테스트 아님)**
  Run: `python -c "from receiptguard.data import build_manifest; build_manifest('data/manifest')"` 후, 무작위 30장의 박스를 그려 `data_check/audit_*.png`로 저장하고 사람이 훑어 오답 비율을 기록.
  Expected: 출력의 사용 가능 영수증이 SROIE 약 880장, CORD 약 970장. 감사에서 오답이 10%를 넘으면 규칙을 고친다.

- [ ] **Step 6: 체크포인트**

---

### Task 2: 총액 위조 합성

**Files:**
- Create: `src/receiptguard/forge.py`, `tests/test_forge.py`

**Interfaces:**
- Consumes: `parse_amount` (Task 1)
- Produces:
  - `@dataclass ForgeResult`: `image: PIL.Image.Image, box: tuple[int,int,int,int], old_text: str, new_text: str, kind: str, realism: str`
  - `mutate_amount(text: str, kind: str, rng: np.random.Generator) -> str` — `kind ∈ {"digit_swap","digit_insert","inflate"}`. 구분 기호·접두어 유지, 결과의 `parse_amount`가 원래와 다르다.
  - `forge_total(img, box, text: str, kind: str, realism: str, rng) -> ForgeResult` — `realism ∈ {"naive","blended"}`
  - `rerender_total(img, box, text: str, realism: str, rng) -> ForgeResult` — 같은 숫자를 같은 방식으로 다시 그림(대조군), `new_text == old_text`

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/test_forge.py`, 합성 흰 이미지 위에 검은 글씨를 그려 만든 픽스처)
  - `test_mutate_amount_changes_value_and_keeps_format`: `"1,591,600"`, `"60.30"`, `"RM 9.00"`, `"Rp1.500"` 각각에 세 kind를 적용하면 `parse_amount(new) != parse_amount(old)`, 쉼표/점 위치와 접두어가 유지(`inflate`·`digit_insert`는 자릿수가 늘 수 있으나 접두어는 유지)
  - `test_forge_changes_only_inside_box`: 박스 밖 픽셀은 원본과 완전히 같고, 박스 안은 달라졌다
  - `test_forge_is_deterministic_for_same_seed`
  - `test_rerender_keeps_text_but_touches_pixels_in_box`: `new_text == old_text`이고 박스 밖은 같다
  - `test_forge_handles_gray_rgba_and_edge_boxes`: 그레이, RGBA 이미지와 `(0,0,40,20)`, 이미지 오른쪽 아래 끝 박스에서 예외 없이 RGB 결과를 낸다
  - `test_forge_handles_tiny_box`: 높이 3px 박스도 예외 없이 동작

- [ ] **Step 2: 실패 확인** — `python -m pytest tests/test_forge.py -v` → FAIL

- [ ] **Step 3: `forge.py` 구현**
  - `naive`: 박스를 배경 추정색으로 채우고 DejaVuSans(matplotlib 번들 폰트)로 박스 높이에 맞춰 덧그림. `blended`: 추가로 주변 배경의 중앙값 색과 글자색(박스 안 어두운 하위 분위수) 추정, 글자 크기·위치를 원 박스에 맞추고 약한 블러와 가우시안 노이즈를 입힘.
  - `mutate_amount`: 숫자 자리만 대상으로 `digit_swap`은 한 자리를 다른 숫자로(첫 자리가 0이 되지 않게), `digit_insert`는 숫자 한 자리를 앞이나 뒤에 추가, `inflate`는 값을 2~9배 범위로 키운 새 숫자.
  - 입력 이미지는 항상 RGB로 변환. 박스는 이미지 범위로 자른 뒤 사용.

- [ ] **Step 4: 통과 확인** — PASS

- [ ] **Step 5: 샘플 눈 확인** — 실데이터 5장에 `naive`와 `blended`를 각각 적용해 `data_check/forge_*.png` 저장. 위조가 자연스러운지(특히 `blended`) 사람이 확인하고, 어색하면 `blended` 파라미터를 조정.

- [ ] **Step 6: 체크포인트**

---

### Task 3: 시나리오 열화

**Files:**
- Create: `src/receiptguard/degrade.py`, `tests/test_degrade.py`

**Interfaces:**
- Produces:
  - `SCENARIOS: list[str] = ["original","low_0.5","low_0.25","up_0.5_lanczos","up_0.25_lanczos","up_0.25_bicubic"]` (초해상 `up_0.25_sr`은 Task 10 선택 항목)
  - `apply_scenario(img: PIL.Image.Image, scenario: str, jpeg_quality: int = 75) -> PIL.Image.Image` — `low_f`는 f배 축소 후 JPEG 재압축한 **작은 이미지**, `up_f_*`는 같은 처리 후 **원래 크기로 확대**한 이미지
  - `scale_box(box, scenario, orig_size) -> tuple[int,int,int,int]` — 시나리오 결과 이미지 좌표계로 변환(최소 1px 폭/높이 보장)

- [ ] **Step 1: 실패하는 테스트 작성**
  - `test_original_returns_equal_image`
  - `test_low_scenarios_shrink_size`: `low_0.25`의 결과 크기가 원본의 약 1/4(±1px)
  - `test_up_scenarios_restore_size_but_lose_detail`: 결과 크기가 원본과 같고, 원본과의 평균 절대 차이가 0보다 크다
  - `test_scale_box_stays_inside_and_nonempty`: 작은 박스 `(10,10,14,13)`를 `low_0.25`로 변환해도 폭, 높이 ≥ 1이고 결과 이미지 안에 있다
  - `test_apply_scenario_accepts_gray_rgba`: 모드와 상관없이 RGB 반환
  - `test_unknown_scenario_raises_valueerror`

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: `degrade.py` 구현** — 축소는 `Image.BOX` 또는 `LANCZOS` 중 하나로 고정해 기록, JPEG는 메모리 버퍼로 재인코딩, 확대는 이름의 보간법.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 체크포인트**

---

### Task 4: 패치 추출과 학습/평가 데이터셋

**Files:**
- Create: `src/receiptguard/patches.py`, `tests/test_patches.py`

**Interfaces:**
- Consumes: `Receipt`, `forge_total`, `rerender_total`, `apply_scenario`, `scale_box`
- Produces:
  - `crop_patch(img, box, size: int = 224, jitter: int = 0, rng=None) -> PIL.Image.Image` — 박스 중심 기준 size×size, 이미지 밖은 가장자리 색으로 채움
  - `Sample` (dataclass): `receipt_id: str, label: int (0 정상, 1 위조), kind: str ("genuine"|"control"|"forged"), amount_delta: float, patch: PIL.Image.Image`
  - `make_samples(receipt: Receipt, scenario: str, rng, size: int = 224, n_jitter: int = 3, realism: str = "blended", include_control: bool = True) -> list[Sample]` — 정상 1 + (옵션) 대조군 1 + 위조 1세트(각 `n_jitter`개 지터 패치). 위조 → 열화 순서.
  - `class PatchDataset(torch.utils.data.Dataset)` — `(receipts, split_ids, scenario, size, seed, include_control)`을 받아 `(tensor[3,size,size], label)`을 반환 (`torch` 없이도 `make_samples`는 동작해야 하므로 import는 지연)

- [ ] **Step 1: 실패하는 테스트 작성**
  - `test_crop_patch_size_and_edge_padding`: 박스가 모서리에 있어도 크기가 정확히 `size×size`
  - `test_make_samples_labels_and_order`: 결과에 label 0(genuine) / 0(control) / 1(forged)이 모두 있고, forged의 `amount_delta != 0`, genuine·control은 0
  - `test_make_samples_applies_degradation_after_forging`: `low_0.25` 시나리오에서 forged 패치가 정상 패치와 같은 흐림 수준(고주파 에너지 비가 비슷)
  - `test_make_samples_without_control`: `include_control=False`면 control 없음
  - `test_make_samples_tiny_image`: 너비 30px 이미지에서도 예외 없이 동작

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: `patches.py` 구현** — 위조 → `apply_scenario` → `scale_box` → `crop_patch` 순서. 시드는 `receipt.id`와 전체 시드를 섞어 만든다.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 체크포인트**

---

### Task 5: 모델과 학습

**Files:**
- Create: `src/receiptguard/models.py`, `src/receiptguard/train.py`, `tests/test_models.py`

**Interfaces:**
- Consumes: `PatchDataset`, `crop_patch`
- Produces:
  - `MODEL_NAMES = ["classical","mobilenetv3_large_100","efficientnet_b0","resnet50","convnext_tiny","deit_tiny_patch16_224"]` — 앞의 3개가 핵심, 나머지는 확장
  - `build_model(name: str, pretrained: bool = True) -> torch.nn.Module` (1-logit 출력, 입력 224)
  - `class ClassicalDetector`: `fit(patches: list[PIL.Image], labels: list[int])`, `predict_proba(patches) -> np.ndarray` — 특징은 ELA(JPEG q=90 재저장 차이)의 통계 + LBP 히스토그램, 분류는 scikit-learn
  - `train_model(name: str, train_ds, val_ds, out_dir: str, epochs: int = 5, lr: float = 3e-4, batch_size: int = 32, device: str | None = None) -> str` (최고 val AUC 가중치 경로 반환)
  - `score_receipt(predict_fn, img, box, scenario: str, size: int = 224, k: int = 5) -> float` — 총액 주변 지터 패치 k개의 위조 확률 **최댓값**

- [ ] **Step 1: 실패하는 테스트 작성** (`torch`, `timm` 필요 → 없으면 `pytest.importorskip`)
  - `test_build_model_outputs_one_logit`: 각 핵심 모델에 `(2,3,224,224)`를 넣으면 `(2,1)` (`pretrained=False`)
  - `test_classical_detector_separates_toy_classes`: 흰 패치 vs 줄무늬 패치 각 20개로 `fit` 후 학습 데이터 AUC > 0.9
  - `test_train_model_smoke`: 합성 32패치, 1에폭으로 가중치 파일이 생긴다
  - `test_score_receipt_is_max_of_patch_scores`: `predict_fn`을 패치 인덱스에 따라 `[0.1,0.9,0.3]`을 돌려주는 가짜로 두면 결과가 0.9

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 구현** — 정규화는 ImageNet 평균·표준편차, 손실은 BCEWithLogits(불균형이면 `pos_weight`), 약한 증강(밝기·좌우 이동). 학습 환경에 GPU가 없으면 CPU 경고와 함께 계속.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 체크포인트**

---

### Task 6: 탐지 지표와 컴퓨팅 벤치마크

**Files:**
- Create: `src/receiptguard/metrics.py`, `src/receiptguard/bench.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `detection_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float | None = None) -> dict` — 키: `auc, pr_auc, f1, recall_at_fpr5, threshold` (`threshold=None`이면 FPR 5% 지점 임계값)
  - `threshold_at_fpr(y_true, y_score, fpr: float = 0.05) -> float`
  - `benchmark_model(model: torch.nn.Module, input_size: int = 224, runs: int = 30) -> dict` — 키: `params_m, size_mb, flops_g, latency_ms_cpu, peak_mem_mb, onnx_latency_ms` (ONNX 변환 실패 시 `None`과 사유)

- [ ] **Step 1: 실패하는 테스트 작성**
  - `test_metrics_perfect_and_random`: 완벽한 점수는 `auc == 1.0`이고 `recall_at_fpr5 == 1.0`, 같은 점수는 `auc == 0.5`
  - `test_threshold_at_fpr_respects_limit`: 정상 점수 1000개로 구한 임계값에서 실제 FPR ≤ 0.05
  - `test_metrics_single_class_returns_nan_not_crash`: 한 클래스뿐이면 예외 없이 NaN
  - `test_benchmark_model_keys` (`importorskip("torch")`): 작은 `nn.Sequential`로 키가 모두 있고 `params_m > 0`, `latency_ms_cpu > 0`

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 구현** — FLOPs는 `torch.utils.flop_counter.FlopCounterMode`, 지연은 워밍업 5회 뒤 `runs`회 중앙값, 메모리는 `tracemalloc` 대신 프로세스 RSS 변화로 근사하고 그 사실을 docstring에 적는다.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 체크포인트**

---

### Task 7: OCR과 재무 지표

**Files:**
- Create: `src/receiptguard/ocr.py`, `src/receiptguard/finance.py`, `tests/test_finance.py`, `tests/test_ocr.py`

**Interfaces:**
- Consumes: `parse_amount`
- Produces:
  - `read_total(img: PIL.Image.Image, box: tuple, engine: str = "easyocr") -> tuple[float | None, str]` — 총액 줄(박스를 가로로 영수증 폭까지 넓힌 영역)을 OCR해 (값, 원문). 읽기 실패는 `(None, "")`
  - `locate_total_from_ocr(results: list[tuple[box, str, float]]) -> tuple[box, float] | None` — OCR 결과 전체에서 `TOTAL` 계열 단어와 같은 행의 가장 큰 숫자를 총액으로
  - `financial_error_rate(pred: float | None, true: float) -> float` — `pred is None`이면 1.0, 아니면 `|pred−true|/true`
  - `monthly_underestimate(true_totals, pred_totals, n: int = 30, trials: int = 1000, seed: int = 0) -> dict` — 키: `mean, ci_low, ci_high` (월 합계의 과소평가율: `(pred_sum−true_sum)/true_sum`, 음수가 과소)
  - `missed_forgery_amount(is_forged: np.ndarray, flagged: np.ndarray, amount_delta: np.ndarray) -> float`
  - `risk_at_prevalence(y_true, y_score, amount_delta, threshold, prevalence: float, review_cost: float = 1.0, n_receipts: int = 1000) -> dict` — 키: `missed_amount, false_alarms, review_cost_total`

- [ ] **Step 1: 실패하는 테스트 작성**
  - `test_financial_error_rate`: `(18900, 48900) → 30000/48900`, `(None, 100) → 1.0`, `(100,100) → 0.0`
  - `test_monthly_underestimate_detects_bias`: 모든 예측이 실제의 0.87배면 `mean ≈ -0.13`이고 `ci_low <= mean <= ci_high`
  - `test_monthly_underestimate_handles_none_as_zero`: 예측에 `None`이 섞여도 계산됨
  - `test_missed_forgery_amount`: 위조 3건 중 2번째만 탐지되면 1·3번째 `amount_delta` 합
  - `test_risk_at_prevalence_scales_with_prevalence`: 발생률 5%의 `missed_amount`가 1%의 약 5배
  - `test_locate_total_from_ocr_picks_total_row`: `[("SUBTOTAL","18.00"),("TOTAL","20.00"),("CASH","20.00")]` 형태의 가짜 OCR 결과에서 20.00 줄을 고른다
  - `test_read_total_returns_none_on_blank_image` (`importorskip("easyocr")` 또는 pytesseract): 빈 흰 이미지에서 `(None, "")`

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 구현** — 한 번 만든 OCR 리더는 모듈 수준에서 재사용(첫 호출만 느림). 엔진은 `easyocr`와 `tesseract` 중 선택, 둘 다 없으면 `RuntimeError`에 설치 안내를 담아 알린다.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 체크포인트**

---

### Task 8: 평가 행렬 실행과 그래프

**Files:**
- Create: `src/receiptguard/evaluate.py`

**Interfaces:**
- Consumes: Task 1~7의 함수 전부
- Produces:
  - `evaluate_models(manifest_path: str, weights: dict[str, str], scenarios: list[str], out_dir: str, split: str = "test", seed: int = 0, include_control: bool = True) -> pandas.DataFrame` — 행: (model, scenario), 열: Task 6 지표 + 벤치마크 지표. `out_dir/results.csv` 저장.
  - `evaluate_ocr(manifest_path, scenarios, out_dir, engine="easyocr", split="test") -> pandas.DataFrame` — 시나리오별 FER 평균, 읽기 실패율, 월 과소평가. `out_dir/ocr_results.csv` 저장.
  - `evaluate_risk(results_scores_path, prevalences=(0.01,0.05,0.10)) -> pandas.DataFrame` — 발생률별 놓친 금액과 검토 비용.
  - `make_figures(out_dir: str) -> list[str]` — 그래프 PNG 경로: 시나리오별 AUC 막대, 정확도-지연 산점도, FER 시나리오 비교, 발생률별 놓친 금액.

- [ ] **Step 1: 스모크 테스트 작성** (`tests/test_evaluate.py`): 합성 영수증 6장, 고전 검출기만, 시나리오 `["original","low_0.25"]`로 `evaluate_models`를 호출하면 `results.csv`에 2행이 있고 `auc` 열이 있다. `make_figures`가 PNG를 1개 이상 만든다.
- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 구현** — 영수증별 점수를 `scores.parquet`(또는 csv)로 저장해 `evaluate_risk`와 그래프가 재사용. 같은 (model, scenario) 결과가 있으면 건너뛰어 Colab이 끊겨도 이어서 실행.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 결과 점검 (자동 테스트 아님)** — 핵심 3모델 × 3시나리오 결과를 보고 AUC가 0.99를 넘는 경우를 지름길 의심으로 표시하고 대조군 유무 비교를 먼저 돌린다(설계서 §4, §11).
- [ ] **Step 6: 체크포인트**

---

### Task 9: Gradio 데모

**Files:**
- Create: `app.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: `locate_total_from_ocr`, `read_total`, `score_receipt`, `build_model`, `benchmark_model`
- Produces:
  - `analyze(image: PIL.Image.Image | None, model_name: str) -> dict` — 키: `ok: bool, message: str, total: float | None, fraud_prob: float | None, overlay: PIL.Image.Image | None, ms: float`
  - `build_demo() -> gradio.Blocks`

- [ ] **Step 1: 실패하는 테스트 작성**
  - `test_analyze_none_image_returns_not_ok`: `analyze(None, "classical")["ok"] is False`이고 `message`가 비어 있지 않다
  - `test_analyze_blank_image_does_not_crash`: 빈 흰 이미지에서 `ok is False`와 "총액을 찾지 못함" 류의 메시지
  - `test_analyze_returns_timing`: 합성 영수증에서 `ms > 0`
  - `test_analyze_rejects_non_image_bytes`: 이미지가 아닌 입력에서 예외 없이 `ok is False`

- [ ] **Step 2: 실패 확인** → FAIL
- [ ] **Step 3: 구현** — OCR로 총액을 찾고(실패하면 실패 메시지), 총액 주변 패치를 점수화하고, 의심 영역을 박스로 겹쳐 그린다. 모델은 처음 선택될 때 로드해 캐시. 화면에는 읽은 총액, 위조 확률, 처리 시간(ms), 모델 선택을 표시.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: 실행 확인** — `python app.py`로 띄워 이미지 한 장을 올려 결과가 화면에 나오는지 눈으로 확인하고 스크린샷을 `docs/demo_*.png`로 저장.
- [ ] **Step 6: 체크포인트**

---

### Task 10: Colab 노트북, README, 노션 초안

**Files:**
- Create: `notebooks/receiptguard_colab.ipynb`, `README.md`, `docs/notion_draft.md`

**Interfaces:**
- Consumes: 전 단계. 새 함수 없음.

- [ ] **Step 1: 노트북 작성** — 셀 순서: 드라이브 마운트와 `receipt/` 폴더 경로 → `pip install -r requirements.txt` → `build_manifest` → 학습(핵심 3모델, 모델별 가중치를 드라이브에 저장하고 있으면 건너뜀) → `evaluate_models` → `evaluate_ocr` → `evaluate_risk` → `make_figures` → 데모 실행 셀. 각 셀 첫 줄에 "이미 결과 있으면 건너뜀" 로직. 확장 모델(`resnet50`, `convnext_tiny`, `deit_tiny_patch16_224`)과 지름길 비교는 `RUN_EXTRA = False` 스위치 뒤에 둔다.
- [ ] **Step 2: 노트북 검증** — 로컬에서 `limit=20` 스모크 설정(`SMOKE=True`)으로 첫 5개 셀이 에러 없이 도는지 확인. (Colab 전체 실행은 사람이 한다.)
- [ ] **Step 3: `README.md`** — 폴더 구조, Colab 실행 순서, 데이터 출처와 라이선스(SROIE CC-BY-4.0, CORD CC BY 4.0), 한계(합성 위조, SROIE 손글씨 총액, ONNX CPU 지연은 모바일 대용치).
- [ ] **Step 4: `docs/notion_draft.md`** — 맨 위 "질문 + 핵심 발견 3줄", 선행연구 표(설계서 §1의 링크), 방법, 결과 그래프 자리(`results/figures/*.png`), 재무 위험, 모바일 적합성, 데모 스크린샷, 한계. **숫자는 `results/*.csv`에서 복사한 값으로만 채우고 실행 전에는 `TODO(결과)` 자리표시자로 둔다.**
- [ ] **Step 5: 체크포인트**

---

## 선택 확장 (핵심이 끝난 뒤, 설계서의 "다음/마지막" 순서)

- 규칙 기반 일관성 검사(품목 합계 vs 총액): CORD에서만 동작, `consistency.py`로 Task 7의 OCR 결과를 사용.
- 지름길 ablation: `include_control` 유무로 `classical`과 `mobilenetv3_large_100`만 재학습·재평가.
- `resnet50`, `convnext_tiny`, `deit_tiny_patch16_224` 추가 학습.
- WildReceipt 교차 검증(다운로드 가능 확인 후), Find it again 실제 위조 테스트.
- 초해상 시나리오 `up_0.25_sr`(OpenCV `dnn_superres`, 실패 시 건너뜀).
- 위조 일관성 단계: `forge_total(..., coherent: bool)`로 총액만 고치는 경우와 같은 금액이 적힌 관련 줄(소계 등)까지 함께 고치는 경우를 비교. SROIE의 손글씨 총액이 있는 이미지는 제외 후보로 감사(Task 1 Step 5)에서 비율을 기록.
- 2만 장 데이터(정체 확인 후)를 `data.py`에 데이터셋 어댑터로 추가.

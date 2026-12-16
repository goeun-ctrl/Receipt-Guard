# ReceiptGuard: 영수증 금액 무결성 점검

영수증 총액이 틀리는 두 원인, **AI의 오독(OCR 오류)** 과 **누군가의 위변조**가 사진 품질이 나빠질 때 얼마나 위험해지는지를 같은 잣대로 비교하고, 위변조 탐지가 폰에 올릴 만큼 가벼운지 측정합니다.

- **결과 보고서:** [docs/ReceiptGuard_결과보고서.pdf](docs/ReceiptGuard_결과보고서.pdf) (7쪽). 노션용 정리는 [docs/notion_draft.md](docs/notion_draft.md).
- 설계 근거는 [설계서](docs/superpowers/specs/2026-11-01-receiptguard-design.md), 초기 구현 순서는 [구현 계획](docs/superpowers/plans/2026-11-01-receiptguard-implementation.md)에 있습니다.

## 결과 요약

| 질문 | 답 |
|---|---|
| 해상도가 떨어지면? | 0.25배에서 총액 OCR 오차율 중앙값이 SROIE 0.97·CORD 1.00으로 무너지고(원본·0.5배는 거의 0), CNN 위조 탐지 AUC는 0.5대가 된다. 업스케일링은 사라진 정보를 되살리지 못한다. |
| CNN 위조 탐지기는? | 원본에서 위조 vs 정상본 AUC 0.99지만 **대조군(같은 숫자를 다시 그린 정상본)과는 0.54**. 값이 아니라 렌더링 흔적을 본다. 쓸 수 없다. |
| 대안은? | **값의 일관성 검사**(총액 = 품목 합계). 6단계 개선으로 대조군 AUC 0.72 → **0.98**. 최종 구성은 정상 오탐 3.8%에서 위조의 91%를 잡는다(원본, 테스트 212장). |
| 현실 조건에서는? | 이 수치는 **품목 금액과 위치를 정답으로 쓴 상한**이다. 품목을 읽고 위치까지 OCR로 찾으면 AUC 0.77로 내려가 위조 확정은 불가능하고, '일치하면 자동 통과'(정상 64% 통과, 위조 4.2% 새어 나감)로만 쓸 수 있다. |
| 폰에 올릴 만큼 가벼운가? | MobileNetV3 17MB·CPU 약 15ms, 규칙 검사의 읽기 모델 약 15MB(380만 파라미터). 다만 입력 품질이 크기보다 큰 제약이다. |

모든 수치는 `scripts/report_numbers.py`가 `results*/`에서 계산합니다(`docs/report_numbers.json`).

## 빠른 실행

### 환경

`pip install -r requirements.txt` 후 `python -m pytest`(테스트 181개). 큰 실험은 GPU 서버를 권장합니다.

### Colab (초기 CNN 실험)

1. 이 폴더(`receipt/`)를 구글 드라이브 `내 드라이브/receipt`에 올립니다.
2. [`notebooks/receiptguard_colab.ipynb`](notebooks/receiptguard_colab.ipynb)를 Colab에서 열고 위에서 아래로 실행합니다. 처음에는 첫 셀의 `SMOKE = True`로 전체 흐름을 먼저 점검하세요.
3. 결과는 `results/`: `results.csv`(모델×시나리오 성능과 컴퓨팅 지표), `ocr_results.csv`, `risk_results.csv`, `figures/*.png`.

### 서버에서 전체 재현

```bash
# 1) CNN 탐지기 학습·평가 (SMOKE=1은 빠른 점검)
SMOKE=0 RUN_EXTRA=1 RUN_ABLATION=1 python scripts/run_experiment.py
# 2) 열화 인식 학습, 시드 반복 (SEED, TRAIN_SCEN=all|original, RESULTS_DIR)
NUM_WORKERS=24 EPOCHS=5 python scripts/run_augmented.py
# 3) 총액 읽기 모델 미세조정
EPOCHS=8 STEP=1 LR=5e-5 OUT=results_reader2_b python scripts/finetune_reader.py
# 4) 규칙 검사 (PREP=1 로 기대 총액 파일을 먼저 만든다)
PREP=1 python scripts/run_rulecheck.py
ENGINE=easyocr_ft VERIFY=1 SPLIT=val SCENS=original,low_0.5 OUT=results_x python scripts/run_rulecheck.py
#    OCRITEMS=1 (읽은 품목), DETECTED=1 (검출한 위치), MULTI=1 (여러 번 읽기)
# 5) 보고서
python scripts/report_numbers.py && python scripts/make_report.py
```

읽기 모델 가중치는 `RECEIPTGUARD_READER_WEIGHTS`로, 허용 글자는 `RECEIPTGUARD_ALLOW`(예: `"0123456789.,Rp "`)로 지정합니다. 학습된 읽기 가중치는 `results_reader/reader_ft.pt`(v1)와 `results_reader2_b/reader_ft.pt`(최종 v2)에 있습니다(각 약 15MB).

### 판정 데모 (최종 구성)

```bash
> **한글 모델 받기 (데모의 "원" 자동 제외에 필요).** 총액 상자 끝의 "원" 글자를 판별하려고 EasyOCR 한글 모델(`korean_g2`, 약 15MB)을 씁니다.
> 처음 실행할 때 EasyOCR이 자동으로 내려받습니다. 수동으로 받으려면:
>
> ```bash
> curl -L -o korean_g2.zip https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/korean_g2.zip
> unzip korean_g2.zip -d ~/.EasyOCR/model/   # korean_g2.pth
> ```
>
> 영어 모델(`english_g2.pth`)과 글자 검출 모델(`craft_mlt_25k.pth`)도 같은 폴더에 있어야 하며, 없으면 같은 방식으로 자동으로 받습니다.
> `demo/real_kr/`(직접 촬영한 영수증)는 개인정보가 있어 저장소에 없습니다. `demo/run_real.py`는 본인 사진과 주석 파일(`samples.json`)을 같은 구조로 넣어야 돌아갑니다.

python demo/rg_demo.py            # Gradio 화면: [내 영수증 확인] 사진 업로드 + 총액 클릭 + 품목 금액 입력, [샘플로 체험]
python demo/rg_demo.py --batch    # 샘플 10장 × 3종류 × 3화질 판정 → demo/batch_results.csv
python demo/make_captures.py      # 노션용 캡처와 시나리오 그림 → docs/demo_fig/
python demo/eval_forensic.py      # 편집 흔적 신호 평가(정상/위조/대조군) → demo/forensic_results.csv
python demo/run_real.py          # 직접 촬영한 영수증(demo/real_kr/, 개인정보가 있어 저장소 밖으로 내보내지 않음) 판정
python demo/bench_final.py        # 최종 구성의 속도·크기 측정 → docs/bench_final.json
```

읽기 모델 v2(`results_reader2_b/reader_ft.pt`), 확률 검증, 선명도 3구간 보정(오탐 목표 5%)을 그대로 쓰며 CPU(맥)에서도 돌아갑니다. 샘플은 CORD 테스트 분할 10장(`demo/samples/`)이고 품목 금액은 정답 데이터를 쓰는 상한 조건입니다.

### 모델 가중치 (깃에 없음)
이미지 위조 탐지 ResNet50(`results/weights/resnet50.pt`, 94MB)은 용량 때문에 저장소에 올리지 않았습니다. 학교 GPU 서버의 `receipt/results/weights/`에서 복사해 같은 경로에 두거나 `RECEIPTGUARD_CNN_WEIGHTS`로 경로를 지정하세요. 없으면 웹앱(`python demo/rg_demo.py`)은 이미지 모델 판정 없이 동작합니다. 자세한 현황은 `docs/TEAM_HANDOFF.md`를 보세요.

데모: `python app.py` (CNN 탐지기 기준이며 규칙 검사와는 통합하지 않았습니다. `results/weights/`에 학습된 가중치 필요).

## 구성

| 경로 | 역할 |
|---|---|
| `src/receiptguard/data.py` | SROIE/CORD/KORIE 불러오기, 총액 위치 찾기, 영수증 단위 분할 |
| `src/receiptguard/forge.py` | 총액 위조 합성과 대조군(같은 숫자를 다시 그린 정상본) |
| `src/receiptguard/degrade.py` | 시나리오: 원본 / 저해상도 / 업스케일링 |
| `src/receiptguard/patches.py` | 총액 주변 패치 추출, 학습용 데이터셋(시나리오 혼합 지원) |
| `src/receiptguard/models.py`, `train.py` | CNN 모델 목록, 고전 검출기, 학습 |
| `src/receiptguard/metrics.py`, `bench.py` | 탐지 지표, 크기·연산량·CPU 지연·ONNX 지연 |
| `src/receiptguard/ocr.py` | 총액 읽기(여러 번 읽기, 소수·접두어 처리), 글자 검출 |
| `src/receiptguard/reader_ft.py` | 총액 읽기 모델 미세조정(EasyOCR 인식기 + CTC) |
| `src/receiptguard/verify.py` | **확률 기반 검증**: 기대 총액의 표기 후보가 이미지일 확률 |
| `src/receiptguard/rulecheck.py` | **규칙 검사**: 품목 합계 기대값, 읽은 품목 평가 |
| `src/receiptguard/detected.py` | 금액 위치를 OCR로 찾는 현실 조건 평가 |
| `src/receiptguard/calibrate.py` | 해상도(선명도) 구간별 임계값 |
| `src/receiptguard/evaluate.py`, `finance.py` | 평가 행렬, 위험 환산, 재무 지표, 그래프 |
| `scripts/` | 서버 실행, 읽기 모델 학습, 규칙 검사, 보고서 수치·PDF 생성 |
| `app.py` | Gradio 데모(CNN 기준) |

## 방법 요약

- **데이터:** SROIE 875장(RM), CORD v2 972장(Rp), KORIE 644장(KRW, 774장 중). 총액 위치를 확정할 수 있는 영수증만 사용합니다. KORIE는 YOLO 라벨 6번 클래스(Total)를 박스로, 글자 크롭의 `Total` 값을 금액으로 쓰고 이미지 id로 짝지웁니다.
- **분할:** 원본 영수증 단위 70/15/15(학습 1,743 / 검증 374 / 테스트 374). 같은 원본에서 나온 정상본, 위조본, 대조군, 열화본은 같은 분할에 둡니다.
- **위조:** 총액 숫자만 고칩니다(한 자리 교체/삭제/추가, 부풀리기). 같은 숫자를 다시 그린 **대조군**으로 렌더링 흔적 지름길을 점검합니다. 위조를 만든 뒤 열화를 적용합니다.
- **지표:** AUC, 오탐 5%에서의 재현율, `auc_vs_control`(위조 vs 대조군). `auc_vs_genuine`보다 크게 낮으면 지름길을 의심합니다.
- **규칙 검사:** 읽기 모델의 글자별 확률로 '이 이미지가 기대 총액일 확률'을 구해 판정하고, 해상도 3구간별 임계값으로 보정합니다. 평가 대상은 품목 합계가 총액과 정확히 같은 CORD·KORIE 영수증(테스트 212장)입니다.
- **현실성 단계:** 정답 품목 → 읽은 품목(정답 위치) → 읽은 품목(검출한 위치)로 정답 의존을 풀어 봅니다.
- **평가 규칙:** 구성과 임계값은 검증 분할로 정하고 테스트 분할에 적용합니다. 시드 반복은 CNN 비교(3회)에 했습니다.

## 데이터 출처와 라이선스

- SROIE: ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and Information Extraction. Hugging Face 변환본 `jsdnrs/ICDAR2019-SROIE` (CC-BY-4.0).
- KORIE: Mahmoud SalahEldin Kasem, *KORIE: Korean Receipt Dataset for Detection, OCR, and Information Extraction* (GitHub `MahmoudSalah/KORIE`). 저장소에 라이선스 표기가 없으므로 이미지를 재배포하지 않고 출처만 밝힙니다.
- CORD: Naver Clova AI, *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*. `naver-clova-ix/cord-v2` (CC BY 4.0).

## 한계

- **위조가 합성입니다.** 총액만, 항상 값을 바꾸는 위조라 규칙 검사에 유리합니다. 실제 위조 영수증(Find it again 등)으로는 검증하지 못했고, 합성 위조로 학습한 탐지기가 실제 위조에서 약해질 수 있다는 지적이 있습니다(AIForge-Doc).
- **상한 조건:** 규칙 검사의 높은 수치는 품목 금액과 총액 위치를 정답으로 쓴 조건입니다. 품목을 읽고 위치까지 OCR로 찾으면 AUC 0.77로 내려가고, 위조 '확정'은 불가능해 '일치하면 자동 통과' 용도만 가능합니다.
- **적용 범위:** CORD·KORIE 중 품목 합계가 총액과 정확히 같은 영수증(약 90%)에만 적용됩니다. SROIE는 품목이 없어 해당하지 않습니다.
- **테스트 분할 사용 이력:** 같은 테스트 분할을 여러 구성에 적용했습니다. 구성과 임계값은 검증 분할로 정했지만, 소수 `.00`·반올림 문제는 테스트 오탐 목록을 보고 찾았고, 오탐 목표 5%는 테스트 표를 본 뒤 정했으며, 자동 통과 기준(점수 2)은 검증 분할 미리보기에서 본 값입니다.
- **표본이 작습니다:** 테스트 212장. 위조 통과 0건 같은 수치는 신뢰구간이 넓습니다. 규칙 검사는 단일 학습입니다.
- **저해상도:** 0.25배 이하에서는 숫자 정보가 사라져 적발이 약 60%, 현실 조건에서는 사실상 불가능합니다.
- **평균 오차율·월 소비 과소평가율은 쓰지 않았습니다.** 소수점·자릿수 오독의 극단값이 평균을 왜곡합니다. 총액 오차율은 중앙값만 보고합니다.
- 속도는 CPU(ONNX 포함) 지연이며 실제 스마트폰 측정이 아닙니다. OCR 오차 평가는 총액 위치를 아는 상태에서 숫자 읽기만 측정합니다.
- KORIE는 휴대폰 촬영과 스캔 영수증이라 이미 열화되어 있어 '원본'이 깨끗한 기준선이 아니며, 결과를 SROIE·CORD와 평균내지 않고 별도로 봅니다. 금액은 통화(RM, Rp, KRW)별로만 계산하고 합산하지 않습니다.
- SROIE 일부 이미지에는 손글씨 총액이 얹혀 있어, 인쇄된 총액만 고치면 손글씨 금액과 어긋납니다.
- 대조군 의심 비율이 정상본보다 높은 것은 합성 렌더링이 남기는 지운 흔적을 OCR이 숫자로 읽는 측정 부산물입니다.
- 위조 발생률(1%, 5%, 10%)은 가정값입니다.
- **구현하지 않은 것:** 위조 위치 마스크/픽셀 IoU, 초해상, 부호가 필요한 필드(할인) 처리, 총액 위치까지 OCR로 찾기, 실제 위조 영수증 평가.
- **기각한 시도(효과가 오차 범위):** 두 읽기 모델 앙상블, 점수 집계 방식 변경, 읽는 횟수 7→15번, 저해상도 가중 재학습.

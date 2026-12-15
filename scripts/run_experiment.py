"""노트북(notebooks/receiptguard_colab.ipynb)의 코드 셀을 그대로 이어 붙인 서버용 실행 스크립트.
자동 생성: 노트북을 고치면 이 파일도 다시 만든다.
사용: SMOKE=1|0 RUN_EXTRA=1|0 RUN_ABLATION=1|0 python scripts/run_experiment.py
"""
import os, sys, subprocess
SMOKE = os.environ.get('SMOKE', '0') == '1'
RUN_EXTRA = os.environ.get('RUN_EXTRA', '0') == '1'
RUN_ABLATION = os.environ.get('RUN_ABLATION', '0') == '1'

ON_COLAB = 'google.colab' in sys.modules
if ON_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    PROJECT = '/content/drive/MyDrive/receipt'
else:
    PROJECT = os.path.abspath(os.path.join(os.getcwd(), '..')) if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
os.chdir(PROJECT)
sys.path[:0] = [PROJECT, os.path.join(PROJECT, 'src')]
if ON_COLAB:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)

TAG = '_smoke' if SMOKE else ''
MANIFEST_DIR, RESULTS, WEIGHTS = f'data/manifest{TAG}', f'results{TAG}', f'results{TAG}/weights'
print('PROJECT', PROJECT, '| SMOKE', SMOKE)

# ---- 다음 셀 ----
from receiptguard.data import build_manifest, load_manifest, assign_splits
manifest = os.path.join(MANIFEST_DIR, 'receipts.jsonl')
if not os.path.exists(manifest):
    manifest = build_manifest(MANIFEST_DIR, limit=20 if SMOKE else None)

# KORIE(한국어 영수증 774장, 저작자 공개 구글 드라이브). 라이선스 표기가 없으니 이미지를 재배포하지 말고 출처를 밝힌다.
# 구글 드라이브 내려받기가 막히면(일일 한도) 경고만 내고 SROIE+CORD로 계속한다.
KORIE = {'raw': {'train': '1M3C_xG8Vg47DIbPP2fYpXs6mv5t6YOVq', 'val': '15wXqZUzWaYEJu-rWZwCPuMvHFMZgWQOD',
                 'test': '1UJZIcTX38FnMa8PZHYj--5OJ8-deSMRI'},
         'ocr': {'train': '1I4BzOqKgF7zbNPlNeood4f7g8pi2xh26', 'val': '1v_0iGpBjB5WdWOeKI4C903eeqkRBjTsM',
                 'test': '1GtEzSUA2wTNfOujO67-JEZ_PLpJOdBhg'}}
if not SMOKE and not any(r.dataset == 'korie' for r in load_manifest(manifest)):
    try:
        import gdown
        from receiptguard.data import add_korie
        for kind, files in KORIE.items():
            os.makedirs(f'data/korie_{kind}', exist_ok=True)
            for sp, fid in files.items():
                dst = f'data/korie_{kind}/{sp}.zip'
                if not os.path.exists(dst):
                    gdown.download(id=fid, output=dst, quiet=True)
        print('KORIE 사용/전체:', add_korie(manifest, 'data/korie_raw', 'data/korie_ocr'))
    except Exception as e:  # 내려받기 실패는 치명적이지 않다
        print('KORIE 건너뜀:', e)
receipts = load_manifest(manifest)
splits = assign_splits(receipts, seed=0)
ids = {s: {i for i, v in splits.items() if v == s} for s in ('train', 'val', 'test')}
print(len(receipts), '장 사용 |', {s: len(v) for s, v in ids.items()})

# ---- 다음 셀 ----
from receiptguard.train import train_classical, train_model
from receiptguard.patches import PatchDataset
CORE = ['classical', 'mobilenetv3_large_100', 'efficientnet_b0']
EXTRA = ['resnet50', 'convnext_tiny', 'deit_tiny_patch16_224']
names = CORE + (EXTRA if RUN_EXTRA else [])
EPOCHS = 1 if SMOKE else 5
weights = {}
for name in names:
    path = os.path.join(WEIGHTS, 'classical.pkl' if name == 'classical' else f'{name}.pt')
    if not os.path.exists(path):
        if name == 'classical':
            train_classical(receipts, ids['train'], path)
        else:
            tr = PatchDataset(receipts, ids['train'], 'original', seed=0)
            va = PatchDataset(receipts, ids['val'], 'original', seed=1)
            train_model(name, tr, va, WEIGHTS, epochs=EPOCHS, pretrained=not SMOKE)
    weights[name] = path
weights

# ---- 다음 셀 ----
from receiptguard.degrade import SCENARIOS
from receiptguard.evaluate import (evaluate_models, evaluate_ocr, evaluate_operating_points,
                                   evaluate_risk, make_figures)
scen = ['original', 'low_0.25', 'up_0.25_lanczos'] if SMOKE else SCENARIOS
results = evaluate_models(manifest, weights, scen, RESULTS)
# auc_vs_genuine: 위조 vs 정상 / auc_vs_control: 위조 vs 같은 숫자를 다시 그린 정상(렌더링 흔적 지름길 점검)
results[['model', 'scenario', 'auc', 'auc_vs_genuine', 'auc_vs_control', 'pr_auc', 'recall_at_fpr5',
         'size_mb', 'latency_ms_cpu', 'onnx_latency_ms']]

# ---- 다음 셀 ----
try:
    ocr = evaluate_ocr(manifest, scen, RESULTS, engine='easyocr', limit=40 if SMOKE else None)
    display(ocr) if 'display' in globals() else print(ocr)
except RuntimeError as e:
    print('OCR 건너뜀:', e)
scores_csv = os.path.join(RESULTS, 'scores.csv')
risk = evaluate_risk(scores_csv)                 # 통화별(RM, Rp) 금액. thresholds.json도 저장
ops = evaluate_operating_points(scores_csv)      # 민감도를 올리면 재현율과 검토 부담이 어떻게 변하는가
figs = make_figures(RESULTS)
risk.head(12) if 'display' not in globals() else display(risk.head(12))

# ---- 다음 셀 ----
if RUN_ABLATION:
    nc_w = {}
    for name in ('classical', 'mobilenetv3_large_100'):
        p = os.path.join(WEIGHTS + '_nocontrol', 'classical.pkl' if name == 'classical' else f'{name}.pt')
        if not os.path.exists(p):
            if name == 'classical':
                train_classical(receipts, ids['train'], p, include_control=False)
            else:
                tr = PatchDataset(receipts, ids['train'], 'original', seed=0, include_control=False)
                va = PatchDataset(receipts, ids['val'], 'original', seed=1, include_control=False)
                train_model(name, tr, va, WEIGHTS + '_nocontrol', epochs=EPOCHS, pretrained=not SMOKE)
        nc_w[name] = p
    nc = evaluate_models(manifest, nc_w, scen, RESULTS + '_nocontrol', include_control=True)
    print(nc[['model', 'scenario', 'auc', 'auc_vs_genuine', 'auc_vs_control', 'recall_at_fpr5']])
    naive = evaluate_models(manifest, weights, scen[:1], RESULTS + '_naive', realism='naive')
    print(naive[['model', 'scenario', 'realism', 'auc', 'recall_at_fpr5']])

# ---- 다음 셀 ----
import shutil
# 데모는 이 실행의 가중치 폴더를 그대로 가리킨다(스모크 가중치가 본 실행으로 섞이지 않게 복사하지 않음).
# 임계값(thresholds.json)은 평가 결과 폴더에서 가중치 폴더로 복사한다.
shutil.copy(os.path.join(RESULTS, 'thresholds.json'), os.path.join(WEIGHTS, 'thresholds.json'))
os.environ['RECEIPTGUARD_WEIGHTS'] = os.path.abspath(WEIGHTS)
os.environ['RECEIPTGUARD_MANIFEST'] = os.path.abspath(manifest)
import app
print('데모는 서버에서 실행하지 않음(app.py 참고)')

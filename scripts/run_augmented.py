"""열화 인식 학습: 원본만이 아니라 여러 해상도 시나리오를 섞어 학습하고, 같은 테스트로 다시 평가한다.
본 실험(run_experiment.py)과 같은 분할·매니페스트를 쓰므로 결과를 나란히 비교할 수 있다.
사용: NUM_WORKERS=16 EPOCHS=5 CUDA_VISIBLE_DEVICES=0 python scripts/run_augmented.py
결과: RESULTS_DIR(기본 results_aug)/(results.csv, scores.csv, ...), 가중치: results_aug/weights/
"""
import os
import sys

PROJECT = os.getcwd()
sys.path[:0] = [PROJECT, os.path.join(PROJECT, 'src')]

NUM_WORKERS = int(os.environ.get('NUM_WORKERS', '16'))
EPOCHS = int(os.environ.get('EPOCHS', '5'))
MODELS = os.environ.get('MODELS', 'mobilenetv3_large_100,efficientnet_b0,resnet50').split(',')
SEED = int(os.environ.get('SEED', '0'))  # 학습 표본·초기화 시드(분할과 테스트는 고정)
TRAIN_SCEN = os.environ.get('TRAIN_SCEN', 'all')  # all=열화 인식 학습, original=원본에서만 학습
RESULTS = os.environ.get('RESULTS_DIR', 'results_aug')
WEIGHTS = RESULTS + '/weights'
manifest = 'data/manifest/receipts.jsonl'

from receiptguard.data import load_manifest, assign_splits
from receiptguard.degrade import SCENARIOS
from receiptguard.evaluate import evaluate_models, evaluate_operating_points, evaluate_risk
from receiptguard.patches import PatchDataset
from receiptguard.train import train_model

receipts = load_manifest(manifest)
splits = assign_splits(receipts, seed=0)
ids = {s: {i for i, v in splits.items() if v == s} for s in ('train', 'val', 'test')}
train_scen = SCENARIOS if TRAIN_SCEN == 'all' else 'original'
print(len(receipts), '장 |', {s: len(v) for s, v in ids.items()}, '| 학습 시나리오:', train_scen, '| seed', SEED, flush=True)

weights = {}
for name in MODELS:
    path = os.path.join(WEIGHTS, f'{name}.pt')
    if not os.path.exists(path):
        import numpy as np, torch
        torch.manual_seed(SEED); np.random.seed(SEED)
        tr = PatchDataset(receipts, ids['train'], train_scen, seed=SEED)
        va = PatchDataset(receipts, ids['val'], train_scen, seed=SEED + 1)
        train_model(name, tr, va, WEIGHTS, epochs=EPOCHS, num_workers=NUM_WORKERS)
    weights[name] = path

results = evaluate_models(manifest, weights, SCENARIOS, RESULTS)
print(results[['model', 'scenario', 'auc', 'auc_vs_genuine', 'auc_vs_control', 'recall_at_fpr5']].round(3).to_string(), flush=True)
scores_csv = os.path.join(RESULTS, 'scores.csv')
evaluate_risk(scores_csv)
evaluate_operating_points(scores_csv)
print('완료', flush=True)

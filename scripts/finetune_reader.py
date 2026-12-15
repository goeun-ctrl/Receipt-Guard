"""총액 읽기 모델(EasyOCR 인식기) 미세조정. 학습 분할로 학습하고 검증 분할에서 읽기 정확도를 확인한다.
사용: EPOCHS=20 NUM_WORKERS=16 CUDA_VISIBLE_DEVICES=0 python scripts/finetune_reader.py
결과: results_reader/reader_ft.pt(가장 좋은 에폭), results_reader/reader_log.csv
"""
import csv
import os
import sys

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'src')]
import easyocr
import torch

from receiptguard.data import assign_splits, load_manifest
from receiptguard.degrade import SCENARIOS
from receiptguard.reader_ft import TotalCropDataset, exact_match_rate, finetune_ctc

EPOCHS = int(os.environ.get('EPOCHS', '20'))
WORKERS = int(os.environ.get('NUM_WORKERS', '16'))
LR = float(os.environ.get('LR', '1e-4'))
OUT = os.environ.get('OUT', 'results_reader')
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

receipts = load_manifest('data/manifest/receipts.jsonl')
sp = assign_splits(receipts, seed=0)
ids = {s: {i for i, v in sp.items() if v == s} for s in ('train', 'val')}
LOW = float(os.environ.get('LOWRES_WEIGHT', '1'))  # 저해상도(0.25배, 0.25배→업스케일) 시나리오를 뽑는 상대 가중치
W = [LOW if sc in ('low_0.25', 'up_0.25_lanczos', 'up_0.25_bicubic') else 1.0 for sc in SCENARIOS]
train = TotalCropDataset(receipts, ids['train'], scenario_weights=W)
print('학습 크롭 수(영수증):', len(train), '| 검증:', len(TotalCropDataset(receipts, ids['val'])), flush=True)

rd = easyocr.Reader(['en'], gpu=(dev == 'cuda'), verbose=False)
model, conv = rd.recognizer, rd.converter


def val_acc():
    """검증 분할 정확도: 시나리오별, 가장 읽기 좋은 크롭(2배 확대) 한 가지로 잰다."""
    out = {}
    for sc in SCENARIOS:
        ds = TotalCropDataset(receipts, ids['val'], fixed_scenario=sc, fixed_variant=(2.0, 0.0, 0.4))
        out[sc] = exact_match_rate(model, conv, ds, device=dev)
    return out


rows = []
base = val_acc()
print('미세조정 전 검증 정확도:', {k: round(v, 3) for k, v in base.items()}, flush=True)
rows.append({'epoch': 0, 'loss': '', **{k: round(v, 4) for k, v in base.items()}})
best, best_state = sum(base.values()) / len(base), None
STEP = int(os.environ.get('STEP', '2'))
for start in range(0, EPOCHS, STEP):
    hist = finetune_ctc(model, conv, train, epochs=min(STEP, EPOCHS - start), lr=LR, batch_size=32, device=dev,
                        num_workers=WORKERS, log=lambda m: print(m, flush=True))
    acc = val_acc()
    ep = start + min(STEP, EPOCHS - start)
    mean = sum(acc.values()) / len(acc)
    print(f'epoch {ep} 검증 정확도:', {k: round(v, 3) for k, v in acc.items()}, '평균', round(mean, 3), flush=True)
    rows.append({'epoch': ep, 'loss': round(hist[-1], 4), **{k: round(v, 4) for k, v in acc.items()}})
    if mean > best:
        best = mean
        torch.save(model.state_dict(), os.path.join(OUT, 'reader_ft.pt'))
        print('  → 최고 기록, 저장', flush=True)
with open(os.path.join(OUT, 'reader_log.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print('완료', flush=True)

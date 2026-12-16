"""휴대폰 사진 증강 학습: 같은 학습 영수증(train 분할)으로 ResNet50을 다시 학습하되, 패치마다 휴대폰 사진 같은 변형을 무작위로 입힌다.
(배율 0.7~1.6배, ±8° 기울임, 한쪽이 어두운 그림자, 흐림, 잡음, 색 틴트, JPEG). 라벨과 무관하게 정상·위조 모두 같은 분포로 입힌다.
검증 분할도 같은 변형을 써서 가장 좋은 에폭을 고른다. 직접 모은 휴대폰 사진은 학습·검증에 쓰지 않는다(시험 전용).
사용: NUM_WORKERS=8 EPOCHS=5 CUDA_VISIBLE_DEVICES=0 python scripts/run_phone_aug.py   → results_phone/weights/resnet50.pt
"""
import io
import os
import sys
import zlib

PROJECT = os.getcwd()
sys.path[:0] = [PROJECT, os.path.join(PROJECT, 'src')]
import numpy as np
from PIL import Image, ImageFilter

from receiptguard.data import load_manifest, assign_splits
from receiptguard.degrade import apply_scenario, scale_box, SCENARIOS
from receiptguard.patches import PatchDataset, KIND_ORDER, _variant, crop_patch
from receiptguard.train import train_model

NUM_WORKERS = int(os.environ.get('NUM_WORKERS', '8'))
EPOCHS = int(os.environ.get('EPOCHS', '5'))
SEED = int(os.environ.get('SEED', '0'))
RESULTS = os.environ.get('RESULTS_DIR', 'results_phone')


def phone_look(patch: Image.Image, rng) -> Image.Image:
    a = np.asarray(patch).astype(np.float32)
    h, w, _ = a.shape
    ang = rng.uniform(0, 2 * np.pi); amp = rng.uniform(0, 0.45) if rng.random() < 0.7 else 0.0  # 그림자(한쪽이 어두움)
    yy, xx = np.mgrid[0:h, 0:w]
    g = (np.cos(ang) * (xx - w / 2) / w + np.sin(ang) * (yy - h / 2) / h)
    a *= (1 - amp * np.clip(g * 2 + 0.5, 0, 1))[..., None]
    a *= rng.uniform(0.85, 1.15, 3)[None, None, :] * rng.uniform(0.8, 1.2)  # 색 틴트, 밝기
    if rng.random() < 0.5:
        a += rng.normal(0, rng.uniform(1, 7), a.shape)  # 센서 잡음
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.6)))  # 초점·손떨림 흐림
    if rng.random() < 0.6:
        buf = io.BytesIO(); img.save(buf, format='JPEG', quality=int(rng.integers(40, 91))); buf.seek(0)
        img = Image.open(buf).convert('RGB')
    return img


class PhonePatchDataset(PatchDataset):
    def __getitem__(self, i):
        import torch
        r, kind = self.items[i]
        rng = np.random.default_rng([self.seed, zlib.crc32(r.id.encode()), KIND_ORDER.index(kind)])  # 위조 내용은 고정
        img = r.load_image()
        src, box, _ = _variant(r, img, kind, rng, self.realism)
        scen = self.scenario_for(r.id)
        deg = apply_scenario(src, scen)
        sbox = scale_box(box, scen, img.size)
        ar = np.random.default_rng()  # 변형은 에폭마다 다르게
        s = ar.uniform(0.7, 1.6)  # 사진 속 글자 크기가 학습 영수증과 다르다
        big = int(round(self.size * s * 1.3))
        p = crop_patch(deg, sbox, big, jitter=int(self.size * s / 8), rng=ar)
        p = p.rotate(float(ar.uniform(-8, 8)), resample=Image.BICUBIC)
        c = int(round(self.size * s)); o = (big - c) // 2
        p = p.crop((o, o, o + c, o + c)).resize((self.size, self.size), Image.LANCZOS)
        p = phone_look(p, ar)
        x = torch.from_numpy(np.asarray(p).copy()).permute(2, 0, 1).float() / 255.0
        return x, torch.tensor(float(kind == 'forged'))


if __name__ == '__main__':
    receipts = load_manifest('data/manifest/receipts.jsonl')
    splits = assign_splits(receipts, seed=0)
    ids = {s: {i for i, v in splits.items() if v == s} for s in ('train', 'val')}
    import torch
    torch.manual_seed(SEED); np.random.seed(SEED)
    tr = PhonePatchDataset(receipts, ids['train'], 'original', seed=SEED)
    va = PhonePatchDataset(receipts, ids['val'], 'original', seed=SEED + 1)
    if os.environ.get('SMOKE'):
        x, y = tr[0]; print('smoke', x.shape, float(y), len(tr), len(va)); sys.exit()
    print(len(receipts), '장 |', {s: len(v) for s, v in ids.items()}, flush=True)
    print(train_model('resnet50', tr, va, RESULTS + '/weights', epochs=EPOCHS, num_workers=NUM_WORKERS), flush=True)

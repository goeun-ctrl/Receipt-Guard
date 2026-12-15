"""SROIE/CORD 매니페스트 생성, 총액 위치 찾기, 영수증 단위 분할."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image, ImageOps

_NUM = re.compile(r"\d[\d.,]*")
_GOOD = re.compile(r"TOTAL|AMOUNT|AMT|DUE|PAYABLE|ROUND|NETT|NET|SUM|GRAND", re.I)
_BAD = re.compile(
    r"CASH|CHANGE|TENDER|PAID|PAYMENT|VISA|MASTER|CARD|DEBIT|CREDIT|BALANCE|GST|TAX|"
    r"SUBTOTAL|SUB-TOTAL|SUB TOTAL|DISC",
    re.I,
)


@dataclass
class Receipt:
    id: str
    dataset: str
    image_path: str
    width: int
    height: int
    total_text: str
    total_value: float
    box: tuple
    row_texts: list = field(default_factory=list)
    dup_group: str = ""

    def load_image(self) -> Image.Image:
        """RGB로 불러온다. EXIF 회전은 박스 좌표계(width,height)와 맞을 때만 적용한다."""
        im = Image.open(self.image_path)
        im.load()
        rot = ImageOps.exif_transpose(im)
        if rot.size == (self.width, self.height) or im.size != (self.width, self.height):
            im = rot
        return im.convert("RGB")


def parse_amount(text: str | None) -> float | None:
    """'1,591,600'→1591600, 'RM 9.00'→9.0, 'Rp1.500'→1500(점이 천 단위). 숫자 없으면 None."""
    if not text:
        return None
    m = _NUM.search(text)
    if not m:
        return None
    s = m.group(0).rstrip(".,")
    if not s:
        return None
    dots, commas = s.count("."), s.count(",")
    if dots and commas:
        dec = max(s.rfind("."), s.rfind(","))
        frac = s[dec + 1:]
        whole = re.sub(r"[.,]", "", s[:dec])
        s = whole + "." + frac if len(frac) <= 2 else re.sub(r"[.,]", "", s)
    elif dots or commas:
        sep = "." if dots else ","
        n = dots or commas
        frac = s.rsplit(sep, 1)[1]
        if n > 1 or len(frac) == 3:
            s = s.replace(sep, "")  # 천 단위 구분 기호
        else:
            s = s.replace(sep, ".")  # 소수점
    try:
        return float(s)
    except ValueError:
        return None


def _row_text(words, boxes, i) -> str:
    y0, y1 = boxes[i][1], boxes[i][3]
    return " ".join(w for w, b in zip(words, boxes) if y0 <= (b[1] + b[3]) / 2 <= y1)


def locate_sroie_total(words, boxes, total_text) -> tuple | None:
    """총액과 같은 값의 단어 중 TOTAL 계열 줄을 고르고 CASH 계열 줄은 피한다."""
    target = parse_amount(total_text)
    if target is None:
        return None
    hits = [i for i, w in enumerate(words)
            if _NUM.search(w) and parse_amount(w) is not None and abs(parse_amount(w) - target) < 1e-6]
    if not hits:
        return None
    if len(hits) == 1:
        return tuple(boxes[hits[0]])
    rows = {i: _row_text(words, boxes, i) for i in hits}
    good = [i for i in hits if _GOOD.search(rows[i]) and not _BAD.search(rows[i])]
    if good:
        return tuple(boxes[good[0]])
    nobad = [i for i in hits if not _BAD.search(rows[i])]
    if len(nobad) == 1:
        return tuple(boxes[nobad[0]])
    return None


def _cord_total(ground_truth: str):
    g = json.loads(ground_truth)
    lines = [l for l in g["valid_line"] if l["category"] == "total.total_price"]
    xs, ys, texts = [], [], []
    for l in lines:
        for w in l["words"]:
            if w.get("is_key", 0):
                continue
            q = w["quad"]
            xs += [q["x1"], q["x2"], q["x3"], q["x4"]]
            ys += [q["y1"], q["y2"], q["y3"], q["y4"]]
            texts.append(w["text"])
    if not xs:
        return None
    gt = (g["gt_parse"].get("total") or {}).get("total_price")
    text = gt if isinstance(gt, str) and gt else " ".join(texts)
    keys = [w["text"] for l in lines for w in l["words"] if w.get("is_key", 0)]
    return g["meta"]["image_size"], text, (min(xs), min(ys), max(xs), max(ys)), keys


def write_manifest(receipts: list, path: str) -> str:
    """이미지 경로를 매니페스트 폴더 기준 '/' 상대경로로 저장한다. 임시 파일에 쓴 뒤 교체하므로
    중간에 끊겨도 반쪽짜리 매니페스트가 남지 않는다."""
    base = os.path.dirname(os.path.abspath(path))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in receipts:
            d = asdict(r)
            d["box"] = list(r.box)
            try:
                d["image_path"] = os.path.relpath(os.path.abspath(r.image_path), base).replace("\\", "/")
            except ValueError:
                d["image_path"] = r.image_path.replace("\\", "/")
            f.write(json.dumps(d, ensure_ascii=False) + chr(10))
    os.replace(tmp, path)
    return path


def _dhash(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("L").resize((17, 16), Image.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def compute_dup_groups(receipts: list, max_bits: int = 8) -> dict:
    """같은 영수증이 다른 id로 들어 있는 경우(완전 동일 파일, 또는 총액이 같고 dHash가 거의 같은
    재압축본)를 한 그룹으로 묶는다. 분할을 그룹 단위로 해서 train/test 누수를 막는다."""
    parent = {r.id: r.id for r in receipts}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    info = {}
    for r in receipts:
        try:
            with open(r.image_path, "rb") as f:
                data = f.read()
            img = Image.open(io.BytesIO(data))
            img.draft("L", (256, 256))
            info[r.id] = (hashlib.md5(data).hexdigest(), _dhash(img))
        except Exception:
            continue  # 읽을 수 없는 파일은 자기 자신만의 그룹
    buckets: dict = {}
    for r in receipts:
        if r.id in info:
            buckets.setdefault((r.dataset, r.total_text), []).append(r.id)
    for ids in buckets.values():
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if info[a][0] == info[b][0] or int((info[a][1] != info[b][1]).sum()) <= max_bits:
                    union(a, b)
    return {r.id: find(r.id) for r in receipts}


def refresh_manifest(path: str) -> int:
    """기존 매니페스트의 경로를 이식 가능한 형태로 고치고 중복 그룹을 계산해 다시 저장한다.
    중복으로 묶인 영수증 수를 돌려준다."""
    rs = load_manifest(path)
    g = compute_dup_groups(rs)
    for r in rs:
        r.dup_group = g[r.id]
    write_manifest(rs, path)
    sizes: dict = {}
    for v in g.values():
        sizes[v] = sizes.get(v, 0) + 1
    return sum(n for n in sizes.values() if n > 1)


def build_manifest(out_dir: str, limit: int | None = None) -> str:
    """두 데이터셋을 내려받아 이미지를 저장하고 receipts.jsonl을 만든다. 제외율과 중복 수를 출력한다."""
    from datasets import Image as HFImage
    from datasets import load_dataset

    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    path = os.path.join(out_dir, "receipts.jsonl")
    stats, rows = {}, []

    def save(split_tag, i, data):
        p = os.path.join(img_dir, f"{split_tag}_{i}.jpg")
        with open(p, "wb") as g:
            g.write(data)  # 원본 바이트 그대로(재압축 없음)
        return p

    for tag, name, splits in (("sroie", "jsdnrs/ICDAR2019-SROIE", ["train", "test"]),
                              ("cord", "naver-clova-ix/cord-v2", ["train", "validation", "test"])):
        kept = total = 0
        for sp in splits:
            ds = load_dataset(name, split=sp).cast_column("image", HFImage(decode=False))
            n = len(ds) if limit is None else min(limit, len(ds))
            for i in range(n):
                row = ds[i]
                total += 1
                rid = f"{tag}_{sp}_{i}"
                if tag == "sroie":
                    t = row["entities"].get("total")
                    box = locate_sroie_total(row["words"], row["bboxes"], t)
                    v = parse_amount(t)
                    if box is None or v is None:
                        continue
                    W, H = row["image_size"]["width"], row["image_size"]["height"]
                    words, boxes = row["words"], row["bboxes"]
                    rt = [w for w, b in zip(words, boxes) if box[1] <= (b[1] + b[3]) / 2 <= box[3]]
                else:
                    res = _cord_total(row["ground_truth"])
                    if res is None:
                        continue
                    size, t, box, rt = res
                    v = parse_amount(t)
                    if v is None:
                        continue
                    W, H = size["width"], size["height"]
                p = save(f"{tag}_{sp}", i, row["image"]["bytes"])
                rows.append(Receipt(rid, tag, p, W, H, t, v, tuple(int(x) for x in box), rt))
                kept += 1
        stats[tag] = (kept, total)
    g = compute_dup_groups(rows)
    for r in rows:
        r.dup_group = g[r.id]
    write_manifest(rows, path)
    for tag, (k, t) in stats.items():
        print(f"{tag}: 사용 {k}/{t} (제외 {t - k}장, {100 * (t - k) / max(t, 1):.1f}%)")
    n_dup = len(rows) - len(set(g.values()))
    print(f"중복 영수증 {n_dup}장을 같은 그룹으로 묶음(분할 시 같은 쪽에 둠)")
    return path


KORIE_TOTAL_CLASS = 6  # 글자 크롭 크기와 YOLO 박스 크기를 맞춰 확인함(val 크롭 29개 모두 6번)


def korie_total_box(label_text: str, width: int, height: int) -> tuple | None:
    """KORIE YOLO 라벨(클래스 중심x 중심y 너비 높이, 0~1)에서 총액 박스를 픽셀로 돌려준다.
    총액 박스가 정확히 하나가 아니면 어느 것인지 알 수 없으므로 None."""
    boxes = []
    for line in label_text.splitlines():
        p = line.split()
        if len(p) == 5 and p[0] == str(KORIE_TOTAL_CLASS):
            cx, cy, w, h = (float(v) for v in p[1:])
            boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    if len(boxes) != 1:
        return None
    x0, y0, x1, y1 = boxes[0]
    box = (max(0, round(x0 * width)), max(0, round(y0 * height)),
           min(width, round(x1 * width)), min(height, round(y1 * height)))
    return box if box[2] > box[0] and box[3] > box[1] else None


def clean_korie_amount(text: str) -> str:
    """KORIE 총액 값에는 '1, 000'처럼 쉼표 뒤 공백이나 깨진 글자가 섞여 있다. 숫자와 구분 기호만 남기고
    천 단위 쉼표 형식('24,000')으로 맞춘다. 원화에는 소수점이 없으므로 이 형식이 아니면(예: '39,00',
    값이 잘린 경우) 빈 문자열을 돌려줘 호출한 쪽이 버리게 한다."""
    s = re.sub(r"[^\d.,]", "", text).replace(".", ",")
    return s if re.fullmatch(r"\d{1,3}(,\d{3})*|\d+", s) else ""


def add_korie(manifest_path: str, raw_dir: str, ocr_dir: str) -> tuple[int, int]:
    """KORIE(한국어 영수증)를 매니페스트에 추가한다. raw_dir의 train/val/test.zip(이미지+YOLO 라벨)과
    ocr_dir의 train/val/test.zip(글자 크롭 값, '<IMG>_Total.txt')을 영수증 id로 짝짓는다.
    두 쪽의 train/val/test 나누기가 서로 다르므로 폴더는 무시하고 우리 분할을 새로 만든다.
    여러 번 불러도 같은 결과(기존 korie 항목은 교체). (사용 수, 이미지 수)를 돌려준다."""
    import zipfile

    base = os.path.dirname(os.path.abspath(manifest_path))
    img_dir = os.path.join(base, "images")
    os.makedirs(img_dir, exist_ok=True)
    texts: dict = {}
    for sp in ("train", "val", "test"):
        with zipfile.ZipFile(os.path.join(ocr_dir, sp + ".zip")) as z:
            for n in z.namelist():
                m = re.search(r"(IMG\d+)_Total\.txt$", n)
                if m:
                    texts.setdefault(m.group(1), clean_korie_amount(z.read(n).decode("utf-8", "replace")))
    rows, total = [], 0
    for sp in ("train", "val", "test"):
        with zipfile.ZipFile(os.path.join(raw_dir, sp + ".zip")) as z:
            names = z.namelist()
            labels = {re.search(r"(IMG\d+)", n).group(1): n for n in names if "/labels/" in n and n.endswith(".txt")}
            for n in names:
                if "/images/" not in n or n.endswith("/"):
                    continue
                total += 1
                iid = re.search(r"(IMG\d+)", n).group(1)
                t = texts.get(iid)
                v = parse_amount(t)
                if v is None or v <= 0 or iid not in labels:
                    continue
                data = z.read(n)
                im = Image.open(io.BytesIO(data))
                W, H = im.size
                box = korie_total_box(z.read(labels[iid]).decode("utf-8", "replace"), W, H)
                if box is None:
                    continue
                p = os.path.join(img_dir, f"korie_{iid}{os.path.splitext(n)[1].lower()}")
                with open(p, "wb") as g:
                    g.write(data)
                rows.append(Receipt(f"korie_{iid}", "korie", p, W, H, t, v, box, []))
    old = [r for r in load_manifest(manifest_path) if r.dataset != "korie"] if os.path.getsize(manifest_path) else []
    allr = old + rows
    g = compute_dup_groups(allr)
    for r in allr:
        r.dup_group = g[r.id]
    write_manifest(allr, manifest_path)
    return len(rows), total


def _resolve_image_path(raw: str, base: str) -> str:
    """Windows 구분자나 예전 상대경로로 저장된 매니페스트도 이 매니페스트 폴더 기준으로 찾는다."""
    p = raw.replace("\\", "/")
    if os.path.isabs(p) and os.path.exists(p):
        return p
    cand = os.path.join(base, p)
    if os.path.exists(cand):
        return cand
    i = p.find("images/")
    return os.path.join(base, p[i:]) if i >= 0 else cand


def load_manifest(path: str) -> list[Receipt]:
    out = []
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            d["box"] = tuple(d["box"])
            d["image_path"] = _resolve_image_path(d["image_path"], base)
            out.append(Receipt(**d))
    return out


def assign_splits(receipts: list[Receipt], seed: int = 0) -> dict[str, str]:
    """데이터셋별로 70/15/15. 중복으로 묶인 영수증(dup_group)은 항상 같은 쪽에 둔다(누수 방지)."""
    rng = np.random.default_rng(seed)
    out: dict[str, str] = {}
    for ds in sorted({r.dataset for r in receipts}):
        rs = [r for r in receipts if r.dataset == ds]
        groups: dict = {}
        for r in rs:
            groups.setdefault(r.dup_group or r.id, []).append(r.id)
        keys = sorted(groups)
        n_tr, n_va = round(len(rs) * 0.70), round(len(rs) * 0.15)
        cum = 0
        for k in rng.permutation(len(keys)):
            split = "train" if cum < n_tr else ("val" if cum < n_tr + n_va else "test")
            for i in groups[keys[k]]:
                out[i] = split
            cum += len(groups[keys[k]])
    return out

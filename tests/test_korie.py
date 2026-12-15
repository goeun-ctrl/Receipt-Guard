import io
import zipfile

from PIL import Image

from receiptguard.data import add_korie, korie_total_box, load_manifest, parse_amount


def test_korie_total_box_converts_yolo_class6_to_pixels():
    label = "4 0.5 0.5 0.2 0.1\n6 0.5 0.25 0.4 0.1\n"
    assert korie_total_box(label, 200, 400) == (60, 80, 140, 120)


def test_korie_total_box_requires_exactly_one_total_box():
    assert korie_total_box("4 0.5 0.5 0.2 0.1\n", 200, 400) is None
    assert korie_total_box("6 0.5 0.2 0.4 0.1\n6 0.5 0.6 0.4 0.1\n", 200, 400) is None


def test_korie_total_box_clips_to_image():
    assert korie_total_box("6 0.95 0.5 0.3 0.1", 100, 100) == (80, 45, 100, 55)


def test_parse_amount_handles_korean_won_thousands():
    assert parse_amount("44,400") == 44400.0


def test_clean_korie_amount_removes_spaces_and_garbage():
    from receiptguard.data import clean_korie_amount

    assert clean_korie_amount("1, 000") == "1,000"
    assert clean_korie_amount("2 ,000") == "2,000"
    assert clean_korie_amount("3, 000��") == "3,000"
    assert clean_korie_amount("44,400") == "44,400"
    assert clean_korie_amount("24.000") == "24,000"  # 점을 천 단위로 쓴 영수증
    assert clean_korie_amount("600") == "600"
    # 원화에 소수점은 없다. 천 단위 형식이 아니면 값이 잘렸다고 보고 버린다.
    assert clean_korie_amount("39,00") == ""
    assert clean_korie_amount("176,00") == ""


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)


def _png(size=(200, 400)):
    b = io.BytesIO()
    Image.new("RGB", size, "white").save(b, "PNG")
    return b.getvalue()


def make_korie(tmp_path):
    raw, ocr = tmp_path / "raw", tmp_path / "ocr"
    raw.mkdir(), ocr.mkdir()
    # 분할 폴더가 영수증 이미지와 글자 값에서 서로 달라도 id로 짝지어야 한다.
    _zip(raw / "train.zip", {"train/images/IMG00001.png": _png(), "train/labels/IMG00001.txt": "6 0.5 0.25 0.4 0.1\n",
                             "train/images/IMG00002.png": _png(), "train/labels/IMG00002.txt": "4 0.5 0.5 0.2 0.1\n"})
    _zip(raw / "val.zip", {"val/images/IMG00003.png": _png(), "val/labels/IMG00003.txt": "6 0.5 0.25 0.4 0.1\n"})
    _zip(raw / "test.zip", {"test/images/IMG00004.png": _png(), "test/labels/IMG00004.txt": "6 0.5 0.25 0.4 0.1\n"})
    _zip(ocr / "train.zip", {"train/IMG00003_Total.txt": "5,000", "train/IMG00002_Total.txt": "1,000"})
    _zip(ocr / "val.zip", {"val/IMG00001_Total.txt": "44,400"})
    _zip(ocr / "test.zip", {"test/IMG00004_Total.txt": "총액"})
    return str(raw), str(ocr)


def test_add_korie_pairs_by_id_and_skips_unusable(tmp_path):
    raw, ocr = make_korie(tmp_path)
    man = tmp_path / "m" / "receipts.jsonl"
    man.parent.mkdir()
    man.write_text("")
    kept, total = add_korie(str(man), raw, ocr)
    rs = load_manifest(str(man))
    # 1·3번 사용(값 파일이 이미지와 다른 분할 폴더에 있어도 id로 짝지음). 2번은 총액 박스 없음, 4번은 값이 숫자 아님
    assert {r.id for r in rs} == {"korie_IMG00001", "korie_IMG00003"}
    assert (kept, total) == (2, 4)
    r = {x.id: x for x in rs}["korie_IMG00001"]
    assert r.dataset == "korie" and r.total_value == 44400.0 and r.total_text == "44,400"
    assert r.box == (60, 80, 140, 120) and (r.width, r.height) == (200, 400)
    assert r.dup_group


def test_add_korie_is_idempotent(tmp_path):
    raw, ocr = make_korie(tmp_path)
    man = tmp_path / "m" / "receipts.jsonl"
    man.parent.mkdir()
    man.write_text("")
    add_korie(str(man), raw, ocr)
    add_korie(str(man), raw, ocr)
    assert len(load_manifest(str(man))) == 2

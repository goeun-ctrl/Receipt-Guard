"""Local UI adapter for the team's automatic ResNet pipeline."""
from pathlib import Path
from functools import lru_cache
import base64, io, os, threading, time, zlib
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import analysis_engine as D

HERE=Path(__file__).resolve().parent
app=FastAPI(title='ReceiptGuard',docs_url=None,redoc_url=None)
app.mount('/assets',StaticFiles(directory=HERE/'ui'),name='assets')
lock=threading.Lock()

def encode(image):
    image=image.convert('RGB').copy()
    image.thumbnail((1800,2200))
    out=io.BytesIO(); image.save(out,format='JPEG',quality=92)
    return 'data:image/jpeg;base64,'+base64.b64encode(out.getvalue()).decode()

def model_path():
    return Path(os.environ.get('RECEIPTGUARD_CNN_WEIGHTS',str(HERE.parent/'results/weights/resnet50.pt')))

def analyze(image,example=False):
    start=time.perf_counter()
    with lock:
        D._verifier()
        from receiptguard import ocr
        # Reuse the initialized, unquantized reader's CRAFT detector on Windows.
        ocr._READERS.setdefault('easyocr',ocr._READERS[D.ENGINE])
        res=D.analyze(image)
    if res.get('error'):
        return dict(image=encode(image),original=encode(image),state='review',title='분석을 보류했어요',
            description=res['error'],amount=None,sum_status='확인하지 못함',model_status='금액 영역을 찾지 못함',
            inspected=0,flagged=0,evidence=['영수증 전체와 금액이 선명하게 보이는 사진으로 다시 시도해 주세요.'],
            elapsed=round(time.perf_counter()-start,1),example=example,model_available=model_path().is_file())
    cnn=res.get('cnn') or []
    flagged=[c for c in cnn if c['p']>=D.CNN_THRESHOLD]
    pmax=max((c['p'] for c in cnn),default=None)
    mismatch=bool(res.get('suspect')) and res.get('evidence',0)>=1
    strong_traces=[t for t in res.get('traces',[]) if t['z']>=8]
    if pmax is None:
        state,title,description='review','분석을 보류했어요','이미지 탐지 결과가 없어 조작 여부를 판단하지 않았어요. 다시 검사해 주세요.'
    elif pmax>=D.CNN_STRONG:
        state,title,description='alert','조작이 의심돼요','숫자 영역에서 편집이 의심되는 특징을 찾았어요. 표시된 부분을 원본 영수증과 비교해 주세요.'
    elif pmax>=D.CNN_THRESHOLD or mismatch or strong_traces or res.get('suspect'):
        state,title,description='review','추가 확인이 필요해요','판단이 애매하거나 금액 확인이 필요한 부분이 있어요. 원본 영수증을 한 번 더 확인해 주세요.'
    else:
        state,title,description='clear','특이사항이 없어요','검사한 숫자에서 뚜렷한 조작 의심 신호를 찾지 못했어요. 영수증의 진위를 보증하는 결과는 아니에요.'
    sum_status='금액 불일치 의심' if mismatch else '읽은 금액과 일치' if res.get('expected') is not None and not res.get('suspect') else '확인 근거 부족'
    shown=image.convert('RGB').copy(); draw=ImageDraw.Draw(shown); lw=max(2,shown.width//180)
    draw.rectangle(res['total_box'],outline='#138b80',width=lw)
    for c in flagged:
        b=c['box']; g=lw+3
        draw.rectangle((b[0]-g,b[1]-g,b[2]+g,b[3]+g),outline='#8a45cc',width=lw+1)
    notes=[f'금액 영역 {len(cnn)}곳을 이미지 모델로 검사했어요.']
    if flagged: notes.append(f'보라색 표시 {len(flagged)}곳은 원본과 비교가 필요해요.')
    if mismatch: notes.append('읽은 금액으로 만든 합계와 총액이 맞지 않을 수 있어요. 글자 인식 오류일 수도 있어요.')
    if res.get('evidence',0)==0: notes.append('총액 위치를 찾는 근거가 약해요. 초록색 표시가 실제 총액인지 확인해 주세요.')
    if strong_traces: notes.append('일부 숫자의 화질이 주변과 달라요. 인쇄·촬영 상태의 영향일 수도 있어요.')
    return dict(image=encode(shown),original=encode(image),state=state,title=title,description=description,
        amount=res.get('read'),sum_status=sum_status,inspected=len(cnn),flagged=len(flagged),
        model_status='의심 신호 발견' if pmax is not None and pmax>=D.CNN_STRONG else '추가 확인' if flagged else '의심 신호 없음' if cnn else '판정 불가',
        evidence=notes,elapsed=round(time.perf_counter()-start,1),example=example,model_available=bool(cnn))

@app.get('/')
def index(): return FileResponse(HERE/'ui/index.html')

@app.get('/api/health')
def health(): return {'model_available':model_path().is_file(),'engine':'ResNet50'}

@app.get('/api/preview')
def preview(): return FileResponse(HERE/'samples/images'/(D.samples()[0]['id']+'.jpg'))

@app.post('/api/photo')
def photo(file:UploadFile=File(...)):
    raw=file.file.read(15*1024*1024+1)
    if len(raw)>15*1024*1024: raise HTTPException(413,'15MB 이하의 사진을 선택해 주세요.')
    try:
        image=Image.open(io.BytesIO(raw))
        if image.width*image.height>40_000_000: raise HTTPException(413,'이 사진은 처리 가능한 해상도를 넘었어요. 다른 사진을 선택해 주세요.')
        image.load(); image=ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):
        raise HTTPException(400,'사진을 읽지 못했어요. JPG·PNG·WEBP 사진을 선택해 주세요.')
    try: return analyze(image)
    except Exception as exc:
        print(type(exc).__name__,str(exc),flush=True)
        raise HTTPException(500,'분석을 완료하지 못했어요. 잠시 후 다시 시도해 주세요.')

@lru_cache(maxsize=3)
def example_result(kind):
    s=D.samples()[0]
    r=D.Receipt(id=s['id'],dataset='cord',image_path=str(HERE/'samples/images'/(s['id']+'.jpg')),
        width=s['width'],height=s['height'],total_text=s['total_text'],total_value=float(s['expected_total']),box=tuple(s['box']))
    rng=np.random.default_rng([0,1,zlib.crc32(r.id.encode()),D.KIND_ORDER.index(kind)])
    image,_,_=D._variant(r,r.load_image(),kind,rng,'blended')
    return analyze(image,example=True)

@app.get('/api/example/{kind}')
def example(kind:str):
    if kind not in D.KIND_ORDER: raise HTTPException(404,'예시를 찾지 못했어요.')
    try: return example_result(kind)
    except Exception as exc:
        print(type(exc).__name__,str(exc),flush=True)
        raise HTTPException(500,'예시 분석을 완료하지 못했어요. 다시 시도해 주세요.')

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=7860,log_level='warning')

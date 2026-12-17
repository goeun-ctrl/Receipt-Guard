const $ = id => document.getElementById(id);
let mode = 'photo', lastFile = null, lastKind = 'genuine', requestId = 0, aborter = null, resultData = null, previewUrl = null;
const cache = new Map(), pendingExamples = new Map();
const captions = {genuine:'수정하지 않은 영수증이에요. 실제 분석 결과를 확인해 보세요.',forged:'총액의 숫자를 다른 금액으로 바꾼 합성 예시예요.',control:'금액은 유지하고 같은 숫자를 다시 그린 예시예요. 값이 같아도 편집 흔적에 반응할 수 있어요.'};
const labels = {genuine:'원본 영수증',forged:'금액을 변경한 영수증',control:'같은 금액을 다시 그린 영수증'};
function show(id, visible) { $(id).hidden = !visible; }
function step(stage) { ['step1','step2','step3'].forEach((id,i)=>{$(id).classList.toggle('current',i===stage);$(id).classList.toggle('done',i<stage);$(id).setAttribute('aria-current',i===stage?'step':'false');}); }
function heading() {
  const example = mode==='example';
  $('navScan').classList.toggle('active',!example); $('navExamples').classList.toggle('active',example);
  show('exampleBar',example);
  $('pageTitle').textContent = example?'예시로 검사해 보기':'영수증 검사';
  $('pageDescription').textContent = example?'세 가지 예시를 선택하고 결과를 비교해 보세요.':'사진을 올리면 조작 의심 여부를 확인해 드려요.';
}
function activeKind(kind) {
  document.querySelectorAll('[data-kind]').forEach(b=>{b.classList.toggle('active',b.dataset.kind===kind);b.setAttribute('aria-pressed',String(b.dataset.kind===kind));});
  $('exampleCaption').textContent=captions[kind];
}
function clearPreview() { if(previewUrl){URL.revokeObjectURL(previewUrl);previewUrl=null;} }
function reset() {
  document.body.classList.remove('has-analysis');
  requestId++; aborter?.abort(); clearPreview(); mode='photo'; lastFile=null; resultData=null;
  document.querySelector('.image-panel').classList.remove('is-loading');
  $('sidePanel').removeAttribute('aria-busy'); heading();
  for(const id of ['photoArea','changePhoto','imageTools','loadingCard','resultCard','errorCard'])show(id,false);
  show('dropzone',true);show('readyCard',true);
  $('imageTitle').textContent='영수증 사진';$('imageTag').textContent='JPG · PNG · WEBP';
  $('fileInput').value='';$('cameraInput').value='';step(0);
  window.scrollTo({top:0,behavior:'instant'});
}
function loading() {
  document.body.classList.add('has-analysis');
  resultData=null; document.querySelector('.image-panel').classList.add('is-loading');
  for(const id of ['readyCard','resultCard','errorCard','imageTools'])show(id,false);
  show('loadingCard',true);step(1);$('imageTag').textContent='분석 중';$('sidePanel').setAttribute('aria-busy','true');
}
function displayImage(original=false) {
  if(!resultData)return;
  $('receiptImage').src=original?resultData.original:resultData.image;
  $('showMarked').classList.toggle('active',!original);$('showOriginal').classList.toggle('active',original);
  $('showMarked').setAttribute('aria-pressed',String(!original));$('showOriginal').setAttribute('aria-pressed',String(original));
}
function render(data) {
  clearPreview();resultData=data;displayImage();
  for(const id of ['dropzone','readyCard','loadingCard','errorCard'])show(id,false);
  show('photoArea',true);show('changePhoto',mode==='photo');show('resultCard',true);show('imageTools',true);
  $('resultCard').className='result-card '+data.state+' fade-in';
  $('resultTitle').textContent=data.title;$('resultDescription').textContent=data.description;
  $('resultBadge').textContent={clear:'검사 완료',review:'확인 필요',alert:'의심 신호'}[data.state];
  $('resultIcon').innerHTML='<svg><use href="#'+(data.state==='clear'?'shield':'warning')+'"/></svg>';
  $('finding').textContent=data.flagged?'의심 숫자 '+data.flagged+'곳을 표시했어요':data.inspected?'금액 영역 '+data.inspected+'곳 검사 완료':'판단에 필요한 숫자를 충분히 찾지 못했어요';
  $('modelStatus').textContent=data.model_status;$('sumStatus').textContent=data.sum_status;
  $('totalAmount').textContent=data.amount===null||data.amount===undefined?'읽지 못함':Number(data.amount).toLocaleString('ko-KR',{maximumFractionDigits:2});
  $('sourceLabel').textContent=data.example?'예시 이미지 검사':'내 영수증 검사';
  $('elapsed').textContent=data.elapsed+'초 소요';
  $('imageTitle').textContent=mode==='example'?labels[lastKind]:'업로드한 영수증';
  $('imageTag').textContent='검사 완료';$('evidenceList').replaceChildren();
  for(const text of data.evidence||[]){const li=document.createElement('li');li.textContent=text;$('evidenceList').append(li);}
  $('sidePanel').removeAttribute('aria-busy');document.querySelector('.image-panel').classList.remove('is-loading');step(2);
  if(mode==='photo'&&window.matchMedia('(max-width:740px)').matches)$('sidePanel').scrollIntoView({behavior:window.matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth',block:'start'});
}
function error(message) {
  resultData=null;show('loadingCard',false);show('resultCard',false);show('readyCard',false);show('errorCard',true);show('imageTools',false);
  $('errorMessage').textContent=message;$('imageTag').textContent='다시 시도';$('sidePanel').removeAttribute('aria-busy');
  document.querySelector('.image-panel').classList.remove('is-loading');step(0);
}
async function readResponse(response) {
  let data;try{data=await response.json();}catch{throw new Error('서버에 연결하지 못했어요. 잠시 후 다시 시도해 주세요.');}
  if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:'분석을 완료하지 못했어요. 다시 시도해 주세요.');
  return data;
}
async function fetchPhoto(form) {
  const id=++requestId;aborter?.abort();aborter=new AbortController();loading();
  try{const data=await readResponse(await fetch('/api/photo',{method:'POST',body:form,signal:aborter.signal}));if(id===requestId)render(data);}
  catch(e){if(e.name!=='AbortError'&&id===requestId)error(e.message);}
}
function choose() { $('fileInput').value='';$('fileInput').click(); }
function submitPhoto(file) {
  if(!file)return;
  requestId++;aborter?.abort();mode='photo';heading();lastFile=file;clearPreview();
  if(file.size>15*1024*1024){error('15MB 이하의 사진을 선택해 주세요.');return;}
  previewUrl=URL.createObjectURL(file);$('receiptImage').src=previewUrl;
  show('dropzone',false);show('photoArea',true);show('changePhoto',true);$('imageTitle').textContent=file.name;
  const form=new FormData();form.append('file',file);fetchPhoto(form);
}
function getExample(kind) {
  if(cache.has(kind))return Promise.resolve(cache.get(kind));
  if(!pendingExamples.has(kind)){
    const promise=fetch('/api/example/'+kind).then(readResponse).then(data=>{cache.set(kind,data);return data;}).finally(()=>pendingExamples.delete(kind));
    pendingExamples.set(kind,promise);
  }
  return pendingExamples.get(kind);
}
async function example(kind='genuine') {
  const entering=mode!=='example';
  const id=++requestId;aborter?.abort();mode='example';heading();lastKind=kind;activeKind(kind);clearPreview();
  show('changePhoto',false);show('dropzone',false);show('photoArea',true);$('imageTitle').textContent=labels[kind];
  $('receiptImage').src='/api/preview';loading();
  if(entering)window.scrollTo({top:0,behavior:'instant'});
  try {
    const data=await getExample(kind);
    if(id!==requestId)return;
    render(data);
    // Warm only the three provided examples; uploads are never cached.
    for(const next of ['genuine','forged','control']) {
      if(mode!=='example')break;
      if(next!==kind&&!cache.has(next)){try{await getExample(next);}catch{}}
    }
  } catch(e){if(id===requestId)error(e.message);}
}
$('chooseFile').onclick=e=>{e.stopPropagation();choose();};
$('takePhoto').onclick=e=>{e.stopPropagation();$('cameraInput').value='';$('cameraInput').click();};
$('dropzone').onclick=choose;
$('dropzone').onkeydown=e=>{if(e.target===$('dropzone')&&(e.key==='Enter'||e.key===' ')){e.preventDefault();choose();}};
for(const id of ['fileInput','cameraInput'])$(id).onchange=e=>submitPhoto(e.target.files[0]);
for(const type of ['dragenter','dragover'])$('dropzone').addEventListener(type,e=>{e.preventDefault();$('dropzone').classList.add('drag');});
for(const type of ['dragleave','drop'])$('dropzone').addEventListener(type,e=>{e.preventDefault();$('dropzone').classList.remove('drag');});
$('dropzone').ondrop=e=>submitPhoto(e.dataTransfer.files[0]);
$('changePhoto').onclick=choose;$('tryExamples').onclick=()=>example();$('navExamples').onclick=()=>example();
$('navScan').onclick=reset;$('newScan').onclick=reset;$('errorReset').onclick=choose;
document.querySelectorAll('[data-kind]').forEach(b=>b.onclick=()=>example(b.dataset.kind));
$('retry').onclick=()=>mode==='example'?example(lastKind):lastFile?submitPhoto(lastFile):choose();
$('showMarked').onclick=()=>displayImage(false);$('showOriginal').onclick=()=>displayImage(true);
$('expandImage').onclick=()=>{if($('receiptImage').src){$('fullImage').src=$('receiptImage').src;$('imageDialog').showModal();}};
$('closeDialog').onclick=()=>$('imageDialog').close();
$('imageDialog').onclick=e=>{if(e.target===$('imageDialog'))$('imageDialog').close();};
step(0);

import {createCameraRecognizer} from './camera.mjs';
import {hashModel} from './hash.mjs';
import {summarize,validateManifest} from './stats.mjs';
const $=id=>document.getElementById(id);
let report=null,busy=false,stop=false,manifest=null,wake=null;
const text=s=>$('status').textContent=s;
async function fetchOK(path){const r=await fetch(path);if(!r.ok)throw Error(`${path}: HTTP ${r.status}`);return r;}
async function keepAwake(){try{wake=await navigator.wakeLock?.request('screen');}catch{}}
document.addEventListener('visibilitychange',()=>{if(busy){report.visibility_changes.push({at:new Date().toISOString(),hidden:document.hidden});if(!document.hidden)keepAwake();}});
function refresh(){
 if(!report)return;
 if(!manifest){$('raw').value=JSON.stringify(report,null,2);return;}
 for(const run of report.runs)run.summary=summarize(run.rows,manifest.rows);
 $('raw').value=JSON.stringify(report,null,2);$('save').disabled=$('copy').disabled=false;
 const table=document.createElement('table');
 const head=table.insertRow();for(const v of ['모델 / 데이터','처리 / 전체','Top-1','Top-2','Top-3']){const c=document.createElement('th');c.textContent=v;head.append(c);}
 for(const run of report.runs)for(const s of run.summary){const tr=table.insertRow();const values=[`${run.model} / ${s.domain}`,`${s.successful}/${s.total}`,...s.correct.map((n,i)=>s.complete?`${s.accuracy_percent[i].toFixed(2)}% (${n})`:`미완료 (${n}장 정답)`)];for(const v of values)tr.insertCell().textContent=v;}
 $('summary').replaceChildren(table);
}
$('stop').onclick=()=>{stop=true;text('현재 사진 처리가 끝나면 중단합니다.');};
$('save').onclick=()=>{
 refresh();const blob=new Blob([$('raw').value],{type:'application/json;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');
 a.href=url;a.download=`camera_accuracy_${Date.now()}.json`;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),120000);
 $('rawbox').open=true;
};
$('copy').onclick=async()=>{refresh();$('rawbox').open=true;try{await navigator.clipboard.writeText($('raw').value);text('JSON 전체를 복사했습니다. 메모나 메시지에 붙여넣어 보내주세요.');}catch{$('raw').focus();$('raw').select();$('raw').setSelectionRange(0,$('raw').value.length);text('원문을 선택했습니다. 길게 눌러 복사하거나 복사 메뉴를 사용하세요.');}};
$('start').onclick=async()=>{
 if(busy)return;busy=true;stop=false;$('start').disabled=true;$('stop').disabled=false;$('progress').value=0;
 report={schema_version:1,task:'exp_field_002_ondevice_accuracy',started_at:new Date().toISOString(),status:'running',device:$('device').value,user_agent:navigator.userAgent,url:location.href,secure_context:isSecureContext,runtime_version:'1.30.0',dataset:{combined:568,field:150,total:718},preprocessing:'same camera preprocess.mjs; existing 320x320 evaluation PNGs',visibility_changes:[],runs:[]};
 try{
  if(!isSecureContext)throw Error('HTTPS 주소 또는 localhost에서 실행해 주세요.');
  const bytes=await(await fetchOK('./manifest.json')).arrayBuffer();report.manifest_sha256=(await hashModel(bytes)).digest;
  manifest=JSON.parse(new TextDecoder().decode(bytes));validateManifest(manifest);
  const ort=await import('./ort/ort.webgpu.min.mjs');await keepAwake();
  for(const model of manifest.models){
   if(stop)break;
   const mapping=await(await fetchOK(`./${model.id}_mapping.json`)).json();
   if(mapping.classes.some((c,i)=>c.name_ko!==manifest.classes[i].name_ko))throw Error('모델 클래스와 정답 순서 불일치');
   const run={model:model.id,model_sha256:model.sha256,status:'running',rows:[],preparation:[],errors:[]};report.runs.push(run);
   const recognizer=createCameraRecognizer({ort,modelUrl:`./${model.id}.onnx`,mappingUrl:`./${model.id}_mapping.json`,expectedHash:model.sha256,modelVersion:model.version,wasmPaths:new URL('./ort/',location.href).href,onMeasurement:r=>run.preparation.push(r)});
   try{
    text(`${model.id}: 모델 준비 중`);await recognizer.prepare();
    for(const row of manifest.rows){
     if(stop)break;
     text(`${model.id}: ${run.rows.length+1}/718 · 화면을 켜두세요`);
     const record={file:row.file,domain:row.domain,label:row.label,name_ko:row.name_ko};
     try{
      const data=await(await fetchOK(`./${row.file}`)).arrayBuffer();
      if((await hashModel(data)).digest!==row.sha256)throw Error('사진 SHA256 불일치');
      const result=await recognizer.recognize(new Blob([data],{type:'image/png'}));
      Object.assign(record,{status:'ok',top3:result.candidates.map(c=>c.class_index),candidates:result.candidates,provider:result.provider,fallbacks:result.fallbacks});
     }catch(e){Object.assign(record,{status:'error',error:String(e),code:e.code??null});}
     run.rows.push(record);$('progress').value=report.runs.reduce((n,r)=>n+r.rows.length,0);
     if(run.rows.length%10===0)refresh();
     await new Promise(resolve=>setTimeout(resolve,0));
    }
    run.status=run.rows.length===718&&run.rows.every(r=>r.status==='ok')?'complete':stop?'stopped':'incomplete';
   }catch(e){run.status='error';run.errors.push(String(e));}
   finally{await recognizer.dispose();refresh();}
  }
  report.status=report.runs.length===2&&report.runs.every(r=>r.status==='complete')?'complete':stop?'stopped':'incomplete';
  text(report.status==='complete'?'두 모델 718장 평가 완료. 결과 JSON을 저장해 보내주세요.':'평가가 완료되지 않았습니다. 결과를 저장해 실패 내역을 확인하세요.');
 }catch(e){report.status='error';report.error=String(e);text(`실행 오류: ${e}`);}
 finally{report.finished_at=new Date().toISOString();busy=false;$('start').disabled=false;$('stop').disabled=true;try{await wake?.release();}catch{}if(manifest)refresh();else{$('raw').value=JSON.stringify(report,null,2);$('save').disabled=$('copy').disabled=false;}}
};
text('시작 버튼을 누르면 두 모델을 자동으로 평가합니다.');


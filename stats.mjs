export function summarize(rows, expected) {
 return ['combined','field','all'].map(domain=>{
  const total=expected.filter(r=>domain==='all'||r.domain===domain).length;
  const subset=rows.filter(r=>domain==='all'||r.domain===domain),ok=subset.filter(r=>r.status==='ok');
  const correct=[1,2,3].map(k=>ok.filter(r=>r.top3.slice(0,k).includes(r.label)).length);
  const complete=ok.length===total;
  return {domain,total,processed:subset.length,successful:ok.length,failed:subset.length-ok.length,complete,correct,
   accuracy_percent:complete?correct.map(n=>100*n/total):null};
 });
}
export function validateManifest(m) {
 if(m.rows.length!==718||m.models.length!==2||m.classes.length!==60)throw Error('평가 구성 불일치');
 if(new Set(m.rows.map(r=>r.file)).size!==718)throw Error('중복 파일');
 for(const r of m.rows)if(!/^images\/[\w-]+\.png$/.test(r.file)||!Number.isInteger(r.label)||r.label<0||r.label>=60||!['combined','field'].includes(r.domain)||!/^[a-f0-9]{64}$/.test(r.sha256)||m.classes[r.label].name_ko!==r.name_ko)throw Error('정답 목록 오류');
 if(m.rows.filter(r=>r.domain==='combined').length!==568||m.rows.filter(r=>r.domain==='field').length!==150)throw Error('데이터 구분 오류');
}

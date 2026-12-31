// Builds a separate browser test page using exactly the workers in the lab.
import { readFileSync,writeFileSync,mkdirSync } from 'node:fs';
const html=readFileSync('Galaxy10.html','utf8');
const data=html.match(/<script id="payload".*?>(.*)<\/script>/)[1];
async function test(){
  const payload=JSON.parse(document.getElementById('payload').textContent);
  const output=document.querySelector('pre');
  const log=txt=>{output.textContent+=txt+'\n'};
  const decode=b=>Uint8Array.from(atob(b),v=>v.charCodeAt(0));
  const worker=src=>new Worker(URL.createObjectURL(new Blob([src],{type:'text/javascript'})));
  const model=worker(payload.worker),renderer=worker(payload.atlas);
  const run=(w,msg,done=()=>true)=>new Promise((resolve,reject)=>{
    w.onmessage=({data:d})=>{if(d.error)reject(Error(d.error));else if(done(d))resolve(d)};
    w.onerror=e=>reject(Error(e.message));w.postMessage(msg)
  });
  const median=x=>x.sort((a,b)=>a-b)[Math.floor(x.length/2)].toFixed(2);
  const predictions=[];
  let image;
  const seen=new Set(payload.recipes.flat().map(r=>r[0]));
  if(seen.size!==256)throw Error('Missing recipes');
  const ctx=document.createElement('canvas').getContext('2d',{willReadFrequently:true});
  ctx.canvas.width=ctx.canvas.height=1792;
  const baseline=[],changed=new Set(),maps=[],times=[];
  for(const serial of [false,true]){
    const w=serial?worker(payload.worker):model;
    const {workers}=await run(w,{wasm:decode(payload.wasm),serial});
    log(workers+' inference workers');
    const samples=payload.samples.map(s=>decode(s.rgb));
    times.length=0;
    for(let id=0;id<36;id++){
      const i=id%samples.length,views=[];
      const result=await run(w,{id,rgb:samples[i]},d=>{views.push(d);return d.k===2});
      if(id>=6)times.push(result.elapsed);
      if(id>=6)continue;
      const vals=views.flatMap(v=>Array.from(v.summary));
      const n=await run(w,{id,feature:i});vals.push(...n.neutral);
      if(!vals.every(Number.isFinite))throw Error('Nonfinite measurements');
      if(serial){
        if(vals.some((x,j)=>x!==predictions[i][j]))throw Error('Parallel prediction mismatch');
        continue
      }
      predictions.push(vals);
      for(const k of id===0?[0,1,2]:[0]){
        const v=views[k], [light,model,residual,obs,,,after]=v.fields;
        const {trace}=await run(w,{id,k,trace:true});
        const fields={...trace,light,model,residual,obs,after};
        if(Object.values(fields).some(a=>!a.every(Number.isFinite)))throw Error('Nonfinite field');
        const d=await run(renderer,{id,k,recipes:payload.recipes,geometry:v.summary.slice(35,42),fields});
        ctx.clearRect(0,0,1792,1792);ctx.drawImage(d.bitmap,0,0);d.bitmap.close();maps.push(d.ms);
        const diff=[];
        for(let j=0;j<256;j++){
          const a=ctx.getImageData(j%16*112,Math.floor(j/16)*112,112,112).data;
          if(!a.some((v,i)=>i%4===3&&v))throw Error('Blank tile '+j);
          if(!id&&!k)baseline.push(a);
          else if(a.some((v,i)=>v!==baseline[j][i])){diff.push(j);if(!k)changed.add(j)}
        }
        log('Row '+payload.samples[id].row+', view '+k+', changed vs first '+diff.length+'/256, draw '+d.ms.toFixed(1)+' ms')
      }
    }
    log('Three-view worker median '+median(times)+' ms over 30 frames')
  }
  log('Different diagrams across samples '+changed.size+'/256. Median draw '+median(maps)+' ms.');
  if(changed.size!==256)throw Error('Unchanged tile');
  log('PASS: serial and pooled results identical, all maps changed');
  model.terminate();renderer.terminate();
}
mkdirSync('target/preview',{recursive:true});
writeFileSync('target/preview/test.html','<!doctype html><meta charset=utf-8><title>Galaxy10 tests</title><pre>Testing…\n</pre><script type="application/json" id="payload">'+data+'</script><script>('+test+')().catch(e=>document.querySelector("pre").textContent+=e.stack)</script>');

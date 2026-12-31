// One worker per image transformation, separate memories, no shared buffers.
// The coordinator uses Rust for the three ordered reductions and sensitivity.
let engine,input,lastId,peers=[],child=false;
function measure(rgb,k,parallel){
  new Uint8Array(engine.memory.buffer,input,rgb.length).set(rgb);
  const ptr=parallel?engine.galaxy_single(k):engine.galaxy_view(k);
  const mem=engine.memory.buffer,slot=parallel?0:k;
  const summary=new Float64Array(mem,ptr,829).slice();
  const image=new Uint8Array(mem,engine.galaxy_pixels(slot),196608).slice();
  const fields=Array.from({length:7},(_,j)=>
    new Float32Array(mem,engine.galaxy_field(slot,j),j<3?16384:4608).slice());
  return {k,summary,image,fields}
}
const transfer=d=>[d.summary.buffer,d.image.buffer,...d.fields.map(x=>x.buffer)];
function trace(k){
  const ptr=engine.galaxy_trace(child||peers.length?0:k);
  const view=new Float32Array(engine.memory.buffer,ptr);
  const fields={};let off=0;
  while(view[off]){
    const len=view[off++];
    const name=String.fromCharCode(...view.subarray(off,off+len));off+=len;
    const n=view[off++];fields[name]=view.slice(off,off+n);off+=n;
  }
  return fields
}
function request(w,payload){
  return new Promise((resolve,reject)=>{
    w.onmessage=e=>e.data.error?reject(Error(e.data.error)):resolve(e.data);
    w.onerror=e=>reject(Error(e.message));
    w.postMessage(payload)
  })
}
async function start(data){
  child=!!data.child;
  const module=data.module||await WebAssembly.compile(data.wasm);
  engine=(await WebAssembly.instantiate(module)).exports;
  input=engine.galaxy_input();
  if(!child&&!data.serial&&navigator.hardwareConcurrency>=4){
    try{
      for(let i=0;i<2;i++)peers.push(new Worker(self.location.href));
      await Promise.all(peers.map(w=>request(w,{module,child:true})))
    }catch{
      for(const w of peers)w.terminate();peers=[]
    }
  }
  postMessage({ready:true,workers:1+peers.length})
}
async function task(data){
  const {id,rgb,feature,k}=data;
  if(data.wasm||data.module)return start(data);
  if(rgb){
    lastId=id;
    if(child){
      const d=measure(rgb,k,true);postMessage(d,transfer(d));return
    }
    const begin=performance.now();
    let views;
    if(peers.length){
      const rest=peers.map((w,i)=>request(w,{id,rgb,k:i+1}));
      views=[measure(rgb,0,true),...await Promise.all(rest)]
    }
    for(let j=0;j<3;j++){
      const d=views?views[j]:measure(rgb,j,false);
      if(views){
        const ptr=engine.galaxy_descriptor();
        new Float64Array(engine.memory.buffer,ptr,272).set(d.summary.subarray(557));
        const result=engine.galaxy_combine(j);
        d.summary.set(new Float64Array(engine.memory.buffer,result,35));
      }
      if(j===2&&feature>=0&&feature<256){
        const ptr=engine.galaxy_neutral(feature);
        d.adjusted={feature,values:new Float64Array(engine.memory.buffer,ptr,35).slice()}
      }
      const elapsed=performance.now()-begin;
      postMessage({...d,id,compute:elapsed,elapsed,workers:peers.length+1},transfer(d))
    }
  }
  if(rgb||id!==lastId)return;
  if(data.trace){
    const fields=peers.length&&k?(await request(peers[k-1],data)).trace:trace(k);
    postMessage({id,k,trace:fields},Object.values(fields).map(f=>f.buffer))
  }
  if(feature>=0&&feature<256){
    const ptr=engine.galaxy_neutral(feature);
    const neutral=new Float64Array(engine.memory.buffer,ptr,35).slice();
    postMessage({id,feature,neutral},[neutral.buffer])
  }
}
// Serialize requests so a trace can never be paired with a later input.
let pending=Promise.resolve();
onmessage=({data})=>{pending=pending.then(()=>task(data)).catch(e=>postMessage({error:e.message||String(e)}))};

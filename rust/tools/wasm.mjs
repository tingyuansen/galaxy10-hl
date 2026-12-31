// The same three-view ABI used by the browser's single-worker fallback.
// Exclude validation copies and file I/O from timing. Stream bounded chunks.
import {openSync,readSync,writeSync,readFileSync,writeFileSync,closeSync} from 'node:fs';
const bytes=readFileSync('target/wasm32-unknown-unknown/release/galaxy_hl.wasm');
const start=performance.now();
const {instance,module}=await WebAssembly.instantiate(bytes);
if(WebAssembly.Module.imports(module).length)throw Error('Unexpected Wasm imports');
const g=instance.exports, ptr=g.galaxy_input(), init=performance.now()-start;
const input=openSync('target/check/images.rgb','r'),out=openSync('target/check/wasm.bin','w');
const image=Buffer.alloc(256*256*3), times=[];
while(true){
  const size=readSync(input,image);
  if(size===0)break;
  if(size!==image.length)throw Error('Incomplete RGB frame');
  let t=performance.now(),ms=0;
  new Uint8Array(g.memory.buffer,ptr,size).set(image);
  for(let k=0;k<3;k++){
    const p=g.galaxy_view(k);
    ms+=performance.now()-t;
    const d=new Float64Array(g.memory.buffer,p,829);
    writeSync(out,new Float32Array(g.memory.buffer,g.galaxy_raw(k),5496));
    writeSync(out,d.subarray(573));writeSync(out,d.subarray(557,573));
    if(k===2)writeSync(out,d.subarray(25,35));
    t=performance.now();
  }
  times.push(ms)
}
closeSync(input);closeSync(out);
writeFileSync('target/check/wasm.log',JSON.stringify(times));
console.log({init,bytes:bytes.length,memory:g.memory.buffer.byteLength});

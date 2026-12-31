'use strict';
const $=id=>document.getElementById(id);
const payload=JSON.parse($('payload').textContent);
const {features,samples}=payload;
const decode=b64=>Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
const classes=['Disturbed','Merger','Round smooth','In-between smooth','Cigar smooth','Barred spiral','Tight spiral','Loose spiral','Edge-on, no bulge','Edge-on, bulge'];
const groups=[['Disturbance','None','Minor / major','Merger'],['Structure','Smooth','Featured'],['Shape','Round','In between','Cigar'],['Edge-on','Yes','No'],['Bulge','Present','Absent'],['Bar','Present','Absent'],['Arm winding','Tight','Loose']];
const labels=groups.flatMap(g=>g.slice(1).map(a=>g[0]+' · '+a));
const questions=['Disturbed?','Merging?','Smooth?','Cigar-shaped?','Round?','Edge-on?','Visible bulge?','Barred?','Tight arms?'];
const voteGroups=[0,0,1,2,2,3,4,5,6];
// Left is yes, right is no. A number is a leaf in the Galaxy10 catalogue.
const tree=[0,[1,1,0],[2,[3,4,[4,2,3]],[5,[6,9,8],[7,5,[8,6,7]]]]];
const paths=[];
function enumerate(node,path=[]){
  if(typeof node==='number'){paths[node]=path;return}
  enumerate(node[1],[...path,[node[0],true]]);
  enumerate(node[2],[...path,[node[0],false]]);
}
enumerate(tree);
const mapNames=['RGB','Light','Disk fit','Residual','Polar','Arm fit','Arms only','Error'];
const captions=['Input RGB','Sky-subtracted light','Disk + bulge','Disk residual','Polar contrast','Fitted contrast','Arm contribution','Arm residual'];
const percent=x=>(x*100).toFixed(1)+'%';
const fmt=x=>Number(x.toPrecision(4)).toString();
const delta=x=>(x>0?'+':'')+(x*100).toFixed(3)+' pp';
const range=n=>Array.from({length:n},(_,i)=>i);
const canvas=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h});
const rgbCanvas=rgb=>{
  const el=canvas(256,256),ctx=el.getContext('2d'),pic=ctx.createImageData(256,256);
  for(let p=0,i=0;p<pic.data.length;p+=4,i+=3){
    pic.data[p]=rgb[i];pic.data[p+1]=rgb[i+1];pic.data[p+2]=rgb[i+2];pic.data[p+3]=255;
  }
  ctx.putImageData(pic,0,0);return el;
};
function fieldCanvas(data,mode,top){
  const polar=mode>=4,el=canvas(polar?96:128,polar?48:128),ctx=el.getContext('2d');
  const pic=ctx.createImageData(el.width,el.height),pixels=new Uint32Array(pic.data.buffer);
  for(let i=0;i<data.length;i++){
    const p=polar?(47-Math.floor(i/96))*96+i%96:i;
    pixels[p]=mode>=3?paint('signed',.5+data[i]/(2*top)):paint('gray',Math.asinh(30*Math.max(data[i],0)/top)/Math.asinh(30));
  }
  ctx.putImageData(pic,0,0);return el;
}
let dx=0,dy=0,drag=null,feedRate=0;
let waiting=0,newImage=true;
let sample=0,source,job=0,busy=false,queued=null,ready=false;
let records=[],shown=[],selected=0,pinned=-1,map=0,neutral=null,playing=null,replay=[],bitmaps=[];
const setStatus=text=>$('status').textContent=text;
function error(text){$('message').hidden=!text;$('message').textContent=text}
const worker=new Worker(URL.createObjectURL(new Blob([payload.worker],{type:'text/javascript'})));
worker.onerror=e=>error(e.message||'Could not start the local worker.');
worker.onmessage=({data:d})=>{
  if(d.error){error(d.error);busy=false;return}
  if(d.ready){ready=true;dispatch();return}
  if(d.trace){paintAtlas(d);return}
  if(d.neutral){
    if(d.id===job&&d.feature===selected){neutral=d.neutral;renderPrediction()}
    return;
  }
  if(d.id===job){
    if(d.k===0){records=[];neutral=null}
    if(d.adjusted&&d.adjusted.feature===selected)neutral=d.adjusted.values;
    records.push(d);
    if(!slow){if(d.k===2){
      if(newImage){
        // Commit the first prediction and all 256 diagrams together. Never
        // reveal a color-only grid between two different galaxies.
        waiting=job;requestFirst();
      }else show(3)
    }}
    else if(!d.k)show(1);
    else replay.push(setTimeout(()=>show(d.k+1),d.k*1350));
  }
  if(d.k===2){busy=false;dispatch()}
};
worker.postMessage({wasm:decode(payload.wasm)});
let slow=false;
function dispatch(){
  if(!ready||busy||!queued)return;
  const item=queued;queued=null;busy=true;
  worker.postMessage(item,[item.rgb.buffer]);
}
function run(isReplay=false){
  waiting=0;
  replay.forEach(clearTimeout);replay=[];slow=isReplay;
  const rotation=+$('rotate').value,zoom=+$('zoom').value/100;
  $('degrees').textContent=rotation+'°';$('mag').textContent=zoom.toFixed(2)+'×';
  const rgb=source.rgb.slice();
  if(rotation||zoom!==1||dx||dy){
    const ctx=canvas(256,256).getContext('2d');
    ctx.fillStyle=source.sky;ctx.fillRect(0,0,256,256);
    ctx.translate(128+dx,128+dy);ctx.rotate(rotation*Math.PI/180);ctx.scale(zoom,zoom);
    ctx.drawImage(source.canvas,-128,-128);
    const rgba=ctx.getImageData(0,0,256,256).data;
    for(let i=0,j=0;i<rgba.length;i+=4,j+=3){rgb[j]=rgba[i];rgb[j+1]=rgba[i+1];rgb[j+2]=rgba[i+2]}
  }
  queued={id:++job,rgb,feature:$('mute').checked?selected:-1};
  $('download').disabled=true;
  if(!playing)setStatus('Measuring…');dispatch();
}
function show(n){
  shown=records.slice(0,n);
  if(!shown.length)return;
  if(newImage){
    newImage=false;$('rowname').textContent=source.name;
    [...$('gallery').children].forEach((el,i)=>el.setAttribute('aria-pressed',i===sample));
  }
  const done=n===3, d=shown[n-1];
  if(done&&$('mute').checked&&!neutral)worker.postMessage({id:job,feature:selected});
  const ms=d.elapsed.toFixed(1);
  if(playing){
    const now=performance.now();playing.count++;
    if(now-playing.at>=400){
      feedRate=Math.round(playing.count*1000/(now-playing.at));playing.count=0;playing.at=now
    }
    playing.frame=requestAnimationFrame(stepFeed)
  }
  setStatus(done?ms+' ms'+(playing&&feedRate?' · '+feedRate+'/s':''):'View '+n+' / 3');
  $('status').title='Time for all three views, including transfers between workers';
  $('progress').textContent=done?'3 views':n+' / 3 views';
  [...$('steps').children].forEach((el,i)=>el.classList.toggle('on',i<n));
  $('time').textContent=playing&&sheet?'Atlas draw '+sheet.ms.toFixed(0)+' ms':'Rust / Wasm';
  $('download').disabled=!done;
  $('mute').disabled=!done;
  bitmaps=[];
  renderMaps();renderFeatures();renderPrediction();
}
function selectSource(rgb,name,index){
  error('');sample=index;dx=dy=0;newImage=true;
  const sky=[0,1,2].map(ch=>{
    const border=[];
    for(let i=0;i<256;i++)border.push(rgb[i*3+ch],rgb[(65535-i)*3+ch]);
    return border.sort((a,b)=>a-b)[256]
  });
  source={rgb,canvas:rgbCanvas(rgb),sky:'rgb('+sky.join(',')+')',name};

  $('rotate').value=0;$('zoom').value=100;
  if(!playing)$('mute').checked=false;
  run();
}
function gallery(i){selectSource(decode(samples[i].rgb),'DECaLS #'+samples[i].row,i)}
samples.forEach(({row,rgb},i)=>{
  const btn=document.createElement('button');
  btn.setAttribute('aria-label','Galaxy10 row '+row);
  btn.title='DECaLS #'+row;btn.append(rgbCanvas(decode(rgb)));
  btn.onclick=()=>{pause();gallery(i)};$('gallery').append(btn)
});
function pause(){
  if(playing){
    cancelAnimationFrame(playing.frame);playing=null;
    document.body.classList.remove('live');
    if(shown.length){loadAtlas();setStatus(shown.at(-1).elapsed.toFixed(1)+' ms')}
  }
  $('auto').textContent='Live feed';$('auto').setAttribute('aria-pressed',false)
}
function stepFeed(){
  if(!playing)return;
  const now=performance.now(),t=(now-playing.since)/1150;
  if(t>=1){
    playing.since=now;gallery((sample+1)%samples.length);
  }else{
    $('rotate').value=Math.round(19*Math.sin(Math.PI*2*t));
    $('zoom').value=100+Math.round(17*Math.sin(Math.PI*t));run()
  }
}
$('auto').onclick=()=>{
  if(playing){pause();return}
  const now=performance.now();feedRate=0;
  playing={count:0,at:now,since:now};
  document.body.classList.add('live');
  $('auto').textContent='Pause';$('auto').setAttribute('aria-pressed',true);
  gallery((sample+1)%samples.length)
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
$('replay').onclick=()=>{pause();$('view').value='Original';$('mute').checked=false;run(true)};
$('reset').onclick=()=>{pause();dx=dy=0;$('rotate').value=0;$('zoom').value=100;run()};
$('large').onpointerdown=e=>{
  if(map>3||$('view').selectedIndex!==0||e.button!==0)return;
  pause();$('large').setPointerCapture(e.pointerId);
  drag=[e.clientX,e.clientY,dx,dy,256/$('large').clientWidth];
};
$('large').onpointermove=e=>{
  if(!drag)return;
  const [x,y,u,v,s]=drag;
  dx=clamp(Math.round(u+(e.clientX-x)*s),-110,110);dy=clamp(Math.round(v+(e.clientY-y)*s),-110,110);
  run()
};
$('large').onlostpointercapture=()=>{drag=null};
for(const key of ['rotate','zoom'])$(key).oninput=()=>{pause();run()};
async function openImage(file){
  if(!file)return;
  pause();
  try{
    const img=await createImageBitmap(file);
    const s=Math.min(img.width,img.height);
    const ctx=canvas(256,256).getContext('2d');
    ctx.drawImage(img,(img.width-s)/2,(img.height-s)/2,s,s,0,0,256,256);
    img.close();
    const rgba=ctx.getImageData(0,0,256,256).data;
    const rgb=new Uint8Array(196608);
    for(let i=0,j=0;i<rgba.length;i+=4,j+=3){rgb[j]=rgba[i];rgb[j+1]=rgba[i+1];rgb[j+2]=rgba[i+2]}
    selectSource(rgb,file.name,-1);
  }catch{error('Could not read the image. Try a JPEG or PNG.')}
}
$('open').onclick=()=>$('file').click();
$('file').onchange=e=>{openImage(e.target.files[0]);e.target.value=''};
window.ondragover=e=>e.preventDefault();
window.ondrop=e=>{e.preventDefault();openImage(e.dataTransfer.files[0])};
for(let i=0;i<mapNames.length;i++){
  const b=document.createElement('button');
  b.innerHTML='<canvas width="128" height="75"></canvas><span>'+mapNames[i]+'</span>';
  b.title=captions[i];b.onclick=()=>{map=i;renderMaps()};$('maps').append(b)
}
function renderMaps(){
  if(!shown.length)return;
  const k=Math.min($('view').selectedIndex,shown.length-1);
  const v=shown[k], [x,y,r,q,a,noise,peak]=v.summary.slice(35,42);
  if(!bitmaps[k]){
    const a=quantile(v.fields[3],.975);
    v.limits=[0,peak,peak,quantile(v.fields[2],.985),a,a,quantile(v.fields[5],.985),a];
    bitmaps[k]=[rgbCanvas(v.image),...v.fields.map((f,i)=>fieldCanvas(f,i+1,v.limits[i+1]))];
  }
  const maps=bitmaps[k];
  for(let i=0;i<mapNames.length;i++){
    const b=$('maps').children[i];
    b.setAttribute('aria-pressed',map===i);
    const ctx=b.firstChild.getContext('2d');
    if(i<4)ctx.drawImage(maps[i],0,maps[i].height*.207, maps[i].width,maps[i].height*.586,0,0,128,75);
    else ctx.drawImage(maps[i],0,0,128,75)
  }
  const ctx=$('large').getContext('2d');
  ctx.fillStyle='#0b0b0c';ctx.fillRect(0,0,512,512);
  const polar=map>=4;
  ctx.drawImage(maps[map],0,polar?55:0,512,polar?370:512);
  $('ellipse').disabled=polar;
  $('large').classList.toggle('movable',!polar&&k===0);
  if(!polar&&$('ellipse').checked){
    ctx.beginPath();ctx.strokeStyle='#fff5e4';ctx.lineWidth=1.7;ctx.setLineDash([7,6]);
    ctx.ellipse(4*x+2,4*y+2,4*r,4*r*q,a,0,2*Math.PI);ctx.stroke();ctx.setLineDash([]);
  }
  if(polar){
    ctx.font='22px ui-monospace,monospace';ctx.fillStyle='#d9d7ce';
    ctx.fillText('2.1 R',15,36);ctx.fillText('0.14 R',15,457);ctx.fillText('0° → 360°',367,457);
  }
  $('mapname').textContent=captions[map]+(!polar&&(dx||dy)?' · Δ '+dx+', '+dy+' px':'');
  $('legend').hidden=map===0;
  if(map){
    const vMax=v.limits[map].toFixed(2),signed=map>=3;
    $('legend').innerHTML='<span>'+(signed?'−'+vMax:'Faint')+'</span><i class="'+(signed?'signed':'light')+'"></i><span>'+(signed?'+'+vMax:'Bright')+'</span>';
  }
  $('geom').innerHTML='<span>r '+r.toFixed(1)+' px</span><span>b/a '+q.toFixed(2)+'</span><span>σ '+noise.toFixed(2)+'</span>';
}
$('view').onchange=()=>{renderMaps();renderFeatures()};$('ellipse').onchange=renderMaps;
// The gallery is ordered like the paper. IDs still refer to the original
// model's selection rank, including in the exported file.
const recipes=payload.recipes,order=recipes.flat().map(r=>r[0]);
const atlasWorker=new Worker(URL.createObjectURL(new Blob([payload.atlas],{type:'text/javascript'})));
const groupColors=['#a6c399','#73a7df','#4ebead','#ec7d53','#e9c46a','#cc78aa'];
let sheet=null,atlasBusy=false,pendingAtlas=false,timer,hover=-1,focusId=0;
const viewIndex=()=>Math.max(0,Math.min($('view').selectedIndex,waiting?2:shown.length-1));
const validSheet=()=>sheet&&sheet.k===viewIndex()&&(sheet.id===job||playing&&sheet.sample===sample);
let traceView;
function requestFirst(){
  clearTimeout(timer);
  if(atlasBusy)return;
  const k=viewIndex();
  traceView={v:records[k],sample};
  worker.postMessage({trace:true,id:job,k})
}
function loadAtlas(){
  if(waiting){requestFirst();return}
  clearTimeout(timer);
  if(!shown.length||sheet&&sheet.id===job&&sheet.k===viewIndex()&&(!sheet.small||playing))return;
  if(atlasBusy){pendingAtlas=true;return}
  const k=viewIndex(),id=job;
  const trace=()=>{
    if(shown[k]?.id!==id||id!==job)return;
    traceView={v:shown[k],sample};
    worker.postMessage({trace:true,id,k})
  };
  if(playing)trace();else timer=setTimeout(trace,20);
}
function paintAtlas(d){
  if(!traceView||traceView.v.id!==d.id||traceView.v.k!==d.k||d.k!==viewIndex())return;
  if(atlasBusy){pendingAtlas=true;return}
  atlasBusy=true;
  const v=traceView.v, [light,model,residual,obs,,,after]=v.fields;
  const fields={...d.trace,light,model,residual,obs,after};
  atlasWorker.postMessage({fields,recipes,small:!!playing,sample:traceView.sample,geometry:v.summary.slice(35,42),id:d.id,k:d.k},Object.values(d.trace).map(a=>a.buffer))
}
atlasWorker.onerror=e=>{atlasBusy=false;error(e.message||'Unable to draw feature maps.')};
atlasWorker.onmessage=({data:d})=>{
  atlasBusy=false;
  if(d.error){error(d.error);if(waiting){waiting=0;show(3)}return}
  if(waiting&&(d.id!==waiting||d.k!==viewIndex())){
    d.bitmap.close();requestFirst();return
  }
  if((d.id===job||playing&&d.sample===sample)&&d.k===viewIndex()){
    sheet?.bitmap.close();sheet=d;
    drawSheet($('tiles'));
    if(waiting){waiting=0;show(3)}
    updateMode();details(hover<0?selected:hover);
    if($('wall')){drawSheet($('wall'));inspect(focusId)}
  }else d.bitmap.close();
  if(pendingAtlas){pendingAtlas=false;loadAtlas()}
};
function drawSheet(el){
  const w=el.width/16,ctx=el.getContext('2d');
  const pad=Math.max(2,Math.round(.063*w)),sz=sheet.bitmap.width/16;
  ctx.clearRect(0,0,el.width,el.height);
  for(const [j,i] of order.entries()){
    const x=j%16*w,y=Math.floor(j/16)*w;
    if(el.id==='wall'){ctx.fillStyle=tint(meanAt(301+i));ctx.fillRect(x,y,w,w)}
    ctx.drawImage(sheet.bitmap,i%16*sz,Math.floor(i/16)*sz,sz,sz,x+pad,y+pad,w-2*pad,w-2*pad);
  }
}
function crop(el,i){
  const ctx=el.getContext('2d');ctx.fillStyle=tint(meanAt(i+301));ctx.fillRect(0,0,el.width,el.height);
  const sz=sheet?.bitmap.width/16;
  if(validSheet())ctx.drawImage(sheet.bitmap,i%16*sz,Math.floor(i/16)*sz,sz,sz,4,4,el.width-8,el.height-8)
}
function tint(x){
  const t=Math.min(1,Math.abs(x)/1.6),to=x<0?[31,136,255]:[255,119,31];
  return 'rgb('+[220,230,238].map((c,i)=>Math.round(c+(to[i]-c)*t)).join(',')+')'
}
const meanAt=i=>shown.reduce((s,v)=>s+v.summary[i],0)/shown.length;
function choose(i){
  if(!shown.length||i<0||i>255)return;
  hover=-1;tiles[selected].tabIndex=-1;tiles[i].tabIndex=0;tiles[selected].setAttribute('aria-pressed',false);
  selected=i;tiles[i].setAttribute('aria-pressed',true);neutral=null;
  details(i);renderPrediction();
  if($('mute').checked)worker.postMessage({id:job,feature:selected});
}
function details(i){
  if(!shown.length)return;
  const [col,family,desc]=features[i];
  $('featureName').textContent=family;$('tag').textContent='#'+(i+1);$('rank').textContent='Column '+col;
  $('description').textContent=desc;crop($('detail'),i);
  $('values').innerHTML=['Original','+22.5°','Mirrored'].map((name,k)=>'<span><small>'+name+'</small>'+(shown[k]?fmt(shown[k].summary[45+i]):'…')+'</span>').join('');
  $('effect').style.visibility=hover>=0&&hover!==selected?'hidden':'visible';

}
const tiles=[];
for(const [j,i] of order.entries()){
  const [col,family,desc]=features[i];
  const b=document.createElement('button');b.setAttribute('aria-label','Feature '+(i+1)+' '+desc);
  b.onclick=()=>choose(i);b.onpointerenter=e=>{if(shown.length&&e.pointerType==='mouse'){hover=i;details(i)}};
  b.onkeydown=e=>{
    const step={ArrowLeft:-1,ArrowRight:1,ArrowDown:16,ArrowUp:-16}[e.key];
    if(step&&order[j+step]!=null){e.preventDefault();choose(order[j+step]);tiles[selected].focus()}
  };
  $('matrix').append(b);tiles[i]=b;b.tabIndex=i===selected?0:-1
}
$('matrix').onpointerleave=()=>{if(shown.length){hover=-1;details(selected)}};
function updateMode(){
  $('matrix').classList.toggle('painted',!!validSheet());

}
function renderFeatures(){
  if(!shown.length)return;
  tiles.forEach((b,i)=>{
    b.style.backgroundColor=tint(meanAt(301+i));
    if(!b.hasAttribute('aria-pressed'))b.setAttribute('aria-pressed',i===selected);
  });
  details(hover>=0?hover:selected);updateMode();loadAtlas()
}
const meter=(label,btn=false)=>{
  const el=document.createElement(btn?'button':'div');
  el.className='meter';el.innerHTML='<span>'+label+'</span><span class="track"><span class="fill"></span><i></i></span><span class="value"></span>';
  return el
};
const voteBars=[],sections=[];
groups.forEach(([group,...items])=>{
  const el=document.createElement('div');el.className='group';
  el.innerHTML='<h3>'+group+'</h3>';sections.push(el);
  items.forEach(name=>{const b=meter(name);el.append(b);voteBars.push(b)});
  $('votes').append(el)
});
function updateBar(el,value,original){
  el.querySelector('.fill').style.width=percent(value);
  el.querySelector('.value').textContent=percent(value);
  const marker=el.querySelector('i');
  marker.style.display=original===undefined?'none':'block';
  if(original!==undefined){marker.style.left=percent(original);el.title='Original '+percent(original)+' · '+delta(value-original)}
  else el.removeAttribute('title');
}
const rows=classes.map((c,i)=>{
  const b=meter(c,true);b.onclick=()=>{pinned=i;renderPrediction()};$('classes').append(b);return b;
});
function current(){return $('mute').checked&&neutral&&shown.length===3?neutral:shown.at(-1).summary}
function renderPrediction(){
  if(!shown.length)return;
  const base=shown.at(-1).summary,d=current(),changed=d!==base;
  const probs=d.slice(25,35),winner=probs.indexOf(Math.max(...probs)),chosen=pinned<0?winner:pinned;
  $('bestlabel').textContent=shown.length<3?'Preview':changed?'Feature at mean':'Most likely';
  $('winner').textContent=classes[winner];$('chance').textContent=percent(d[25+winner]);
  rows.forEach((row,i)=>{
    updateBar(rows[i],d[25+i],changed?base[25+i]:undefined);
    rows[i].setAttribute('aria-pressed',i===chosen);
    row.classList.toggle('leading',i===winner);
  });
  voteBars.forEach((el,i)=>updateBar(el,d[i],changed?base[i]:undefined));
  const path=paths[chosen];
  sections.forEach((sec,i)=>sec.classList.toggle('hit',path.some(([j])=>voteGroups[j]===i)));
  $('path').innerHTML=path.map(([j,yes])=>'<div class="row"><span>'+questions[j]+'</span><span class="answer">'+(yes?'Yes':'No')+'</span><span class="value">'+percent(yes?d[16+j]:1-d[16+j])+'</span></div>').join('');
  $('follow').hidden=pinned<0;
  $('impact').hidden=!changed;
  if(changed){
    const i=range(16).sort((i,j)=>Math.abs(base[j]-neutral[j])-Math.abs(base[i]-neutral[i]))[0];
    const k=range(10).sort((i,j)=>Math.abs(base[25+j]-neutral[25+j])-Math.abs(base[25+i]-neutral[25+i]))[0];
    $('impact').innerHTML=[[labels[i],i],[classes[k],k+25]].map(([label,j])=>
      '<div class="row"><span>'+label+'</span><strong>'+delta(neutral[j]-base[j])+'</strong></div>').join('');
  }
}
$('mute').onchange=()=>{
  if($('mute').checked&&!neutral)worker.postMessage({id:job,feature:selected});
  renderPrediction()
};
$('follow').onclick=()=>{pinned=-1;renderPrediction()};
function modal(title,html){
  pause();$('title').textContent=title;$('content').innerHTML=html;
  $('modal').showModal();$('modal').scrollTop=0;
}
$('close').onclick=()=>$('modal').close();
function inspect(i){
  focusId=i;
  const [col,family,desc]=features[i],j=order.indexOf(i);
  const cursor=$('cursor');
  cursor.style.left=(j%16)*6.25+'%';cursor.style.top=Math.floor(j/16)*6.25+'%';
  crop($('closeup'),i);
  $('chosen').innerHTML='<span class="tag">'+family+'</span><div class="rank">#'+(i+1)+' · column '+col+'</div><p>'+desc+'</p><strong class="mono">'+fmt(shown[viewIndex()].summary[45+i])+'</strong>';
}
function browse(){
  if(!shown.length||waiting)return;
  modal('256 feature maps','<div class="atlas"><div id="wallbox"><canvas id="wall" tabindex="0" aria-label="All maps, navigate with arrow keys and select with Enter" width="1792" height="1792"></canvas><i id="cursor"></i></div><aside><canvas id="closeup" width="224" height="224"></canvas><div id="chosen"></div><button id="use" class="wide primary">Select feature</button><div id="family"></div><div class="note">Point or use arrow keys. Select a map to follow it into the votes.</div></aside></div>');
  const ctx=$('wall').getContext('2d');
  if(validSheet())drawSheet($('wall'));
  let start=0;
  recipes.forEach((group,j)=>{
    const first=start;start+=group.length;
    const btn=document.createElement('button');
    btn.innerHTML='<i style="background:'+groupColors[j]+'"></i>'+features[group[0][0]][1]+'<span>'+group.length+'</span>';
    btn.onclick=()=>{
      inspect(group[0][0]);$('wall').focus();
      if(validSheet()){
        drawSheet($('wall'));ctx.fillStyle='#0a1019bb';
        for(let i=0;i<256;i++)if(i<first||i>=first+group.length)ctx.fillRect(i%16*112,Math.floor(i/16)*112,112,112)
      }
    };
    $('family').append(btn)
  });
  const hit=e=>{
    const r=$('wall').getBoundingClientRect(),at=(x,l)=>clamp(Math.floor(16*x/l),0,15);
    return order[16*at(e.clientY-r.top,r.height)+at(e.clientX-r.left,r.width)]
  };
  const pick=()=>{choose(focusId);$('modal').close();tiles[selected].focus({preventScroll:true})};
  $('wall').onpointerenter=()=>{if(validSheet())drawSheet($('wall'))};
  $('wall').onpointermove=e=>{if(hit(e)!==focusId)inspect(hit(e))};
  $('wall').onclick=e=>{inspect(hit(e));if(e.pointerType!=='touch')pick()};
  $('use').onclick=pick;
  $('wall').onkeydown=e=>{
    if(e.key==='Enter'){pick();return}
    const d={ArrowLeft:-1,ArrowRight:1,ArrowDown:16,ArrowUp:-16}[e.key];
    if(d){e.preventDefault();if(validSheet())drawSheet($('wall'));inspect(order[clamp(order.indexOf(focusId)+d,0,255)])}
  };
  inspect(selected);$('wall').focus()
}
$('browse').onclick=browse;$('zoomFeature').onclick=browse;
$('tree').onclick=()=>{
  if(!shown.length)return;
  const d=current();
  modal('Decision tree','<p>Each branch shows the conditional chance of “yes”. Following a “no” branch uses its complement. Multiply the probabilities along one path to obtain the class probability.</p><div id="treeview"></div>');
  function visit(node,parent,branch){
    if(typeof node==='number'){
      const b=meter(branch+' · '+classes[node],true);updateBar(b,d[25+node]);b.onclick=()=>{pinned=node;renderPrediction();$('modal').close()};parent.append(b);return
    }
    const [j,left,right]=node;
    const b=meter(branch+' · '+questions[j]);updateBar(b,d[16+j]);parent.append(b);
    const el=document.createElement('div');el.className='indent';parent.append(el);
    visit(left,el,'Yes');visit(right,el,'No')
  }
  visit(tree,$('treeview'),'Start')
};
$('how').onclick=()=>modal('From pixels to classes',`
<p>This is the fiducial classifier in Yuan-Sen Ting’s <a href="https://arxiv.org/abs/2612.48790" target="_blank" rel="noopener">Galaxy10 paper</a>. It runs locally in a Rust WebAssembly worker. Images stay on your device.</p>
<h3>1 · Inspect the light</h3>
<p>Each galaxy is measured as supplied, rotated and shrunk, then rotated the other way, enlarged and mirrored. Live feed cycles through the six galaxies, changing rotation and zoom between frames. Each frame triggers fresh inference. The rate counts completed predictions per second. The time in the header includes inference and transfers between workers. The atlas draw time covers the 256 diagrams separately. Map drawings refresh asynchronously and settle at full detail on pause. Replay views spaces out the three results from one image. The view menu selects the map to inspect. Rotation and zoom change the input for all three. Open or drop a centered galaxy. The browser takes a square center crop and samples 256 × 256 RGB pixels. Drag the original to test centering. Reset restores its initial crop.</p>
<p>The ellipse shows the adopted disk radius and axis ratio at 128 × 128. The residual compares light with a smooth disk and bulge. Red marks an excess and blue a deficit. Polar unwraps the disk along angle and log radius after subtracting the smooth model. Polar, Arm fit and Error share a contrast scale in units of twice the sky noise plus 18% of the smooth model. Polar clips at ±3. Error uses the original light and clips at ±8. Arms only shows how the fit changed when spiral templates were allowed, on its own scale. A white map means no change. These display stretches leave the model unchanged.</p>
<h3>2 · Select a measurement</h3>
<p>Each square shows one measurement, grouped by family as in the paper. Maps show the chosen view. They illustrate source pixels, fitted patterns, or regions used by a statistic. Related statistics can share a field. The colored areas are scaled locally for visibility, and outlines show sampling ranges, geometry or thresholds. Empty regions can mean no structure passed a cut. Each background and border shows average compressed deviation from the training mean across the available views, with blue below and orange above. Click a square to read all three raw values. Setting a feature to its training mean replaces it in all three views and recomputes the predictions. Orange ticks show the original values. The two rows show the biggest vote and class changes in percentage points (pp). This measures model sensitivity.</p>
<h3>3 · Compare votes</h3>
<p>Each view is compared to 256 example galaxies with a Gaussian process. Sixteen predicted vote fractions are clipped and averaged across views. Red dots mark vote groups used along the selected class path. Some questions reach fewer volunteers, so their votes need not sum to 100%. Weak bars and medium winding split between their two sides.</p>
<h3>4 · Follow a class</h3>
<p>A model fitted to the first 32 training labels of seed 0 combines nine questions with a direct classifier. Select any class to see its path. The final answer uses all three views. Probabilities apply to Galaxy10-like images and may be unreliable for other inputs.</p>
<p>Examples from <a href="https://zenodo.org/records/10845026" target="_blank" rel="noopener">Galaxy10 DECaLS</a>, Henry Leung et al., <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>. Unmodified RGB cutouts. Source algorithm and model by Yuan-Sen Ting, MIT.</p>`);
$('download').onclick=()=>{
  if(shown.length!==3)return;
  pause();
  const keyed=(keys,arr)=>Object.fromEntries(keys.map((k,i)=>[k,arr[i]]));
  const outputs=d=>({votes:keyed(labels,d),questions:keyed(questions,d.slice(16)),probabilities:keyed(classes,d.slice(25))});
  const json={
    image:source.name,offsetPixels:[dx,dy],rotation:+$('rotate').value,zoom:+$('zoom').value/100,trainingRows:payload.train,features:range(256).map(i=>Math.fround(meanAt(573+i))),
    views:shown.map(({summary:s})=>({geometry:keyed(['x','y','radius','axisRatio','angleRadians','skyNoise','peak','diskScale','bulgeToPeak','meanError'],s.slice(35)),raw:Array.from(s.slice(45,301)),transformed:Array.from(s.slice(301,557)),scaled:Array.from(s.slice(573)),viewVotes:keyed(labels,s.slice(557,573)),running:outputs(s)})),
    columns:features,original:outputs(shown[2].summary),selectedFeatureRank:selected+1,
    neutralized:neutral?outputs(neutral):null,displayed:outputs(current())
  };
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(json,null,2)],{type:'application/json'}));
  a.download='galaxy10-measurements.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
};
// Small screens keep the four stages visible. Open one to inspect the
// controls in detail without altering the size of the other panels.
const panels=[...document.querySelectorAll('.panel')];
function exitStage(){
  panels.forEach(el=>el.classList.remove('focus'));
  document.body.classList.remove('expanded')
}
panels.forEach((panel,i)=>{
  const btn=document.createElement('button');
  btn.className='expand';btn.setAttribute('aria-label','Expand or close '+['image','features','votes','classes'][i]);
  btn.onclick=()=>{
    const open=panel.classList.contains('focus');
    exitStage();
    if(!open){panel.classList.add('focus');document.body.classList.add('expanded');panel.scrollTop=0}
  };
  panel.querySelector('h2').append(btn)
});
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('modal').open)exitStage()});
window.addEventListener('resize',()=>{if(!document.querySelector('.expand').offsetWidth)exitStage()});
gallery(0);

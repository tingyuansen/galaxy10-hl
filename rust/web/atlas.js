// Projection and annotations for the paper's 256 measurement diagrams.
// All fields come from the active Rust view. This worker never predicts.
let W;
const L=96*48, tau=Math.PI*2, step=tau/96;
const table=(fn,n=L)=>{
  const a=new Float32Array(n);
  for(let i=0;i<n;i++)a[i]=fn(i,Math.floor(i/96),i%96);
  return a
};
const roll=(i,j)=>i-i%96+(i%96+j+96)%96;
const seq=(n,f)=>{const a=new Array(n);for(let i=0;i<n;i++)a[i]=f(i);return a};
const avg=x=>{let s=0;for(let i=0;i<x.length;i++)s+=x[i];return s/x.length};
const med=x=>{const a=x.slice().sort();return (a[a.length/2]+a[a.length/2-1])/2};
const maxIndex=x=>x.indexOf(Math.max(...x));
const ink='#16191f',red='#da394a',paper='#ffffff';
let block,ctx,pic,pixel,atlas,draw;
function resize(width){
  if(width===W)return;
  W=width;
  block=new OffscreenCanvas(W,W);ctx=block.getContext('2d',{willReadFrequently:true});
  pic=ctx.createImageData(W,W);pixel=new Uint32Array(pic.data.buffer);
  atlas=new OffscreenCanvas(W*16,W*16);draw=atlas.getContext('2d')
}
const radii={
  rings:[.025,1.6,48,true],slit:[1/32,33/32,33,true],
  turn:[.105,1.6,48],pitch:[.13,1.21,48],wind:[.1,1.45,48],model:[.14,2.10,48]
};
const radius=(kind,i)=>{
  const [a,b,n,linear]=radii[kind];return linear?a+(b-a)*i/(n-1):a*(b/a)**(i/(n-1))
};
let m,cache,x,y,R,Q,T,noise,peak;
const memo=(key,make)=>{if(!cache.has(key))cache.set(key,make());return cache.get(key)};
const contrast=(a,n)=>a.map((v,i)=>{
  if(i%96===0)n.current=med(a.subarray(i,i+96));
  return (v-n.current)/Math.max(n.floor,.08*Math.abs(n.current))
});
function projection(kind,round,zoom){
  const [a,b,n,linear]=radii[kind];
  const [r,q,t]=['slit','pitch','turn'].includes(kind)?m.frame:[R,Q,T];
  const ratio=round?1:q,c=Math.cos(t),s=Math.sin(t);
  const sky=new Int32Array(W*W),ring=new Int32Array(W*W),base=new Uint32Array(W*W);
  const scale=W/(2*zoom),half=zoom*r;
  const point=(rho,phi)=>{
    const u=rho*Math.cos(phi),v=rho*ratio*Math.sin(phi);
    return [W/2+scale*(c*u-s*v),W/2+scale*(s*u+c*v)]
  };
  const pos=(u,v)=>[W/2+(u-x)*scale/r,W/2+(v-y)*scale/r];
  for(let i=0;i<sky.length;i++){
    const dx=((i%W+.5)/W*2-1)*half,dy=((Math.floor(i/W)+.5)/W*2-1)*half;
    const col=Math.round(x+dx),row=Math.round(y+dy);
    const k=col>=0&&col<128&&row>=0&&row<128?128*row+col:-1;
    sky[i]=k;base[i]=(k<0?0:Math.round(72*Math.sqrt(clamp(m.light[k]/peak))))<<24;
    const u=(dx*c+dy*s)/r,v=(dy*c-dx*s)/(ratio*r),rad=Math.sqrt(u*u+v*v);
    const j=Math.round((n-1)*(linear?(rad-a)/(b-a):Math.log(rad/a)/Math.log(b/a)));
    ring[i]=j>=0&&j<n?96*j+(Math.round(Math.atan2(v,u)/step)+96)%96:-1;
  }
  return {point,pos,sky,ring,base,scale,r}
}
function cell(kind='rings',round=0,lo=0,hi=radii[kind][2]-1,zoom){
  const start=radius(kind,lo-.5),stop=radius(kind,hi+.5);
  const ends=zoom===undefined;
  zoom??=clamp(1.2*stop,.2,kind==='turn'?1.62:2.6);
  const {point,pos,sky,ring,base,scale,r}=memo([kind,round,zoom].join(),()=>projection(kind,round,zoom));
  const lines=[];
  pixel.set(base);
  function path(points,color=ink,width=1.4,dash=false){
    lines.push(()=>{
      ctx.strokeStyle=color;ctx.lineWidth=width*W/112;ctx.setLineDash(dash?[3,2]:[]);
      ctx.beginPath();for(const p of points)ctx.lineTo(...p);ctx.stroke();
    })
  }
  const arc=(r,a,b,...style)=>path(seq(100,i=>point(r,a+(b-a)*i/99)),...style);
  const oval=(r,...style)=>arc(r,0,tau,...style);
  const ray=(a,b,phi,...style)=>path([point(a,phi),point(b,phi)],...style);
  const circle=([x,y],size,color=ink,outline=false)=>lines.push(()=>{
    ctx.beginPath();ctx.arc(x,y,size*W/112,0,tau);ctx.fillStyle=ctx.strokeStyle=color;ctx.lineWidth=2*W/112;
    ctx.setLineDash([]);outline?ctx.stroke():ctx.fill();
  });
  const spiral=(k,rate,phase,from,to,...style)=>{
    for(let h=0;h<k;h++)path(seq(90,i=>{
      const z=from*(to/from)**(i/89);return point(z,rate*Math.log(z)+(tau*h-phase)/k)
    }),...style);
  };
  function layer(field,key='signed',top,opts={}){
    const {mask,low=0,fade=1}=opts;
    const signed=['signed','sense','balance','temp','green','violet'].includes(key);
    const cart=field.length===16384,idx=cart?sky:ring;
    top=top||quantile(cart?field:field.subarray(lo*96,(hi+1)*96));
    for(let i=0;i<idx.length;i++){
      const j=idx[i];
      if(j<0||(!cart&&(j<lo*96||j>=(hi+1)*96))||(mask&&!mask[j]))continue;
      const u=signed?.5+field[j]/(2*top):.035+.965*(field[j]-low)/Math.max(1e-10,top-low);
      const a=paint(key,u);
      if(fade===1)pixel[i]=a;
      else {
        const src=pixel[i],bg=255-(src>>>24);
        const b=(src>>>24)===255?src:bg*65793;
        pixel[i]=0xff000000|((a&255)*fade+(b&255)*(1-fade))|(((a>>8&255)*fade+(b>>8&255)*(1-fade))<<8)|(((a>>16&255)*fade+(b>>16&255)*(1-fade))<<16);
      }
    }
  }
  function outline(mask){
    const idx=mask.length===16384?sky:ring;
    for(let i=W;i<idx.length-W;i++)if(mask[idx[i]]&&(!mask[idx[i-1]]||!mask[idx[i+1]]||!mask[idx[i-W]]||!mask[idx[i+W]]))pixel[i]=0xff221b17;
  }
  function finish(){
    if(ends){oval(start,'#35363c',.9);oval(stop,'#35363c',.9)}
    ctx.putImageData(pic,0,0);for(const f of lines)f()
  }
  return {layer,outline,start,stop,point,pos,scale,r,path,ray,arc,oval,circle,spiral,finish}
}
// Project a particular azimuthal Fourier mode back onto its source annulus.
function coef(a,k,j=0){
  let re=0,im=0;
  for(let i=0;i<96;i++){const p=i*k*step,v=a[96*j+i];re+=v*Math.cos(p);im-=v*Math.sin(p)}
  return [re/96,im/96]
}
function harmonics(a,first,last=first){
  const b=new Float32Array(a.length);
  for(let j=0;j<a.length/96;j++)for(let k=first;k<=last;k++){
    const [u,v]=coef(a,k,j);
    for(let i=0;i<96;i++)b[96*j+i]+=2*(u*Math.cos(i*k*step)-v*Math.sin(i*k*step))
  }
  return b
}
const ops={};
ops.profile=(q,l)=>{
  const [a,b,t,xc,yc]=m['ellipse'+l], [qb,ds,bs]=m.fit;
  const z={bulge:.36,bulge_ratio:Math.max(.16,1.5*a/R),size:Math.max(.5,1.45*a/R),offset:Math.max(.5,1.45*a/R)};
  const c=cell('rings',0,0,47,z[q]||1.3);
  if(q==='error')c.layer(m.error.map(Math.abs),'gold');
  else c.layer((q==='disk'?m.disk:m.light).map(v=>Math.asinh(Math.max(0,v)*(q==='peak'?1/(3*noise):30/peak))),'gray');
  if(q==='bulge'){
    const v=table(i=>{
      const dx=(i%128-x)/R,dy=(Math.floor(i/128)-y)/R;
      const u=dx*Math.cos(T)+dy*Math.sin(T),w=(dy*Math.cos(T)-dx*Math.sin(T))/qb;
      return (1+(Math.hypot(u,w,1.25/R)-1.25/R)/bs)**-2
    },16384);
    c.layer(v,'gold',.5,{mask:v.map(x=>x>.03)});
  }else if(q==='peak'){
    let p=0,best=-1;for(let i=0;i<m.light.length;i++){const score=(Math.max(m.light[i],0)+.01)*Math.exp(-((i%128-63.5)**2+(Math.floor(i/128)-63.5)**2)/242);if(score>best){best=score;p=i}}
    c.circle(c.pos(p%128,Math.floor(p/128)),4,red,true)
  }else if(q==='disk'){c.oval(ds,red,2.4);c.oval(1,ink,1,true)}
  else if(q!=='error'){
    c.outline(m['mask'+l]);
    const bulge=q==='bulge_ratio',angle=bulge?T:t,ratio=bulge?qb:b;
    const point=phi=>{
      const u=a*Math.cos(phi),v=a*ratio*Math.sin(phi);
      return c.pos((bulge?x:xc)+u*Math.cos(angle)-v*Math.sin(angle),(bulge?y:yc)+v*Math.cos(angle)+u*Math.sin(angle))
    };
    if(q==='offset'){c.circle(c.pos(x,y),2);c.circle(c.pos(xc,yc),5,red,true)}
    else{
      if(q!=='radius')c.path(seq(91,i=>point(i*tau/90)),red,1.9);
      if(q.includes('ratio'))for(const i of [0,Math.PI/2])c.path([point(i),point(i+Math.PI)],red,1.6);
      else c.path([c.pos(xc,yc),point(0)],red,3)
    }
  }
  return c
};
ops.rings=(q,b,largest,k,last)=>{
  const c=cell('rings',0,b*4,b*4+3),{d,colour:v}=m;
  let f=d,key='signed';
  if(q==='mean_light'){f=m.bright;key='gray'}
  if(q==='harmonics')f=harmonics(d,k,last);
  if(q==='mean_colour'){const center=med(v.subarray(0,38*96));f=v.map(x=>x-center);key='temp'}
  if(q==='colour_scatter'){const means=seq(48,i=>avg(v.subarray(i*96,i*96+96)));f=table((i,j)=>v[i]-means[j]);key='temp'}
  if(q==='positive_residual'){f=d.map(x=>Math.max(0,x));key='gold'}
  if(q==='angular_roughness'){f=table(i=>Math.abs(d[i]-d[roll(i,-3)]));key='purple'}
  if(q==='even_residual')f=table(i=>(d[i]+d[roll(i,48)])/2);
  if(q==='colour_residual_product'){f=table(i=>d[i]*v[i]);key='violet'}
  const band=f.subarray(b*384,(b+1)*384),top=quantile(band),low=Math.min(...band);
  if(largest){
    const hit=maxIndex(seq(4,i=>{
      const row=band.subarray(i*96,i*96+96);
      if(q.startsWith('mean'))return avg(row);
      return avg(row.map(x=>x*x))-avg(row)**2
    }));
    c.layer(f,key,top,{fade:.32,low});c.layer(f,key,top,{mask:table((_,j)=>j===4*b+hit),low})
  }else c.layer(f,key,top,{low});
  return c
};
ops.companions=q=>{
  const c=cell('rings',0,0,47,1.3),[u,v]=m.companion;
  c.layer((q==='model'?m.model:m.light).map(z=>Math.asinh(30*z/peak)),'gray',Math.asinh(30));
  if(u>=0){
    if(q==='model')for(const f of [.04,.075,.15,.3])c.outline(m.blurred.map(z=>z>f*peak));
    else{
      const other=c.pos(2*x-u,2*y-v);
      c.path([c.pos(u,v),other],ink,1.5,true);c.circle(other,6,red,true)
    }
    c.circle(c.pos(u,v),7,q==='model'?red:ink,true)
  }
  return c
};
// Eight-connected components. Unwrap angular neighbors across the seam.
function clusters(field,t,ring){
  const w=ring?96:128,seen=new Uint8Array(field.length),col=new Int32Array(field.length),all=[];
  for(let i=0;i<field.length;i++)if(!seen[i]&&field[i]>t){
    const ids=[i];seen[i]=1;col[i]=i%w;let cyclic=false,sum=0;
    for(let k=0;k<ids.length;k++){
      const p=ids[k],y=Math.floor(p/w);sum+=field[p];
      for(let b=y-1;b<=y+1;b++)for(let a=col[p]-1;a<=col[p]+1;a++){
        if(!ring&&(a<0||a>=w))continue;
        const j=b*w+((a%w+w)%w);
        if(!(field[j]>t))continue;
        if(!seen[j]){seen[j]=1;col[j]=a;ids.push(j)}else if(col[j]!==a)cyclic=true;
      }
    }
    if(cyclic||ids.length<(ring?9:4))continue;
    const u=ids.map(i=>col[i]),v=ids.map(i=>Math.floor(i/w));
    const h=avg(u),l=avg(v),du=u.map(a=>a-h),dv=v.map(a=>a-l);
    const xx=avg(du.map(a=>a*a)),yy=avg(dv.map(a=>a*a)),xy=avg(du.map((a,i)=>a*dv[i]));
    all.push({ids,sum,h,l,xx,yy,xy,left:Math.min(...u)-.5,right:Math.max(...u)+.5,lo:Math.min(...v)-.5,hi:Math.max(...v)+.5})
  }
  return all
}
ops.regions=(q,src,side,t,rank=1)=>{
  const c=cell('rings',0,0,47,1.45);
  const [f,found]=memo([src,side,t].join(),()=>{
    const data=m[src].map((v,i)=>{
      const d=Math.hypot(i%128-x,Math.floor(i/128)-y)/R;
      if(src==='residual'&&(d<=.07||d>=1.65))return 0;
      return side==='deficit'?-v:side==='lopsided'?v-m.opposite[i]:v
    });
    return [data,clusters(data,t,false).sort((a,b)=>b.sum-a.sum)]
  });
  const keep=new Uint8Array(f.length),one=found[rank-1],field=side==='deficit'?f.map(v=>-v):f;
  for(const b of ['count','total'].includes(q)?found:one?[one]:[])for(const i of b.ids)keep[i]=1;
  const top=quantile(field,.991);
  c.layer(field,'signed',top,{fade:.58});c.layer(field,'signed',top,{mask:keep});
  if(q==='area')c.layer(keep,'gray',1,{mask:keep});
  c.outline(keep);
  if(q==='count')for(const b of found)c.circle(c.pos(b.h,b.l),2);
  if(q==='size'&&one)c.circle(c.pos(one.h,one.l),Math.sqrt(one.xx+one.yy+1/6)*c.scale/R,red,true);
  return c
};
ops.layers=q=>{
  const c=cell('turn',0,0,47,q==='score'?.65:1.08),v=m.layers;
  c.layer(v.map(a=>15-a),'layers',16,{mask:v.map(a=>a>=0)});
  if(q==='direction')for(const sign of [-1,1]){
    const p=seq(16,i=>c.point(sign*m.moments[2*i+1]/c.r,m.moments[2*i]));
    c.path(p,red,1.6);for(const a of p)c.circle(a,1.7,red)
  }else{
    c.outline(v.map(a=>a>=0&&a<=m.barCut[0]));
    for(const [n,a] of [[m.barCut[0],m.barCut[1]],[m.barCut[0]+2,m.barCut[2]]]){
      const r=m.moments[2*n+1]/c.r;c.ray(-r,r,a,red,n===m.barCut[0]?3:1.5,n!==m.barCut[0])
    }
  }
  return c
};
ops.bar=(q,g,ch,n=21)=>{
  const c=cell('slit',g,0,32,clamp(1.3*(n+2.5+Math.floor((n+1)/2))/32,.5,1.2));
  const v=m['slit'+g+ch],h=v.map((a,i)=>{
    const wing=d=>{const b=(v[roll(i,-d)]+v[roll(i,d)])/2;return (a-b)/(Math.max(a,0)+Math.max(b,0)+4*noise)};
    return (wing(7)+wing(14))/2
  });
  c.layer(h,'signed',.3);
  const trial=n=>{
    const line=(j,a,b)=>avg(seq(b-a,i=>h[(a+i)*96+j]));
    const scores=seq(48,j=>{
      const a=[j,j+48].map(u=>line(u,Math.floor(n/3),n));
      const b=a.map((v,k)=>v-line(j+48*k,n+1,n+1+Math.floor(n/2)));
      return q==='excess'?Math.min(...a):Math.max(0,Math.min(...a))*Math.max(0,Math.min(...b))
    });
    return [n,Math.max(...scores),maxIndex(scores)*step]
  };
  for(const [i,_,phi] of q==='profile'?[seq(16,j=>trial(j+6)).sort((a,b)=>b[1]-a[1])[0]]:[trial(n),trial(n+1)]){
    for(const a of [phi,phi+Math.PI]){
      if(q==='profile'){c.ray(.015,1,a);c.ray(3.5/32,6.5/32,a,ink,4)}
      else c.ray((Math.floor(i/3)+.5)/32,(i+.5)/32,a,ink,2.6);
      if(q==='score')c.ray((i+1.5)/32,(i+1.5+Math.floor(i/2))/32,a,ink,2,true)
    }
  }
  return c
};
function hits(v,closed){
  const good=[];for(let i=0;i<v.length;i++)if(Math.abs(v[i])>1)good.push(i);
  return good.filter((j,i)=>(closed||i)&&v[j]*v[good.at(i-1)]<0)
}
ops.pitch=(q,g,ch,sharp,l,h)=>{
  const c=cell('pitch',g,l,h),r=j=>radius('pitch',j);
  const b=memo('pitch'+g+ch+sharp,()=>{
    const a=contrast(m['pitch'+g+ch],{floor:noise});
    const f=table(i=>(a[i]+a[roll(i,1)]+a[roll(i,-1)])/3);
    return sharp?table(i=>f[i]-(f[roll(i,-10)]+f[roll(i,10)])/2):f
  });
  if(q.includes('variation')){
    const z=b.map(Math.asinh);
    const dr=table((i,j)=>j>=h?0:Math.abs(z[i]-z[i+96])/.047464654);
    const da=table(i=>Math.abs(z[i]-z[roll(i,-1)])/step);
    if(q==='variation_pitch')c.layer(table(i=>(da[i]-dr[i])/(da[i]+dr[i]+.5)),'balance',1);
    else c.layer(q[0]==='r'?dr:da,q[0]==='r'?'blue':'gold');
    return c
  }
  c.layer(b,'signed',Math.min(6,quantile(b.subarray(l*96,(h+1)*96))));
  const n=(h-l+1)/6;
  if(['angular_rate','rate_pitch','rings_with_4'].includes(q)){
    const four=q==='rings_with_4';
    for(let j=l+(four?2:n);j<=h;j+=n*(four?1:q==='rate_pitch'?4:2)){
      const around=hits(b.subarray(96*j,96*j+96),true);
      c.oval(r(j),ink,1.3,four&&around.length<4);
      if(!four)for(const i of around)c.circle(c.point(r(j),i*step),2);
    }
  }
  const every={radial_rate:12,rate_pitch:24,rays_with_2:6,ray_scatter:6}[q];
  if(every)for(let i=0;i<96;i+=every){
    const a=hits(seq(h-l+1,j=>b[(l+j)*96+i]),false);
    c.ray(c.start,c.stop,i*step,ink,q==='ray_scatter'?.65+.75*a.length:1.25,q==='rays_with_2'&&a.length<2);
    if(every>6)for(const j of a)c.circle(c.point(r(l+j),i*step),2);
  }
  return c
};
ops.winding=(q,g,l,h,k,deg=45)=>{
  const c=cell('wind',g,l,h),d=m['wind'+g],n=h-l+1;
  const rate=1/Math.tan(deg*Math.PI/180);
  const summed=q==='net'||q==='balance';
  const field=new Float32Array(L);
  const score=[0,0],angles=[];
  for(const mode of summed?[1,2,3,4,5]:[k]){
    const a=seq(n,i=>coef(d,mode,l+i)),still=[avg(a.map(v=>v[0])),avg(a.map(v=>v[1]))];
    if(q==='fraction')c.spiral(k,0,Math.atan2(still[1],still[0]),c.start,c.stop);
    if(q!=='balance'){
      for(let j=l;j<=h;j++){
        const [re,im]=q==='stationary'?still:a[j-l];
        for(let i=0;i<96;i++)field[j*96+i]+=2*(re*Math.cos(mode*i*step)-im*Math.sin(mode*i*step))
      }
    }
    for(const [u,sign] of [-1,1].entries()){
      const p=seq(n,i=>sign*rate*mode*Math.log(radius('wind',l+i)));
      const x=avg(p.map(Math.cos)),y=avg(p.map(Math.sin)),norm=Math.sqrt(1-x*x-y*y);
      const co=p.map(v=>(Math.cos(v)-x)/norm),si=p.map(v=>(Math.sin(v)-y)/norm);
      const re=avg(a.map(([v,w],i)=>v*co[i]-w*si[i])),im=avg(a.map(([v,w],i)=>w*co[i]+v*si[i]));
      score[u]+=Math.hypot(re,im);if(mode===k)angles[u]=Math.atan2(im,re);
      if(q==='balance')for(let j=0;j<n;j++)for(let i=0;i<96;i++){
        const p=mode*i*step;
        field[(l+j)*96+i]+=2*((re*co[j]+im*si[j])*Math.cos(p)-(im*co[j]-re*si[j])*Math.sin(p))
      }
    }
  }
  c.layer(field);
  if(summed||q==='match'||q==='difference')for(let i=0;i<2;i++){
    const strong=i===maxIndex(score);
    if(strong||q!=='match')c.spiral(k,(i?1:-1)*rate,angles[i],c.start,c.stop,ink,strong?2:1.35,!strong)
  }
  return c
};
const band=b=>cell('model',0,6*b,6*b+5);
ops.colour=(q,b,sharp,green)=>{
  const c=band(b),v=m['color'+(2*sharp+green)];
  if(q==='mean'||q==='variance'){
    const center=med(v.subarray(0,36*96)),means=seq(48,i=>avg(v.subarray(96*i,96*i+96)));
    c.layer(table((i,j)=>v[i]-(q==='mean'?center:means[j])),green?'green':'temp')
  }else c.layer(table(i=>Math.abs(v[i]-v[roll(i,q==='opposite'?48:-4)])),green?'leaf':'gold');
  return c
};
ops.symmetry=(q,b,signal,fold=2)=>{
  const c=band(b),a=m.sym0,r=m.sym1,z=m.sym2;
  const v={total:a,red:r,blue:z,difference:table(i=>clamp(r[i]-z[i],-6,6))}[signal];
  const field=table(i=>{
    if(q==='negative')return Math.max(0,-v[i]);
    if(q==='mean')return v[i];
    if(q==='blue_excess')return Math.max(0,z[i]-r[i])*Math.max(0,a[i]);
    const copies=seq(fold-1,j=>v[roll(i,(j+1)*96/fold)]);
    if(q==='shared')return Math.max(0,Math.min(v[i],...copies));
    return Math.abs(v[i]-avg(copies))**(q==='square'?2:1)
  });
  const highlight=['negative','blue_excess','shared'].includes(q);
  if(highlight)c.layer(v,'signed',0,{fade:.5});
  c.layer(field,q==='mean'?'temp':signal==='blue'||q==='blue_excess'||q==='negative'?'blue':signal==='total'?'gray':'gold',0,{mask:highlight?field:null});
  return c
};
ops.arms=(q,b,signal,k)=>{
  const c=band(b),a=m.before,z=m.after.map(v=>clamp(v,-6,6));
  if(q==='rms')c.layer(harmonics([a,z,table(i=>a[i]-z[i])][signal],k));
  else {
    const f=table(i=>(a[i]-signal*a[roll(i,48)])**2-(z[i]-signal*z[roll(i,48)])**2);
    const sel=f.map(v=>q==='drop'?Math.max(0,v):q==='improved'?+(v>.25):-(v<-.25));
    c.layer(f,'sense',0,{fade:.45});c.layer(sel,q==='drop'?'leaf':'sense',0,{mask:sel})
  }
  return c
};
ops.remaining=(q,b,side='excess',k=1)=>{
  const c=band(b),z=m.after;
  if(['even','odd','abs','mean'].includes(q)){
    c.layer(q==='mean'?z:q==='abs'?z.map(Math.abs):table(i=>(z[i]+(q==='odd'?-1:1)*z[roll(i,48)])/2),q==='abs'?'gray':'signed');
  }else{
    const f=table(i=>side==='lopsided'?z[i]-z[roll(i,48)]:side==='deficit'?-z[i]:z[i]);
    const more=f.map(v=>Math.max(0,v-.75));
    const around=table(i=>avg(seq(6,j=>more[(6*b+j)*96+i])),96);
    const h=harmonics(around,k);
    const v=table(i=>q==='colour'?more[i]*m.red[i]:q==='harmonic'?h[i%96]:q==='strong'?+(f[i]>1.5):more[i]);
    c.layer(z,'signed',0,{fade:.4});
    c.layer(v,q==='colour'?'violet':q==='harmonic'?'signed':side==='excess'?'gold':side==='deficit'?'blue':'purple',0,{mask:v});
    if(q==='lopsided'&&around.some(Boolean)){
      const [u,v]=coef(around,1),t=-Math.atan2(v,u),r=Math.sqrt(c.start*c.stop);c.ray(0,r,t);c.circle(c.point(r,t),3)
    }
  }
  return c
};
const rate=k=>(k<9?1:-1)/Math.tan([9,12,15,18,22,27,33,41,51][k%9]*Math.PI/180);
ops.arm_fit=q=>{
  const c=cell('model',0,0,47,q==='bar'?1:q==='gain'?1.9:1.45);
  if(q==='bar'){
    c.layer(m.bar1);
    const [u,v]=coef(m.bar1,2,16);if(u||v)c.ray(-.9,.9,-Math.atan2(v,u)/2,ink,2)
  }else if(q==='zone'){
    const [k,i,phase,ok]=m.mode,w=harmonics(m.obs,k);
    const f=k===2?table(i=>w[i]-m.bar0[i]):w;
    c.layer(f,'signed',0,{fade:.45});c.layer(f,'signed',0,{mask:table((i,j)=>j>=32)});
    if(ok)c.spiral(k,rate(i),phase,.14,1.45);
    c.oval(radius('model',31.5))
  }else{
    const f=harmonics(m.obs,3),k=m.gain[0]-1;
    c.layer(f,'signed',0,{mask:table((i,j)=>j<35||j>42)});
    if(k>=0){
      let re=0,im=0;for(let j=0;j<35;j++){
        const [a,b]=coef(f,3,j),p=3*rate(k)*Math.log(radius('model',j));
        re+=a*Math.cos(p)-b*Math.sin(p);im+=b*Math.cos(p)+a*Math.sin(p)
      }
      c.spiral(3,rate(k),Math.atan2(im,re),.14,radius('model',34))
    }
  }
  for(const j of q==='gain'?[35.5,41.5]:[11.5,17.5])c.oval(radius('model',j),ink,1.3,true);
  return c
};
const du=Math.log(1.6/.105)/47;
const turn=(g,ch)=>memo('turn'+g+ch,()=>contrast(ch?m['turn'+g+ch]:m['turn'+g+'0'],{floor:noise*2}));
ops.track=(q,g,ch,t)=>{
  const c=cell('turn',g,0,47,1.3),r=i=>radius('turn',i);
  const found=memo('tracks'+[g,ch,t],()=>clusters(turn(g,ch),t,true).map(a=>{
    const span=(a.hi-a.lo)*du,arc=(a.right-a.left)*step;
    const slope=a.xy*step*du/(a.yy*du*du+1e-6/a.ids.length),trend=Math.abs(a.xy)/Math.sqrt(a.xx*a.yy+1e-12);
    return {...a,span,arc,slope,trend,radial:span*Math.exp(-arc)*clamp((34-a.l)/18),phi:a.h*step}
  }));
  const field=new Float32Array(L),pick=new Set();
  if(q==='largest'||q==='radial')pick.add(found[maxIndex(found.map(a=>q==='largest'?a.ids.length:a.radial))]);
  if(q==='pair'){
    let best=0;
    for(const a of found)for(const b of found){
      const score=(.5-.5*Math.cos(a.phi-b.phi))**4*Math.exp(-Math.abs(a.l-b.l)/6)*Math.min(a.radial,b.radial);
      if(score>best){pick.clear();pick.add(a);pick.add(b);best=score}
    }
  }
  let total=0,weighted=0;
  for(const [i,a] of found.entries()){
    for(const j of a.ids)field[j]=q==='count'?1+(i%7):q==='area'||pick.has(a)?7:3;
    const {phi,lo,hi,left,right,slope,span,arc,trend,l}=a;
    total+=a.ids.length;weighted+=a.ids.length*l;
    if(q==='radius'||(q==='pair'&&pick.has(a)))c.circle(c.point(r(l),phi),2.5);
    if(q==='pair'&&pick.has(a))c.ray(0,r(l),phi,ink,1.5,true);
    if(['span','difference'].includes(q)||(q==='radial'&&pick.has(a)))c.ray(r(lo),r(hi),phi,ink,2);
    if(['arc','difference'].includes(q))c.arc(r(l),left*step,right*step,ink,2);
    if(q==='fill'){
      for(const j of [lo,hi])c.arc(r(j),left*step,right*step);
      for(const j of [left,right])c.ray(r(lo),r(hi),j*step)
    }
    if(q==='aspect')c.path(seq(28,j=>c.point(r(lo+(hi-lo)*j/27),(left+(right-left)*j/27)*step)));
    if(['winding','tilt','strength'].includes(q)&&slope){
      const size=q==='winding'?trend*Math.min(span,arc/Math.abs(slope)):span;
      c.path(seq(28,j=>{const v=(j/27-.5)*size;return c.point(r(l)*Math.exp(v),phi+slope*v)}),ink,q==='strength'?.7+3*trend:2)
    }
  }
  if(q==='radius'&&total)c.oval(r(weighted/total));
  c.layer(field,q==='count'?'layers':'gold',8,{mask:field});return c
};
ops.edge=(q,g,ch,s,first,last,k)=>{
  const lo=Math.max(s,8*first),hi=Math.min(47-s,8*last+7),c=cell('turn',g,lo,hi);
  const [mag,sign,bin]=memo('edges'+[g,ch,s],()=>{
    const z=(ch?contrast(table(i=>m['turn'+g+'2'][i]-m['turn'+g+'1'][i]),{floor:noise*2}):turn(g,0)).map(Math.asinh);
    const a=new Float32Array(L),b=new Int8Array(L),d=new Uint8Array(L);
    for(let i=s*96;i<L-s*96;i++){
      const dr=(z[i+s*96]-z[i-s*96])/(2*s*du),da=(z[roll(i,s)]-z[roll(i,-s)])/(2*s*step);
      a[i]=Math.hypot(dr,da);b[i]=Math.sign(-dr*da);
      d[i]=Math.min(7,Math.floor(Math.atan2(Math.abs(da),Math.abs(dr))*16/Math.PI))
    }
    return [a,b,d]
  });
  const f=table((i,j)=>{
    if(j<lo||j>hi||(k!=null&&bin[i]!==k))return 0;
    const o=roll(i,48);
    if(q==='paired')return sign[i]*sign[o]>0?Math.min(mag[i],mag[o]):0;
    return q==='energy'?mag[i]:mag[i]*sign[i]
  });
  const signed=q!=='paired'&&q!=='energy',top=quantile(f.filter(Boolean),.95);
  c.layer(mag,'gray',1.6*quantile(mag.subarray(lo*96,(hi+1)*96)));
  c.layer(f.map(v=>Math.sign(v)*(.3+.7*clamp(Math.abs(v)/top))),signed?'sense':q==='paired'?'purple':'gold',1,{mask:f});
  if(q==='change')c.oval(radius('turn',8*last-.5),ink,2);
  if(k!=null){
    const p=Math.PI*(k+.5)/16,mid=Math.sqrt(c.start*c.stop);
    for(let i=0;i<8;i++){
      const dir=i%2?1:-1;
      c.path(seq(16,j=>{const t=(j/15-.5)*Math.min(.85*Math.log(c.stop/c.start)/Math.sin(p),.55/Math.cos(p));
        return c.point(mid*Math.exp(t*Math.sin(p)),i*tau/8+dir*t*Math.cos(p))}),signed?dir>0?'#18753c':'#762a83':ink,1.6)
    }
  }
  return c
};
onmessage=({data})=>{
  const {id,k,fields,geometry,recipes}=data;
  try {
    resize(data.small?40:112);m=fields;cache=new Map();[x,y,R,Q,T,noise,peak]=geometry;
    const begin=performance.now();draw.clearRect(0,0,16*W,16*W);
    for(const [i,key,...args] of recipes.flat()){
      const c=ops[key](...args);c.finish();
      draw.drawImage(block,(i%16)*W,Math.floor(i/16)*W)
    }
    const bitmap=atlas.transferToImageBitmap();
    postMessage({id,k,small:!!data.small,sample:data.sample,bitmap,ms:performance.now()-begin},[bitmap]);
    cache.clear();m=null
  }catch(e){postMessage({id,k,error:e.message+' '+e.stack})}
};

// Piecewise-linear display palettes, shared by the close-ups and feature maps.
// The paper's signed scales have a neutral *light* midpoint.
const palettes={};
for(const [key,stops] of Object.entries({
  signed:'053061 2166ac 4393c3 92c5de d1e5f0 f7f7f7 fddbc7 f4a582 d6604d b2182b 67001f',
  sense:'40004b 762a83 af8dc3 e7d4e8 f7f7f7 d9f0d3 7fbf7b 1b7837 00441b',
  balance:'003c30 018571 80cdc1 f5f5f5 dfc27d a6611a 543005',
  temp:'313695 4575b4 91bfdb ffffc2 fdae61 d73027 a50026',
  green:'8e0152 de77ae f1b6da f7f7f7 b8e186 4d9221 276419',
  violet:'2d004b 8073ac d8daeb f7f7f7 fee0b6 e08214 7f3b08',
  gray:'ffffff e7e7e7 bcbcbc 777777 343434 090909',
  gold:'ffffcc fed976 fd8d3c e31a1c 800026',
  blue:'f7fcf0 a8ddb5 4eb3d3 0868ac 084081',
  leaf:'ffffe5 addd8e 41ab5d 006837',
  purple:'fff7fb c994c7 dd1c77 7a0177',
  layers:'ffffd9 c7e9b4 41b6c4 225ea8 081d58'
})){
  const colors=stops.split(' ').map(x=>[0,2,4].map(i=>parseInt(x.slice(i,i+2),16)));
  const dst=new Uint8ClampedArray(256*4);
  for(let j=0;j<=255;j++){
    const t=j*(colors.length-1)/255,i=Math.min(colors.length-2,Math.floor(t));
    for(let c=0;c<3;c++)dst[4*j+c]=colors[i][c]+(t-i)*(colors[i+1][c]-colors[i][c]);
    dst[4*j+3]=255;
  }
  palettes[key]=new Uint32Array(dst.buffer);
}
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x));
const quantile=(x,q=.99)=>{const a=new Float32Array(x.length);for(let i=0;i<x.length;i++)a[i]=Math.abs(x[i]);a.sort();return a[Math.floor(q*a.length)]||a[a.length-1]||1};
const paint=(key,x)=>palettes[key][Math.round(255*clamp(x))];

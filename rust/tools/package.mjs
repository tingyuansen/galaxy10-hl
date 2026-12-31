// Assemble a single file that works from file:// with no network or package manager.
import {readFileSync,writeFileSync} from 'node:fs';
const text=path=>readFileSync(path,'utf8');
const binary=path=>readFileSync(path).toString('base64');
const payload={
  wasm:binary('target/wasm32-unknown-unknown/release/galaxy_hl.wasm'),
  worker:text('web/worker.js'),
  recipes:JSON.parse(text('data/recipes.json')),
  atlas:text('web/colors.js')+text('web/atlas.js'),
  samples:[8732,14009,17327,2111,361,3530].map(row=>({row,rgb:binary('data/samples/'+row+'.rgb')})),
  train:JSON.parse(text('data/training-rows.json')),
  features:JSON.parse(text('data/features.json'))
};
const css=text('web/style.css').replace(/FONT_([a-z-]+)/g,(_,name)=>binary('web/fonts/'+name+'.woff2'));
const licenses=['rethink'].map(n=>text('web/fonts/'+n+'-LICENSE.txt')).join('\n');
const html=text('web/index.html').replace('/*STYLE*/',()=>css)
  .replace('</body>',()=>'<script type="text/plain" id="licenses">'+text('../LICENSE')+'\n'+licenses+'</script></body>')
  .replace('/*APP*/',()=>text('web/colors.js')+text('web/app.js'))
  .replace('DATA_JSON',()=>JSON.stringify(payload).replaceAll('<','\\u003c'));
writeFileSync('Galaxy10.html',html);

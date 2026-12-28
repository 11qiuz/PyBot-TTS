'use strict';
const $=id=>document.getElementById(id);
const token=location.hash.slice(1)||sessionStorage.getItem('local-key');
if(token){sessionStorage.setItem('local-key',token);history.replaceState(null,'','/')}
let demo,score={},busy=false,clips={},current=null,version='',timer;
const sound=$('sound'),editor=$('script'),dialog=$('dialog');
const cfg=[['rate','语速',.70,1.45,.05,1,'×'],['pitch','音高',-5,5,.5,0,' 半音'],['gain_db','力度',-6,6,.5,0,' dB']];
const promptTexts=['清晨的风穿过窗户，吹动了桌上的白纸。','过了前面那座桥，往左拐就是邮局。','你喜欢晴天，还是下雨的日子？','我会把这本书放在你的背包里。','明天上午九点半，我们在地铁站见。'];
const make=(tag,txt,cls)=>{let el=document.createElement(tag);if(txt!=null)el.textContent=txt;if(cls)el.className=cls;return el};
const say=(msg,bad=false,target='status')=>{$(target).textContent=msg;$(target).classList.toggle('bad',bad)};
async function post(path,obj={}){
  const res=await fetch('/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Studio-Key':token||''},body:JSON.stringify(obj)});
  const data=await res.json();if(!res.ok)throw Error(data.error||'请重新双击 Start.cmd 打开。');return data
}
function list(all,key){
  $('voice').replaceChildren(...Object.entries(all).map(([k,v])=>new Option(v,k)));
  if(key&&all[key])$('voice').value=key
}
function lock(flag){
  busy=flag;
  for(const id of ['generate','enroll','add','cancel','voice','script','reset','example','apply','load','pick','gap','label','consent'])$(id).disabled=flag;
  document.querySelectorAll('.actions button,.range input,#recordings input,#tags button').forEach(b=>b.disabled=flag);
  clearInterval(timer);
  if(flag)timer=setInterval(async()=>{try{const x=await post('status');if(busy&&x.progress)say(x.progress+'…',false,dialog.open?'progress':'status')}catch{}},850)
}
function changed(){
  if(current)say('有改动，重新合成后生效。')
}
function sync(){
  score.text=editor.value;
  $('length').textContent=editor.value.length+' / 240 字符';
  $('json').value=JSON.stringify({voice:$('voice').value,score},null,2);
  $('tags').replaceChildren();
  for(const [i,c] of (score.cues||[]).entries()){
    const info=[c.stress?'强调':'',c.rate?'×'+c.rate:'',c.pitch?'音高':'',c.gain_db?'力度':'',c.pause_ms!=null?c.pause_ms+' ms':'',c.link?'连读':'',c.duration_ms?c.duration_ms+' ms':''].filter(Boolean);
    const b=make('button',c.word+' · '+info.join(' / ')+'  ×');
    b.title='移除这项动作';b.onclick=()=>{score.cues.splice(i,1);sync();changed()};$('tags').append(b)
  }
}
function set(doc){
  if(!doc||typeof doc.score?.text!=='string'||doc.score.text.length>240)throw Error('请打开含 voice 和 score.text 的表演谱。');
  const s=structuredClone(doc.score);
  if(s.cues!==undefined&&(!Array.isArray(s.cues)||s.cues.some(c=>typeof c?.word!=='string')))throw Error('请检查 cues 中的词。');
  if(doc.voice&&!Array.from($('voice').options).some(o=>o.value===doc.voice))throw Error('此谱的声线尚未登记。请修改 voice。');
  if(doc.voice)$('voice').value=doc.voice;
  score=s;editor.value=s.text;
  for(const [k,,lo,hi,,def] of cfg){$(k).value=s[k]??def;meter(k)}
  sync();changed()
}
function meter(key){
  const [,label,,,,,unit]=cfg.find(c=>c[0]===key);
  const val=Number($(key).value);
  $('v-'+key).textContent=(key==='rate'?val.toFixed(2):(val>0?'+':'')+val)+unit
}
for(const [key,label,min,max,step,def] of cfg){
  const div=make('div',null,'range'),row=make('div',null,'row'),l=make('label',label),o=make('output'),r=make('input');
  Object.assign(r,{type:'range',id:key,min,max,step,value:def});o.id='v-'+key;l.htmlFor=key;
  r.oninput=()=>{score[key]=Number(r.value);meter(key);sync();changed()};
  row.append(l,o);div.append(row,r);$('sliders').append(div);meter(key)
}
editor.oninput=()=>{const had=score.cues?.length||score.onsets?.length||score.rests?.length;
  delete score.cues;delete score.onsets;delete score.rests;sync();changed();
  if(had)say('文字已变化，已清除旧字位上的动作。')
};
$('voice').onchange=()=>{sync();changed()};
$('example').onclick=()=>set({voice:$('voice').value,score:demo.score});
$('reset').onclick=()=>set({score:{text:editor.value,seed:score.seed??3026}});
function action(op){
  const start=editor.selectionStart,end=editor.selectionEnd;
  const word=editor.value.slice(start,end);
  if(!/^[一-鿿㐀-䶿]+$/.test(word)){say('请先在台词里选中一段汉字，不含标点。',true);return}
  const prefix=editor.value.slice(0,start).replace(/[^一-鿿㐀-䶿]/g,'');
  const before=prefix+word;let occurrence=0;
  for(let p=0;p<=prefix.length;p++)if(before.startsWith(word,p))occurrence++;
  const value=Number($('ms').value);
  if(op==='gap'&&(!Number.isFinite(value)||value<0||value>1500||value>0&&value<35)){say('停顿请填 0 或 35 至 1500 毫秒。',true);return}
  const opts={strong:{stress:.7},slower:{rate:.78},up:{pitch:[0,1,2]},light:{gain_db:[0,-1,-3]},gap:{pause_ms:value}};
  const rows=score.cues??=[];let cue=rows.find(c=>c.word===word&&(c.occurrence??1)===occurrence);
  if(!cue){cue={word,occurrence};rows.push(cue)}
  if(op==='slower')delete cue.duration_ms;
  Object.assign(cue,opts[op]);sync();say('已标记“'+word+'”，请合成试听。')
}
document.querySelectorAll('[data-do]').forEach(b=>b.onclick=()=>action(b.dataset.do));
$('gap').onclick=()=>action('gap');
$('apply').onclick=()=>{try{set(JSON.parse($('json').value));say('已应用表演谱。')}catch(e){say(e.message,true)}};
$('load').onclick=()=>$('pick').click();
$('pick').onchange=async()=>{try{const f=$('pick').files[0];if(!f)return;if(f.size>65536)throw Error('表演谱超过 64 KiB。');set(JSON.parse(await f.text()));say('表演谱已打开。')}catch(e){say(e.message,true)}finally{$('pick').value=''}};
function download(blob,name){
  const a=make('a');a.href=URL.createObjectURL(blob);a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
$('saveScore').onclick=()=>download(new Blob([JSON.stringify({voice:$('voice').value,score},null,2)],{type:'application/json'}),'score.json');
$('save').onclick=()=>{if(current)download(current.blob,'PyBot-'+current.trace.voice+'-'+version+'.wav')};
function bars(blob){
  const bytes=Uint8Array.from(atob(blob.audio),x=>x.charCodeAt(0));
  const peaks=[],n=blob.trace.samples,start=bytes.length-n*3;
  for(let k=0;k<180;k++){
    let v=0;
    for(let i=Math.floor(k*n/180);i<Math.floor((k+1)*n/180);i++){
      const j=start+i*3,s=(bytes[j]|(bytes[j+1]<<8)|(bytes[j+2]<<16))<<8;
      v=Math.max(v,Math.abs(s/2147483648))
    }
    peaks.push(Math.sqrt(v))
  }
  return {peaks,blob:new Blob([bytes],{type:'audio/wav'}),trace:blob.trace}
}
function draw(){
  const c=$('peaks'),w=c.clientWidth,h=c.clientHeight,ratio=window.devicePixelRatio||1;
  c.width=w*ratio;c.height=h*ratio;const ctx=c.getContext('2d');ctx.scale(ratio,ratio);
  const n=Math.max(12,Math.floor(w/4)),pos=current?sound.currentTime/current.trace.seconds:0;
  for(let i=0;i<n;i++){
    const v=current?Math.max(...current.peaks.slice(Math.floor(i*180/n),Math.max(1+Math.floor(i*180/n),Math.floor((i+1)*180/n)))):0;
    const dh=Math.max(2,v*h*.96);ctx.fillStyle=current?(i/n<pos?'#C4FA8C':'#81a9a2'):'#57807a';ctx.fillRect(i*w/n,(h-dh)/2,2.2,dh)
  }
}
const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
function progress(){
  draw();if(!current)return;
  const t=sound.currentTime;
  $('time').textContent=clock(t)+' / '+clock(current.trace.seconds);
  $('seek').value=1000*t/current.trace.seconds;
  const events=current.trace.events;
  Array.from($('words').children).forEach((b,i)=>b.classList.toggle('playing',t*24000>=events[i].start&&t*24000<events[i].end))
}
function toggle(){if(!current)return;if(sound.paused)sound.play().catch(()=>say('请再点一次播放。',true));else sound.pause()}
function choose(name,reset=false){
  if(!clips[name])return;
  const old=current,newClip=clips[name],playing=!sound.paused&&!reset;
  let pos=0;
  if(old&&!reset&&old.trace.spoken===newClip.trace.spoken){
    const marks=t=>[0,...t.events.map(e=>e.start),t.samples],a=marks(old.trace),b=marks(newClip.trace),x=Math.round(sound.currentTime*24000);
    const i=a.findIndex(t=>t>x);
    if(i>0)pos=(b[i-1]+(b[i]-b[i-1])*(x-a[i-1])/(a[i]-a[i-1]))/24000
  }
  sound.pause();if(sound.src)URL.revokeObjectURL(sound.src);
  current=newClip;version=name;
  sound.src=URL.createObjectURL(current.blob);sound.currentTime=pos;
  for(const id of ['base','acted']){$(id).disabled=!clips[id];$(id).setAttribute('aria-pressed',id===name)}
  for(const id of ['play','save','seek'])$(id).disabled=false;
  $('words').replaceChildren(...current.trace.events.map(e=>{
    const b=make('button',e.char,e.cue?'hit':'');b.title=e.syllable+' · '+Math.round(e.net_ms)+' ms';
    b.onclick=()=>{sound.currentTime=e.start/24000;if(sound.paused)toggle()};return b
  }));
  say(current.trace.label+' · '+current.trace.seconds.toFixed(2)+' 秒 · 点字跳转');
  if(playing)toggle();progress()
}
$('base').onclick=()=>choose('base');$('acted').onclick=()=>choose('acted');
$('play').onclick=toggle;$('seek').oninput=()=>{if(current)sound.currentTime=Number($('seek').value)/1000*current.trace.seconds};
sound.ontimeupdate=progress;sound.onplay=()=>$('symbol').setAttribute('d','M5 4h5v16H5zM14 4h5v16h-5z');
sound.onpause=()=>$('symbol').setAttribute('d','M6 3L21 12L6 21Z');
window.addEventListener('resize',draw);
async function generate(){
  if(busy)return;
  if(!editor.value.trim()){say('请先输入台词。',true);return}
  lock(true);say('正在准备合成…');
  try{
    const voice=$('voice').value,s=structuredClone(score);
    const read=async request=>bars(await post('read',{voice,score:request}));
    const base=await read({text:s.text,seed:s.seed??3025});
    const edited=!!(s.cues?.length||s.onsets?.length||s.rests?.length||s.pitch||s.gain_db||(s.rate&&s.rate!==1));
    const acted=edited?await read(s):null;
    clips={base,acted};choose(edited?'acted':'base',true)
  }catch(e){say(e.message,true)}finally{lock(false)}
}
$('generate').onclick=generate;
window.addEventListener('keydown',e=>{
  if(dialog.open)return;
  if(e.key==='Enter'&&e.ctrlKey){e.preventDefault();generate()}
  if(e.key==='F5'){e.preventDefault();toggle()}
});
for(let i=0;i<5;i++){
  const row=make('div',null,'file'),label=make('label','选取 WAV'),f=make('input'),t=make('input');
  Object.assign(f,{type:'file',accept:'.wav,audio/wav',id:'f'+i,hidden:true});
  label.htmlFor=f.id;label.tabIndex=0;label.onkeydown=e=>{if(e.key==='Enter')f.click()};
  f.onchange=()=>{label.textContent=f.files[0]?.name||'选取 WAV';label.title=label.textContent};
  Object.assign(t,{type:'text',id:'t'+i,maxLength:140,placeholder:promptTexts[i]});t.setAttribute('aria-label','第 '+(i+1)+' 段原话');
  row.append(make('small',String(i+1)),label,f,t);$('recordings').append(row)
}
$('add').onclick=()=>{dialog.showModal();say('提示文字仅供选读，请填写实际原话。',false,'progress')};
$('cancel').onclick=()=>dialog.close();dialog.oncancel=e=>{if(busy)e.preventDefault()};
const file64=f=>new Promise((ok,fail)=>{const r=new FileReader();r.onload=()=>ok(r.result.split(',')[1]);r.onerror=()=>fail(Error('文件读取失败。'));r.readAsDataURL(f)});
$('enroll').onclick=async()=>{
  if(busy)return;
  lock(true);
  try{
    const label=$('label').value.trim();if(!label)throw Error('请填声线名称。');
    const consent=$('consent').checked;if(!consent)throw Error('请先确认有权使用录音。');
    const clips=[];
    for(let i=0;i<5;i++){
      const text=$('t'+i).value.trim(),file=$('f'+i).files[0];
      if(!text||!file)throw Error('请补齐第 '+(i+1)+' 段录音和文稿。');
      if(file.size>12*1024*1024)throw Error('每段录音请小于 12 MiB。');
      clips.push({text,audio:await file64(file)})
    }
    say('正在本机登记，请保留窗口…',false,'progress');
    const result=await post('enroll',{label,consent,clips});
    list(result.voices,result.item.key);sync();dialog.close();
    $('consent').checked=false;$('label').value='';
    document.querySelectorAll('#recordings input').forEach(el=>el.value='');
    document.querySelectorAll('#recordings label').forEach(el=>{el.textContent='选取 WAV';el.title=''});
    say((result.item.existing?'已复用登记。':'登记成功。')+(result.item.limited?'这组录音覆盖较少，请留意字音。':'')+'请合成新台词试试。')
  }catch(e){say(e.message,true,'progress')}finally{lock(false)}
};
draw();
post('info').then(data=>{demo=data.example;list(data.voices);set(demo);generate()}).catch(e=>say(e.message,true));

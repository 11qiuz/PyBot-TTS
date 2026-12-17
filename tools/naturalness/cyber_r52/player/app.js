'use strict';
(() => {
const $ = id => document.getElementById(id);
const $$ = selector => Array.from(document.querySelectorAll(selector));
const data = JSON.parse($('samples').textContent);
const sound = $('sound');
const studio = 'studio';
const f5 = 'F5_Direct';
const labels = data.labels;
const people = {studio:'原生朗读',welt:'男声 01 · welt',ssb0073:'男声 02 · ssb0073',ssb0005:'女声 01 · ssb0005',sparkle:'女声 02 · sparkle'};
const editions = {stories:['短篇试听','八段干声。可以连听《晚安》的普通对话和轻声版。'],compare:['同句对照','选一句话，切换发声者和版本。点击“按顺序听”可以连续比较。'],blind:['随机盲听','每轮最多八组，先选你更愿意听的声音，再看版本。']};
const colors = [['#ecd6ae','#e1673c'],['#d0dfcf','#c74e2a'],['#f6d894','#187b71'],['#bddce1','#e37843'],['#eab8a3','#cb5e3a'],['#cbdbbf','#268371'],['#ddd8ea','#695c8c']];
const nativeArms = ['Narration','Converse','Expressive','Hushed','Casual'];
const cloneArms = ['Connected','Calibrated',f5,'QuietClone'];
const duelCodes = {
  f5:['Calibrated',f5],prior:['Calibrated','Connected'],quiet:['QuietClone','Calibrated'],
  studio:['Narration','Casual'],talk:['Converse','Narration'],stress:['Expressive','Converse'],soft:['Hushed','Converse'],
};
const pad = n => String(n).padStart(2,'0');
const time = s => Math.floor(s/60)+':'+pad(Math.floor(s%60));
const icon = name => '<svg aria-hidden="true"><use href="#i-'+name+'"/></svg>';
const html = v => String(v).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const label = (id,v)=> { $(id).textContent = v; };
function button(text,fn,cls='') {
  const el=document.createElement('button');
  el.className=cls; el.innerHTML=text; el.addEventListener('click',fn); return el;
}
function options(id,values){$(id).replaceChildren(...values.map(([value,title])=>new Option(title,value)));}
function pressed(el,on) {el.setAttribute('aria-pressed',String(on));}
function hashIndex(n){return crypto.getRandomValues(new Uint32Array(1))[0] % n;}
function shuffled(items) {
  for(let i=items.length-1;i>0;--i){
    const j=hashIndex(i+1);
    [items[i],items[j]]=[items[j],items[i]];
  }
  return items;
}
const key = 'pybot-trials-'+data.version+'-'+data.id;
let memory = {};
let persistent = false;
try {
  const stored=JSON.parse(localStorage.getItem(key)||'{}');
  if (stored && typeof stored==='object' && !Array.isArray(stored)) memory=stored;
  localStorage.setItem(key,JSON.stringify(memory));
  persistent=true;
} catch (_) {}
function save() {
  if(persistent){
    try { localStorage.setItem(key,JSON.stringify(memory)); } catch (_) {persistent=false;}
  }
  label('storageNote', persistent?'记录只保存在当前浏览器。可导出 JSON 留存。':'本页关闭后记录会丢失，请先保存 JSON。');
}
let mode='stories', story=0, list='dev10', entry=0, sp='welt', arm='Connected', duel='f5', side=0;
let sample=null, serial=0, cue=-1, frameRequest=0, sequence=null, timer=null;
const marks=[new Set(),new Set()];
const prompts=()=>data.tables[list];
const prompt=()=>prompts()[entry];
const versions=()=>prompt().voices[sp];
const arms=()=>(sp===studio?nativeArms:cloneArms).filter(a=>versions()[a]);
const cases={};
for(const kind of Object.keys(duelCodes)){
  const choices=cases[kind]=[];
  for(const [name,rows] of Object.entries(data.tables)){
    for(const row of rows){
      for(const who of nativeArms.includes(duelCodes[kind][0])?[studio]:data.speakers){
        if(!duelCodes[kind].every(a=>row.voices[who][a]))continue;
        choices.push({row,sp:who,name});
      }
    }
  }
  if(!validSession(memory[kind], choices.length)){
    memory[kind]=trialDeck(choices,shuffled,()=>hashIndex(2));
  }
}
const round=()=>memory[duel];
const trial=()=>cases[duel][round().order[round().index]];
const choiceAt=(i,pos)=>duelCodes[duel][pos^round().reverse[i]];
const choice=pos=>choiceAt(round().index,pos);
const picked=()=>round().votes[round().index];
const both=()=>marks.every(set=>set.has('done'));
const revealed=()=>block(round()).complete;
function pairTakes(item,index){
  return [0,1].map(i=>item.row.voices[item.sp][choiceAt(index,i)]);
}
function adjustLevel(){
  let tracks=[];
  if(mode==='blind')tracks=pairTakes(trial(),round().index);
  if(mode==='compare'&&$('matched').checked)tracks=arms().map(k=>versions()[k]);
  const target=volumeFor(sample,tracks);
  let supported=false;
  try {
    sound.volume=target;
    supported=Math.abs(sound.volume-target)<0.001;
  } catch (_) {}
  $('levelError').hidden=supported||!tracks.length;
}
$('matched').onchange=adjustLevel;
function drawWave(values) {
  const bars=values.map(n=>'<i style="height:'+Math.max(4,n)+'%"></i>').join('');
  $('bars').innerHTML=bars; $('played').innerHTML=bars;
}
function tick(){
  if(!sample)return;
  if(mode==='blind'&&!revealed())return;
  const seconds=sample.frames/data.rate;
  const frac=Math.min(1,Math.max(0,sound.currentTime/seconds));
  $('seek').value=Math.round(1000*frac);
  $('seek').setAttribute('aria-valuetext',time(sound.currentTime)+' / '+time(seconds));
  label('elapsed',time(sound.currentTime));
  $('played').style.clipPath='inset(0 '+(100-100*frac)+'% 0 0)';
  if(mode==='stories'){
    let active=0;
    sample.cues.forEach((c,i)=>{if(sound.currentTime*data.rate+1>=c.offset)active=i;});
    if(active!==cue){cue=active; $$('.cue').forEach((c,i)=>c.setAttribute('aria-current',String(i===active)));}
  }
}
function update(){
  tick();
  if(!sound.paused&&!sound.ended)frameRequest=requestAnimationFrame(update);
}
function playing(value) {
  label('indicator',value?'播放中':sound.ended?'已播完':sound.currentTime>0?'已暂停':'待播放');
  $('player').classList.toggle('playing',value);
  $('toggle').innerHTML=icon(value?'pause':'play');
  $('toggle').setAttribute('aria-label',value?'暂停':'播放');
  $$('.track[aria-current="true"] .trackMark').forEach(el=>el.innerHTML=icon(value?'pause':'play'));
  cancelAnimationFrame(frameRequest);
  if (value) update();
}
function fail(msg){
  stopSequence(); playing(false); $('error').hidden=false; label('error',msg);
}
function play() {
  if(!sample)return;
  if(sound.ended)sound.currentTime=0;
  const ticket=serial;
  const request=sound.play();
  if(request)request.catch(err=>{
    if(ticket!==serial || err.name==='AbortError')return;
    fail(err.name==='NotAllowedError'?'浏览器已暂停自动播放。点击播放键即可继续。':'音频无法播放。请在解压后的文件夹中打开 Start.html，保留同级音频目录。');
  });
}
function stopSequence(){
  clearTimeout(timer);timer=null;sequence=null;
  $('sequence').innerHTML=icon('play')+'按顺序听';
  $('both').innerHTML=icon('play')+'连听 A 和 B';
}
function loadSample(item,auto=false) {
  serial++; sound.pause(); $('error').hidden=true; sample=item;cue=-1;
  sound.src=item.file;
  sound.load();
  adjustLevel();
  const concealed=mode==='blind'&&!revealed();
  $('player').classList.toggle('concealed',concealed);
  drawWave(concealed?Array(140).fill(21):item.wave);
  label('duration',concealed?'–:––':time(item.frames/data.rate));
  if(concealed){
    label('elapsed','–:––');$('seek').value=0;
    $('seek').setAttribute('aria-valuetext','揭晓后显示进度');
    $('played').style.clipPath='inset(0 100% 0 0)';
  }
  $('download').href=item.file;
  $('download').download=mode==='stories'?item.file.split('/').at(-1):mode==='compare'?prompt().id+'-'+sp+'-'+arm+'.wav':'take.wav';
  $('download').style.visibility=mode==='blind'?'hidden':'visible';
  $('seek').disabled=concealed;
  playing(false);tick();
  if(auto) play();
}
function toggle(){
  stopSequence();
  if(sound.paused) play();else sound.pause();
}
$('toggle').onclick=toggle;
$('loop').onclick=()=>{
  stopSequence(); sound.loop=!sound.loop; pressed($('loop'),sound.loop);
};
$('seek').addEventListener('input',()=>{
  if(!sample||$('seek').disabled)return;
  sound.currentTime=+$('seek').value/1000*sample.frames/data.rate;
  tick();
});
sound.addEventListener('playing',()=>{if(!sound.paused) playing(true);});
sound.addEventListener('pause',()=>{if(sound.paused) playing(false);});
sound.addEventListener('loadedmetadata',tick);
sound.addEventListener('timeupdate',tick);
sound.addEventListener('error',()=>{if(sound.error)fail('浏览器无法打开这条 WAV，请检查是否解压完整。');});
sound.addEventListener('ended',()=>{
  if(!sound.ended)return;
  playing(false);tick();
  if(mode==='blind'){
    marks[side].add('done'); paintVotes();
  }
  if(sequence && sequence.length){
    timer=setTimeout(()=>{
      if(!sequence || !sequence.length)return;
      if(mode==='blind')selectSide(sequence.shift(),true);
      else compareArm(sequence.shift(),true);
    },550);
  }else stopSequence();
});
function focusRow(){
  const box=$('tracks');
  const item=box.querySelector('[aria-current="true"]');
  if(!item)return;
  const outer=box.getBoundingClientRect();
  const inner=item.getBoundingClientRect();
  if(inner.top<outer.top || inner.bottom>outer.bottom)box.scrollTop+=inner.top-outer.top-(outer.height-inner.height)/2;
}
function filtered(){
  const needle=$('filter').value.trim().toLowerCase();
  return prompts().map((row,i)=>[row,i]).filter(([r])=>(r.text+' '+r.id).toLowerCase().includes(needle));
}
function paintList(){
  const stories=mode==='stories';
  const items=stories?data.stories.map((s,i)=>[s,i]):filtered();
  $('filters').hidden=stories; $('compareLink').hidden=!stories;
  $('tracks').classList.toggle('long',!stories);
  label('listTitle',stories?'播放列表':'选择台词');
  label('amount',stories?items.length+' 段':items.length+' / '+prompts().length);
  const rows=items.map(([row,i])=>{
    const selected=i===(stories?story:entry);
    const detail=stories?'<b>'+html(row.title)+'</b><small>'+html(row.kind)+'</small>':'<b>'+html(row.text)+'</b>';
    const body='<span class="number">'+(selected?icon('waves'):pad(i+1))+'</span><span>'+detail+'</span>'+
      (stories?'<time>'+time(row.frames/data.rate)+'</time>':'')+
      '<span class="trackMark">'+icon(selected&&!sound.paused?'pause':'play')+'</span>';
    const el=button(body,()=>{
      stopSequence();
      if(selected){toggle();return;}
      if(stories)story=i;else entry=i;
      show(true);
    },'track');
    el.setAttribute('aria-current',String(selected));
    return el;
  });
  $('tracks').replaceChildren(...rows);
  if(!rows.length)$('tracks').innerHTML='<p class="empty">本组没有匹配的台词。</p>';
  focusRow();
}
function storyScreen(auto){
  const r=data.stories[story];
  const roles=[...new Set(r.cues.map(c=>c.speaker==='studio'?'原生朗读':c.speaker))];
  label('position','SIDE A   /   '+pad(story+1)+' · '+r.kind);
  label('title',r.title); label('byline',roles.join('  ×  '));
  label('tapeId',pad(story+1));
  $('player').style.setProperty('--paperTape',colors[story%colors.length][0]);
  $('player').style.setProperty('--stripe',colors[story%colors.length][1]);
  $('lyrics').replaceChildren(...r.cues.map(c=>{
    const line=button('<span>'+time(c.offset/data.rate)+'</span><bdi>'+html(c.text)+'</bdi>',()=>{
      sound.currentTime=c.offset/data.rate;tick();play();
    },'cue');
    line.title=(c.speaker==='studio'?'原生朗读':c.speaker)+'  ·  '+(c.script||c.text); return line;
  }));
  loadSample(r,auto);paintList();
}
function compareArm(code,auto){
  arm=versions()[code]?code:arms()[0];
  const audio=versions()[arm];
  label('position',data.titles[list]+'   /   '+pad(entry+1)+' · '+pad(prompts().length));
  label('title',prompt().text);label('byline',people[sp]+'　／　'+labels[arm]);
  $('choices').replaceChildren(...arms().map(name=>{
    const item=versions()[name];
    const el=button(icon('play')+'<span>'+html(labels[name])+'</span><time>'+(item.frames/data.rate).toFixed(1)+' s</time>',()=>{
      stopSequence();compareArm(name,true);
    },'takeBtn');
    pressed(el,name===arm);
    return el;
  }));
  label('compareNote',sp===studio?'五种读法来自同一位发音者。轻声保留声调。':
    list==='dev10'?'同一声线、同一原文。F5-TTS 的头尾静音也原样保留。':'这组有三版克隆。要听 F5-TTS，请切换至“F5 同文”文本组。');
  loadSample(audio,auto);
}
function compareScreen(auto){
  $('voice').value=sp;$('corpus').value=list;
  compareArm(arm,auto);paintList();
}
function stopLoop(){sound.loop=false;pressed($('loop'),false);}
$('sequence').onclick=()=>{
  if(sequence!==null){stopSequence();sound.pause();return;}
  stopLoop();
  sequence=arms();
  $('sequence').innerHTML=icon('pause')+'结束连播';
  compareArm(sequence.shift(),true);
};
$('corpus').onchange=()=>{
  list=$('corpus').value;entry=0;$('filter').value=''; show(false);
};
$('voice').onchange=()=>{sp=$('voice').value;show(false);};
$('filter').oninput=paintList;

function voteResults(showHidden=false) {
  const opts=duelCodes[duel];
  const totals={[opts[0]]:0,[opts[1]]:0,tie:0};
  const votes=[];
  for(const [key,value] of Object.entries(round().votes)){
    const i=Number(key);
    if(!showHidden&&!block(round(),i).complete)continue;
    const item=cases[duel][round().order[i]];
    const a=choiceAt(i,0),b=choiceAt(i,1);
    const got=value==='A'?a:value==='B'?b:value;
    if(value!=='skip')totals[got]++;
    votes.push({number:i+1,voice:item.sp,uid:item.row.id,text:item.row.text,corpus:item.name,
      A:a,B:b,sha256_A:item.row.voices[item.sp][a].sha256,sha256_B:item.row.voices[item.sp][b].sha256,
      label:value,preference:got,levels:pairTakes(item,i).map(track=>track.level),
      requestedGain:pairTakes(item,i).map(track=>volumeFor(track,pairTakes(item,i))),
      revealed:block(round(),i).complete});
  }
  const count=Object.values(totals).reduce((a,b)=>a+b,0);
  return {count,totals,votes};
}
function showScores(){
  const result=voteResults();
  label('totals',result.count+' 票');
  $('votes').innerHTML=Object.entries(result.totals).map(([k,n])=>'<div class="score"><span>'+
     html(k==='tie'?'差不多':labels[k])+'</span><b>'+n+'</b><div class="meter"><i style="width:'+
     (100*n/(result.count||1))+'%"></i></div></div>').join('');
  $('export').disabled=!Object.keys(round().votes).length;
}
function paintVotes(){
  const result=picked();
  const batch=block(round());
  const visible=batch.complete;
  label('progress','第 '+(Math.floor(batch.start/8)+1)+' 轮　'+batch.done+' / '+batch.size);
  label('levelNote',visible?'本轮已揭晓，可回看刚才的录音。':'盲听会尽量对齐播放音量。导出的 JSON 包含未揭晓的版本名。');
  $('ab').replaceChildren(...['A','B'].map((letter,i)=>{
    const note=visible?labels[choice(i)]:(marks[i].has('done')?'已听完':'点击试听');
    const el=button(icon('play')+'<span>'+letter+'<small>'+html(note)+'</small></span>',()=>{
      stopSequence();selectSide(i,true);
    },'takeBtn');
    pressed(el,i===side);return el;
  }));
  const canChoose=both()&&!result;
  for(const b of $$('[data-pick]')){
    b.disabled=!canChoose;
    pressed(b,result===b.dataset.pick);
  }
  label('voteTip',result?(result==='skip'?'已略过，未计票':result==='tie'?'已选差不多':'已选 '+result):canChoose?'可以投票了':'请先听完两条');
  $('reveal').disabled=!!result;
  label('reveal',result?(visible?'已揭晓':'已记录'):'略过，不计票');
  if(visible){
    label('byline',people[trial().sp]+'　／　'+labels[choice(side)]);
    if($('seek').disabled){
      $('player').classList.remove('concealed');
      drawWave(sample.wave);
      label('duration',time(sample.frames/data.rate));tick();
    }
    $('seek').disabled=false;
  }
  save();showScores();
}
function selectSide(i,auto){
  side=i;
  const item=trial();
  label('title',item.row.text);
  label('position','A / B   ·   '+pad(round().index+1)+' / '+pad(cases[duel].length));
  label('byline','录音 '+(i===0?'A':'B')+'　／　'+data.titles[item.name]);
  loadSample(item.row.voices[item.sp][choice(i)],auto);paintVotes();
}
function blindScreen(auto){
  $('duel').value=duel;
  label('blindCount',cases[duel].length+' 组');
  marks.forEach(s=>s.clear());selectSide(0,auto);
}
$('duel').onchange=()=>{duel=$('duel').value;show(false);};
function vote(kind){
  if(picked()||(kind!=='skip'&&!both()))return;
  stopSequence();
  round().votes[round().index]=kind;
  paintVotes();
}
$$('[data-pick]').forEach(b=>{b.onclick=()=>vote(b.dataset.pick);});
$('reveal').onclick=()=>vote('skip');
$('advance').onclick=()=>{
  round().index=nextCase(round());save();show(false);
};
$('both').onclick=()=>{
  if(sequence!==null){stopSequence();sound.pause();return;}
  sequence=[1];
  $('both').innerHTML=icon('pause')+'结束连播';
  selectSide(0,true);
};
$('export').onclick=()=>{
  const dataOut={version:data.version,checksum:data.checksum,librarySize:data.count,
    comparison:duelCodes[duel],library:data.id,groups:cases[duel].length,...voteResults(true)};
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(dataOut,null,2)],{type:'application/json'}));
  a.download='PyBot-R52-'+duel+'-votes.json';
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};

function show(auto=false){
  stopSequence();
  $('player').classList.toggle('spoken',mode!=='stories');
  $('art').hidden=mode!=='stories';
  $('lyricsBox').hidden=mode!=='stories';
  $('compareBox').hidden=mode!=='compare';
  $('listBox').hidden=mode==='blind';
  $('blindBox').hidden=mode!=='blind';$('blindPanel').hidden=mode!=='blind';
  $('loop').disabled=mode==='blind';
  if(mode==='stories')storyScreen(auto);
  else if(mode==='compare')compareScreen(auto);
  else {stopLoop();blindScreen(auto);}
}
function changeMode(name){
  mode=Object.hasOwn(editions,name)?name:'stories';
  $$('nav button').forEach(b=>pressed(b,b.dataset.tab===mode));
  label('headline',editions[mode][0]);label('subtitle',editions[mode][1]);
  show();
}
function move(step,auto=true){
  const advance=(n,size)=>(n+step+size)%size;
  if(mode==='stories')story=advance(story,data.stories.length);
  else if(mode==='compare'){
    const matches=filtered().map(t=>t[1]);
    if(!matches.length)return;
    const current=matches.indexOf(entry);
    entry=matches[current<0?(step>0?0:matches.length-1):advance(current,matches.length)];
  } else {
    round().index=advance(round().index,cases[duel].length);save();
  }
  show(auto);
}
$('prev').onclick=()=>move(-1);
$('next').onclick=()=>move(1);
options('voice',Object.entries(people).map(([k,v])=>[k,v]));
options('corpus',Object.entries(data.tables).map(([k,rows])=>[k,(k==='dev10'?'F5 同文':data.titles[k])+' · '+rows.length]));
$$('nav button').forEach(b=>b.onclick=()=>{if(mode!==b.dataset.tab)location.hash=b.dataset.tab;});
window.addEventListener('hashchange',()=>changeMode(location.hash.slice(1)));
$('gotoCompare').onclick=()=>{
  sp='welt';list='dev10';entry=0;arm='Connected';$('filter').value='';
  location.hash='compare';window.scrollTo(0,0);
};
$('help').onclick=()=>{stopSequence();sound.pause();$('about').showModal();};
$('close').onclick=()=>$('about').close();
document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||$('about').open||e.target.matches('select,input,textarea,[contenteditable]'))return;
  if(e.code==='Space'&&!e.target.closest('button,a')) {e.preventDefault();toggle();}
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
    e.preventDefault(); move(e.key==='ArrowRight'?1:-1);
  }
  if(/^[1-7]$/.test(e.key)){
    const i=Number(e.key)-1;
    if(mode==='blind' && i<2){stopSequence();selectSide(i,true);}
    if(mode==='compare' && i<arms().length){stopSequence();compareArm(arms()[i],true);}
  }
});
label('footerText',Object.values(data.tables).reduce((n,t)=>n+t.length,0)+' 句　·　'+data.count.toLocaleString('zh-CN')+' 条对照　·　'+data.stories.length+' 段短篇');
save();changeMode(location.hash.slice(1));
})();

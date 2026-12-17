// Run with node --test tools/naturalness/cyber_r5/test_player.cjs.
// Tiny in-memory DOM and audio doubles. No browser, user storage or audio devices.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const {webcrypto} = require('node:crypto');
const asset = name => readFileSync(join(__dirname,'player',name),'utf8');
const template = asset('page.html');
const code = asset('app.js');

class Element {
  constructor() {
    this.value=this.innerHTML=this.textContent='';
    this.children=[];
    this.attrs={}; this.dataset={}; this.events={};
    this.style={setProperty(key,value){this[key]=value;}};
    const names=new Set();
    this.classList={
      toggle:(k,val)=>val?names.add(k):names.delete(k),
      remove:k=>names.delete(k), contains:k=>names.has(k),
    };
  }
  addEventListener(name,fn){this.events[name]=fn;}
  emit(name,obj={}){this.events[name]?.(obj);this['on'+name]?.(obj);}
  click(){if(!this.disabled)this.emit('click');}
  replaceChildren(...a){this.children=a;}
  setAttribute(k,v){this.attrs[k]=v;}
  querySelector(s){
    assert.equal(s,'[aria-current="true"]');
    return this.children.find(item=>item.attrs['aria-current']==='true');
  }
  getBoundingClientRect(){return {top:0,bottom:25,height:25};}
  showModal(){this.open=true;}
  close(){this.open=false;}
  append(){} remove(){}
  get current(){return this.children.find(item=>item.attrs['aria-pressed']==='true');}
  select(value){this.value=value;this.emit('change');}
}
const fixture=()=>{
  const take=file=>({file,frames:48000,wave:[8,16,32],sha256:'hash-'+file});
  const list=(k,arms)=>Object.fromEntries(arms.map(a=>[a,take(k+'-'+a)]));
  const row=(id,text,f5)=>({id,text,voices:{studio:list(id,['Casual','Soft','Crisp','Lively','Low','Dialogue','LowRegister']),
    welt:list(id,['Connected','Natural',...(f5?['F5_Direct']:[]),'Clear'])}});
  const story=title=>({...take(title),title,kind:'故事',cues:[0,24000].map(offset=>({text:'句子',offset,speaker:'studio'}))});
  return {count:32,version:'test',speakers:['welt'],rate:24000,checksum:'unit-test-checksum',
    stories:[story('第一段'),story('第二段')],titles:{dev10:'对照',scenes:'场景'},
    tables:{dev10:[row('one','白云。',true),row('two','小雨？',true)],scenes:[row('three','场景',false)]},
    labels:{Connected:'连贯',Natural:'自然',F5_Direct:'F5',Clear:'清晰',Casual:'口语',Soft:'轻声'}};
};
function page({hash='',storage=new Map()}={}){
  const elements=Object.fromEntries([...template.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
  const buttons=key=>[...template.matchAll(new RegExp('data-'+key+'="([^"]+)"','g'))].map(m=>{
    const el=new Element();el.dataset[key]=m[1];return el;
  });
  const doc=new Element(),win=new Element(),tabs=buttons('tab'),picks=buttons('pick');
  const timers=new Map(),urls=[];
  let timer=0;
  const a=elements.sound;
  a.paused=true;a.currentTime=0;
  a.play=()=>{a.paused=false;a.ended=false;a.emit('playing');return Promise.resolve();};
  a.pause=()=>{a.paused=true;a.emit('pause');};
  a.load=()=>{a.ended=false;a.currentTime=0;};
  a.finish=()=>{a.paused=true;a.currentTime=2;a.ended=true;a.emit('ended');};
  elements.samples.textContent=JSON.stringify(fixture());
  doc.body=new Element();
  doc.getElementById=id=>{assert.ok(elements[id],'Element #'+id+' must exist');return elements[id];};
  doc.createElement=()=>new Element();
  doc.querySelectorAll=q=>{
    if(q==='nav button')return tabs;
    if(q==='[data-pick]')return picks;
    if(q==='.cue')return elements.lyrics.children;
    if(q==='.track[aria-current="true"] .trackMark')return [];
    throw new Error(q);
  };
  win.scrollTo=()=>{};
  const location={get hash(){return hash;},set hash(v){hash='#'+v;win.emit('hashchange');}};
  const env={
    document:doc,window:win,location,crypto:webcrypto,Blob,
    URL:{createObjectURL:b=>{urls.push(b);return 'blob:local';},revokeObjectURL(){}},
    localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
    Option:class{constructor(text,value){Object.assign(this,{text,value});}},
    requestAnimationFrame:()=>1,cancelAnimationFrame(){},
    setTimeout:fn=>{timers.set(++timer,fn);return timer;},clearTimeout:id=>timers.delete(id),
  };
  runInNewContext(code,env);
  return {...elements,tabs,picks,urls,storage,timers,doc,
    step(){const [k,f]=timers.entries().next().value;timers.delete(k);f();}};
}

test('start, seek by line, pause, loop, step, and stop on help',()=>{
  const u=page({hash:'#unknown'});
  assert.equal(u.title.textContent,'第一段');
  u.lyrics.children[1].click();
  assert.equal(u.sound.currentTime,1);
  assert.equal(u.lyrics.children[1].attrs['aria-current'],'true');
  assert.equal(u.indicator.textContent,'播放中');
  u.toggle.click();
  assert.equal(u.indicator.textContent,'已暂停');
  u.loop.click();
  assert.equal(u.sound.loop,true);
  u.next.click();
  assert.equal(u.title.textContent,'第二段');
  u.help.click();
  assert.ok(u.about.open&&u.sound.paused);
  u.close.click();
  assert.equal(u.about.open,false);
});

test('versions, continuous comparisons, corpus and speaker changes, search',()=>{
  const u=page();
  u.gotoCompare.click();
  assert.equal(u.sound.src,'one-Connected');
  assert.equal(u.choices.children.length,4);
  u.sequence.click();
  u.sound.finish(); u.step();
  assert.equal(u.sound.src,'one-Natural');
  u.sound.finish(); u.step();
  assert.equal(u.sound.src,'one-F5_Direct');
  u.sound.finish();
  u.choices.children[3].click();
  assert.equal(u.timers.size,0);
  assert.equal(u.sound.src,'one-Clear');
  u.filter.value='小雨';u.filter.emit('input');
  assert.equal(u.tracks.children.length,1);
  u.next.click();
  assert.equal(u.sound.src,'two-Clear');
  u.voice.select('studio');
  assert.equal(u.choices.children.length,7);
  assert.equal(u.sound.src,'two-Casual');
  u.corpus.select('scenes');
  assert.equal(u.filter.value,'');
  u.voice.select('welt');
  assert.equal(u.choices.children.length,3);
  assert.equal(u.sound.src,'three-Connected');
});

test('blind trials hide visual clues, require both endings, lock results, and export actual choices',async()=>{
  const u=page({hash:'#blind'});
  assert.equal(u.blindCount.textContent,'2 组');
  assert.equal(u.download.style.visibility,'hidden');
  assert.equal(u.player.classList.contains('concealed'),true);
  assert.equal(u.duration.textContent,'–:––');
  assert.ok(u.loop.disabled&&u.seek.disabled&&u.export.disabled);
  const first=u.sound.src;
  u.ab.children[0].click();u.sound.finish();
  u.picks[0].click();
  assert.equal(u.totals.textContent,'0 票');
  u.ab.children[1].click();
  const second=u.sound.src;
  assert.notEqual(first,second);
  assert.equal(first.split('-')[0],second.split('-')[0]);
  u.sound.finish();
  assert.equal(u.voteTip.textContent,'可以投票了');
  u.picks[0].click();
  assert.equal(u.player.classList.contains('concealed'),false);
  assert.equal(u.duration.textContent,'0:02');
  assert.equal(u.seek.disabled,false);
  assert.equal(u.totals.textContent,'1 票');
  u.picks[2].click();
  assert.equal(u.voteTip.textContent,'已选 A');
  u.advance.click();u.reveal.click();
  assert.equal(u.voteTip.textContent,'已揭晓，未计票');
  assert.equal(u.totals.textContent,'1 票');
  u.export.click();
  const log=JSON.parse(await u.urls[0].text());
  assert.equal(log.count,1);
  assert.equal(log.groups,2);
  assert.equal(log.votes[0].sha256_A,'hash-'+first);
  assert.equal(log.votes[0].sha256_B,'hash-'+second);
  assert.equal(log.votes[0].preference,log.votes[0].A);
  assert.equal(log.votes[1].preference,'skip');
  const reopened=page({hash:'#blind',storage:u.storage});
  reopened.prev.click();
  assert.equal(reopened.voteTip.textContent,'已选 A');
  assert.equal(reopened.sound.src,first);
  reopened.duel.select('studio');
  assert.equal(reopened.blindCount.textContent,'3 组');
  assert.equal(reopened.totals.textContent,'0 票');
  assert.equal(reopened.picks[0].disabled,true);
});

test('malformed or unavailable local storage must not break the listener',()=>{
  const storage=new Map();
  page({storage});
  const [key]=storage.keys();
  const o=JSON.parse(storage.get(key));
  o.f5.votes={'0.00':'A'};
  storage.set(key,JSON.stringify(o));
  const u=page({hash:'#blind',storage});
  assert.equal(u.totals.textContent,'0 票');
  const v=page({hash:'#blind',storage:{get(){throw new Error('private');}}});
  assert.match(v.storageNote.textContent,/关闭后/);
  v.reveal.click();
  assert.equal(v.export.disabled,false);
});

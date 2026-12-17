'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const data = JSON.parse($('data').textContent);
  const labels = {
    single_same:'同音', first_same:'首读相同', alternative_same:'另有同音', tone_differs:'声调不同',
    other_substitution:'音节不同', insertion:'多字', deletion:'漏字', unlisted:'数字或缺字',
  };
  function shade(kind){
    if(kind==='single_same'||kind==='first_same')return 'same';
    if(kind==='alternative_same'||kind==='tone_differs')return 'maybe';
    return '';
  }
  function select(id,options){
    $(id).replaceChildren(...options.map(([key,label])=>new Option(label,key)));
  }
  function tag(name,text='',cls=''){
    const node=document.createElement(name);
    node.textContent=text;
    node.className=cls;
    return node;
  }
  function graphemes(record){
    const row=tag('div','','reading');
    const changes=new Map(record.changes.filter(e=>e[1]).map(e=>[e[1],e[2]]));
    for(const [index,char] of Array.from(record.normalized).entries()){
      const k=changes.get(index+1);
      row.append(k?tag('mark',char,shade(k)):document.createTextNode(char));
    }
    return row;
  }
  let recordings=[], results=[], index=0;
  function stop(){for(const audio of recordings)audio.pause();}
  function card(name,record){
    const article=tag('article');
    const audio=tag('audio');
    audio.setAttribute('aria-label',data.labels[name]);
    audio.controls=true;
    audio.preload='metadata';
    audio.src=record.file;
    recordings.push(audio);
    audio.addEventListener('play',()=>recordings.forEach(other=>{if(audio!==other)other.pause();}));
    const chips=tag('div','','chips');
    for(const [i,j,k] of record.changes){
      const before=i?Array.from(record.target)[i-1]:'∅';
      const after=j?Array.from(record.normalized)[j-1]:'∅';
      chips.append(tag('span',before+' → '+after+'　'+labels[k],'pill '+shade(k)));
    }
    article.append(tag('h3',data.labels[name]),audio,tag('p','转写差异 '+record.edits+' 处　·　目标 '+record.n+' 字'),
      graphemes(record),chips,tag('p','原始转写　'+record.prediction,'raw'));
    return article;
  }
  const pair=()=>data.pairs[+$('vers').value];
  function draw(){
    stop();
    recordings=[];
    $('cards').replaceChildren();
    $('empty').hidden=!!results.length;
    $('sheet').hidden=!results.length;
    $('prev').disabled=$('next').disabled=results.length<2;
    $('jump').disabled=!results.length;
    if(!results.length)return;
    const item=results[index];
    $('jump').value=String(index);
    $('text').textContent=item.text;
    $('where').textContent=[data.titles[item.corpus],item.speaker==='studio'?'原生朗读':item.speaker,item.uid].join('　·　');
    $('count').textContent='第 '+(index+1)+' / '+results.length+' 句';
    $('cards').replaceChildren(...pair().map(name=>card(name,item.samples[name])));
  }
  function filter(){
    const mode=$('mode').value;
    const needle=$('search').value.trim().toLowerCase();
    let counts=[0,0], chars=0;
    results=data.cases.filter(row=>{
      if($('sp').value&&$('sp').value!==row.speaker)return false;
      if($('set').value&&$('set').value!==row.corpus)return false;
      const [a,b]=pair().map(k=>row.samples[k]);
      if(!a||!b)return false;
      if(![row.uid,row.text,a.prediction,b.prediction].join(' ').toLowerCase().includes(needle))return false;
      const edits=[...a.changes,...b.changes];
      const ok = {
        any:edits.length>0, worse:a.edits>b.edits, better:a.edits<b.edits,
        changed:a.edits!==b.edits, all:true,
        phonetic:edits.some(e=>e[2]==='other_substitution'||e[2]==='deletion'||e[2]==='insertion'),
        same:edits.some(e=>shade(e[2])==='same'),
      };
      if(!ok[mode])return false;
      chars+=a.n;counts[0]+=a.edits;counts[1]+=b.edits;
      return true;
    });
    index=0;
    select('jump',results.map((row,i)=>[String(i), (i+1)+'　'+row.text]));
    $('summary').textContent='当前筛选共 '+chars+' 字　'+pair().map((k,i)=>data.labels[k]+' '+counts[i]+' 处').join('　·　');
    draw();
  }
  function options(){
    const rows=data.cases.filter(row=>pair().every(k=>row.samples[k]));
    const speakers=new Set(rows.map(r=>r.speaker));
    const sets=new Set(rows.map(r=>r.corpus));
    select('sp',[['','全部声音'],...Array.from(speakers,k=>[k,k==='studio'?'原生朗读':k])]);
    select('set',[['','全部句子'],...Array.from(sets,k=>[k,data.titles[k]])]);
    filter();
  }
  function move(d){
    if(!results.length)return;
    index=(index+d+results.length)%results.length;
    draw();
  }
  select('vers',data.pairs.map((p,i)=>[String(i),p.map(k=>data.labels[k]).join('　/　')]));
  $('vers').onchange=options;
  for(const id of ['sp','set','mode'])$(id).onchange=filter;
  $('search').oninput=filter;
  $('jump').onchange=()=>{index=+$('jump').value;draw();};
  $('prev').onclick=()=>move(-1);
  $('next').onclick=()=>move(1);
  document.addEventListener('keydown',e=>{
    if(!recordings.length||e.altKey||e.ctrlKey||e.metaKey||e.target.closest('audio,select,input,textarea'))return;
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();move(e.key==='ArrowRight'?1:-1);}
    if(e.key==='1'||e.key==='2'){
      const track=recordings[Number(e.key)-1];track.currentTime=0;
      track.play().catch(()=>{if(track.error)$('summary').textContent='请检查本地 takes 文件夹是否完整。';});
    }
  });
  options();
})();

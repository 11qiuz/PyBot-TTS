"""Build the self-contained Mandarin and English timbre comparisons from verified WAVs."""
import base64
from html import escape
import json

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import REPO, SAMPLES, active_rms, wav_bytes


PAGE = REPO / "docs" / "timbre-coupling-listen.html"
FRESH = SAMPLES / "arctic_fresh_texts"
EXEMPLAR = SAMPLES / "timbre_coupling_exemplar"
MATCHED = SAMPLES / "timbre_coupling_matched"
ZH = SAMPLES / "timbre_coupling_zh"
READERS = ("bdl", "rms")

HTML = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>同一句，换一个人的音色 · PyBotTTS</title>
<style>
:root{color-scheme:light;--ink:#20312c;--muted:#4b6057;--line:#c3cfc5;--paper:#fafaf5;--green:#1b5247}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.65 "Source Sans 3","Microsoft YaHei",sans-serif}
main{max-width:850px;margin:auto;padding:clamp(22px,5vw,52px) 20px}h1,h2,p{margin:0}h1{font-size:clamp(27px,4vw,40px);line-height:1.25}
h2,summary{font-size:1.12rem;font-weight:700}main>p,section>p,details>p{color:var(--muted);margin:.4rem 0 .9rem}
section,details{margin:1.5rem 0;padding:1.1rem 1.25rem;background:#fff;border:1px solid var(--line);border-radius:12px}
blockquote{font:1.23rem/1.5 "Spectral",Georgia,serif;margin:.5rem 0 1rem}.refs{display:grid;grid-template-columns:1fr 1fr;gap:12px}
label{display:block;font-weight:650}audio{display:block;width:100%;height:37px;margin-top:4px}
.matrix{display:grid;grid-template-columns:minmax(110px,1.3fr) 1fr 1fr;gap:6px;align-items:center;max-width:570px}
.matrix>span{font-size:.9rem;color:var(--muted)}button{font:inherit;background:white;color:var(--green);border:1px solid var(--line);border-radius:6px;cursor:pointer;padding:.3rem .8rem}
.matrix button[aria-pressed=true],.play{color:white;background:var(--green);border-color:var(--green)}
.controls{display:flex;align-items:center;gap:10px;margin:.85rem 0 .2rem;flex-wrap:wrap}.controls input[type=range]{width:min(32vw,230px);accent-color:var(--green)}
output{font:14px/1.35 "IBM Plex Mono",monospace;white-space:nowrap}summary{cursor:pointer}details>p{margin-top:.8rem}
button:focus-visible,summary:focus-visible,input:focus-visible{outline:3px solid #b16613;outline-offset:2px}.error{color:#ab321d}
@media(max-width:540px){.refs{grid-template-columns:1fr}.matrix{grid-template-columns:1fr .8fr .8fr}section,details{padding:.9rem}.controls label{font-size:.9rem}.controls{gap:7px}}
</style></head><body><main>
<h1>同一句，换一个人的音色</h1>
<p>先听每位读者的真人参考。合成对照播放时，可以在同一进度横向切换目标，听声音更像谁。</p>
<section data-group="zh"><h2>中文 · 起始音色与目标音色</h2><div class="refs">__ZH_REFS__</div>
<blockquote>咦，我隐身了怎么还能看见我？</blockquote><p>整句话沿用同一套读法和发声控制。只有其中八个韵母的有声部分参与谱形替换，可以留意开头的“咦”和两处“我”。横向切换五句真人录音建立的目标档案，纵向切换进入适配器前的韵母谱形。</p>
<div class="matrix" aria-label="起始音色和目标音色"><strong>起始谱形</strong><strong>目标 BZNSYP</strong><strong>目标 SSB0502</strong>
<span>BZNSYP 原生底座</span><button data-track="stage7_BZNSYP" aria-label="原生底座，目标 BZNSYP" aria-pressed="true">BZNSYP</button><button data-track="stage7_SSB0502" aria-label="原生底座，目标 SSB0502" aria-pressed="false">SSB0502</button>
<span>SSB0502 韵母谱形</span><button data-track="SSB0502_BZNSYP" aria-label="SSB0502 韵母谱形，目标 BZNSYP" aria-pressed="false">BZNSYP</button><button data-track="SSB0502_SSB0502" aria-label="SSB0502 韵母谱形，目标 SSB0502" aria-pressed="false">SSB0502</button></div>
__TRANSPORT__</section>
<section><h2>英语 · 两位读者的真人参考</h2><blockquote lang="en">__REF_TEXT__</blockquote><div class="refs">__REFS__</div></section>
<section data-group="en"><h2>英语 · 元音里的个人音色</h2><blockquote lang="en">__TEST_TEXT__</blockquote>
<p>四段都用两位读者共同的合成时长、音高和激励。新方法为每个元音选取本人建档时的一次发音，把它相对同类样本平均值的连续谱形变化加回现有版。可以上下切换，听哪个版本更像上方真人在说一句新话。新方法的听感仍待判断。</p>
<div class="matrix" aria-label="合成方法和目标读者"><strong>合成方法</strong><strong>目标 BDL</strong><strong>目标 RMS</strong>
<span>现有校正</span><button data-track="release_bdl" aria-label="现有校正，BDL" aria-pressed="true">BDL</button><button data-track="release_rms" aria-label="现有校正，RMS" aria-pressed="false">RMS</button>
<span>加回本人元音变化</span><button data-track="exemplar_bdl" aria-label="加回本人元音变化，BDL" aria-pressed="false">BDL</button><button data-track="exemplar_rms" aria-label="加回本人元音变化，RMS" aria-pressed="false">RMS</button></div>
__TRANSPORT__</section>
<details><summary>另一句英语 · 固定目标 BDL，换基础声库</summary><blockquote lang="en">__BASE_TEXT__</blockquote>
<p>BDL 和 RMS 分别朗读同样的 199 句。取两人对应的 6,165 个音素位置，用同一套算法各建一个基础声库。下面两段都用 BDL 的目标档案、原发布版的校正参数和同一套 BDL 发声控制，仅更换生成初始谱形的基础声库。</p><div class="refs">__BASES__</div></details>
</main><script id="tracks" type="application/json">__TRACKS__</script><script>
const tracks = JSON.parse(document.querySelector('#tracks').textContent);
const players = [...document.querySelectorAll('audio')], controllers=[];
let ctx;
function pcmBuffer(encoded, samples){
 const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0)), view=new DataView(bytes.buffer);
 if(bytes.length!==44+2*samples||view.getUint32(24,true)!==24000||view.getUint16(22,true)!==1||view.getUint16(34,true)!==16)throw Error('Invalid embedded WAV');
 const buffer=ctx.createBuffer(1,samples,24000), out=buffer.getChannelData(0);
 for(let j=0;j<samples;j++)out[j]=view.getInt16(44+2*j,true)/32768;
 return buffer;
}
function setup(card) {
const q=s=>card.querySelector(s), buttons=[...card.querySelectorAll('[data-track]')], group=tracks[card.dataset.group];
const play=q('.play'), seek=q('.seek'), loop=q('.loop'), clock=q('output');
let decoded, sources=[], gains=[], selected=0, origin=0, offset=0, playing=false, ticket=0;
const duration=group.samples/24000;seek.max=duration;
function now(){if(!playing)return offset;const t=Math.max(0,ctx.currentTime-origin);return loop.checked?t%duration:Math.min(t,duration);}
function paint(){const t=now();seek.value=t;clock.value=t.toFixed(2)+' / '+duration.toFixed(2)+' 秒';play.textContent=playing?'暂停':'播放';}
function stop(){++ticket;offset=now();playing=false;for(const s of sources){s.onended=null;s.stop();s.disconnect();}for(const g of gains){g.disconnect();}sources=[];gains=[];paint();}
function start(at){if(at>=duration-.002)at=0;const when=ctx.currentTime+.012;
 for(let i=0;i<buttons.length;i++){const s=ctx.createBufferSource(),g=ctx.createGain();s.buffer=decoded[i];s.loop=loop.checked;s.loopEnd=duration;g.gain.value=Number(i===selected);s.connect(g).connect(ctx.destination);s.start(when,at);sources.push(s);gains.push(g);}
 origin=when-at;offset=at;playing=true;sources[0].onended=()=>{if(playing&&!loop.checked){stop();offset=0;paint();}};paint();}
function seekTo(t){const resume=playing;stop();offset=t;if(resume)start(t);else paint();}
buttons.forEach((b,i)=>b.onclick=()=>{selected=i;buttons.forEach((x,k)=>x.setAttribute('aria-pressed',String(k===i)));
 if(playing){const t=ctx.currentTime;gains.forEach((g,k)=>{const v=g.gain;if(v.cancelAndHoldAtTime)v.cancelAndHoldAtTime(t);else{const startValue=v.value;v.cancelScheduledValues(t);v.setValueAtTime(startValue,t);}v.linearRampToValueAtTime(Number(k===i),t+.008);});}});
seek.oninput=()=>seekTo(Number(seek.value));loop.onchange=()=>{if(playing)seekTo(Math.max(0,ctx.currentTime-origin)%duration);};
play.onclick=async()=>{if(playing||play.textContent==='加载中'){stop();return;}const id=++ticket;controllers.forEach(c=>{if(c.stop!==stop)c.stop();});players.forEach(p=>p.pause());play.textContent='加载中';
 try{ctx??=new AudioContext({sampleRate:24000});await ctx.resume();if(!decoded)decoded=buttons.map(b=>pcmBuffer(group.wav[b.dataset.track],group.samples));
 if(id===ticket)start(offset);}catch(e){if(id===ticket){stop();q('.error').textContent='无法播放音频。请用最新版浏览器打开此文件。';}}};
paint();controllers.push({stop,tick:()=>{if(playing)paint();}});}
document.querySelectorAll('[data-group]').forEach(setup);
players.forEach(p=>p.addEventListener('play',()=>{controllers.forEach(c=>c.stop());players.forEach(q=>{if(q!==p)q.pause();});}));
function tick(){controllers.forEach(c=>c.tick());requestAnimationFrame(tick);}requestAnimationFrame(tick);
</script></body></html>
"""


def native_player(label, encoded):
    return f'<label>{escape(label)}<audio controls preload="none" aria-label="{escape(label)}" src="data:audio/wav;base64,{encoded}"></audio></label>'


def build():
    frozen = json.loads((FRESH / "frozen_texts.json").read_text("utf8"))["rows"]
    base_example, reference = frozen[0], frozen[1]
    example = json.loads((EXEMPLAR / "protocol.json").read_text("utf8"))["rows"][0]
    sid, ref_id = example["sentence"], reference["sentence"]
    base_sid = base_example["sentence"]
    assert sid == "b0302" and base_sid == "b0312" and ref_id not in (sid,base_sid)
    assert len({r["text"] for r in (example,reference,base_example)}) == 3
    sources = {f"{mode}_{sp}": EXEMPLAR / f"{sid}_{sp}_{mode}.wav"
               for mode in ("release", "exemplar") for sp in READERS}
    sources.update({f"ref_{sp}": FRESH / "recordings" / f"{sp}_{ref_id}.wav" for sp in READERS})
    sources.update({f"bank_{source}": MATCHED / f"{base_sid}_out_{source}_bdl.wav" for source in READERS})
    en_cells = [f"{mode}_{sp}" for mode in ("release", "exemplar") for sp in READERS]
    zh_cells = [f"{src}_{sp}" for src in ("stage7", "SSB0502") for sp in ("BZNSYP", "SSB0502")]
    sources.update({f"{src}_{sp}": ZH / f"004343_{src}_to_{sp}.wav"
                    for src in ("stage7", "SSB0502") for sp in ("BZNSYP", "SSB0502")})
    zh_references = {
        "BZNSYP": ("008272", "社区老居民敲锣打鼓，业主代表拿到钥匙后，笑得合不拢嘴。"),
        "SSB0502": ("SSB05020394", "搜狐娱乐讯七月二十日。"),
    }
    sources.update({f"zh_ref_{sp}":ZH / f"reference_{sp}_{uid}.wav" for sp,(uid,_) in zh_references.items()})
    waves = {}
    for name, path in sources.items():
        signal = data.read_wav_24k(path).astype(float)
        if name.startswith("ref_"):
            signal = data.active_region(signal)
        assert len(signal) > 4800 and np.isfinite(signal).all()
        waves[name] = signal / active_rms(signal)
    level = min(10 ** (-21/20), .88 / max(np.max(abs(w)) for w in waves.values()))
    encoded = {}
    for key, w in waves.items():
        pcm = np.rint(w*level*32767).astype("<i2")
        assert abs(20*np.log10(active_rms(pcm.astype(float)/32767)/level)) < .03
        encoded[key] = base64.b64encode(wav_bytes(pcm)).decode("ascii")
    assert len(set(encoded.values())) == len(encoded)
    page = HTML.replace("__REF_TEXT__", escape(reference["text"])).replace("__TEST_TEXT__", escape(example["text"]))
    page = page.replace("__BASE_TEXT__", escape(base_example["text"]))
    zh_players = [f'<div>{native_player(f"{sp} · 异句真人", encoded[f"zh_ref_{sp}"])}<small>{escape(line)}</small></div>'
                  for sp, (_, line) in zh_references.items()]
    page = page.replace("__ZH_REFS__", "".join(zh_players))
    page = page.replace("__REFS__", "".join(native_player(sp.upper(), encoded[f"ref_{sp}"]) for sp in READERS))
    page = page.replace("__BASES__", "".join(native_player(f"{source.upper()} 底库 · 目标 BDL", encoded[f"bank_{source}"])
                                            for source in READERS))
    blocks = {}
    for language, candidates in [("zh",zh_cells),("en",en_cells)]:
        lengths = {len(waves[k]) for k in candidates}
        assert len(lengths) == 1
        blocks[language] = {"samples":lengths.pop(), "wav":{k:encoded[k] for k in candidates}}
    transport = '''<div class="controls"><button class="play">播放</button><input class="seek" type="range" min="0" value="0" step=".005" aria-label="合成播放位置"><output></output><label><input class="loop" type="checkbox"> 循环</label></div><p class="error" role="status"></p>'''
    page = page.replace("__TRANSPORT__", transport).replace("__TRACKS__", json.dumps(blocks))
    PAGE.write_text(page, encoding="utf8")
    print(f"{PAGE.name}: {len(encoded)} tracks, active level {20*np.log10(level):.2f} dBFS")


if __name__ == "__main__":
    build()

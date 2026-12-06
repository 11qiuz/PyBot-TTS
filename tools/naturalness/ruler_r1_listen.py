"""Build the RULER-R1 blind A/B listening page and import its exported answers.

The page contains only opaque audio ids.  The mapping from ids to stimuli lives in
``listen_spec.json`` next to the results, so labels never reach the browser.
"""

from __future__ import annotations

import base64
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .m15_lj_data import read_json, words, write_json
from .ruler_r1_data import OUT, dumps, file_sha, load_stimuli, resolve

SEED = 20261206
N_REPEATS = 6
# (study, arm, count) used for the historical baseline-versus-candidate pairs.
HISTORY_PAIRS = (
    ("m15_lj_prosody/heldout", "joint", 2),
    ("m16_vowel_spectrum", "direct", 2),
    ("m16_vowel_spectrum/detail_followup", "retain_detail", 1),
    ("m17_vowel_trajectory", "centered", 2),
    ("m17_vowel_trajectory", "average", 1),
    ("m17_vowel_trajectory/unvoiced_energy", "context_level", 1),
    ("m18_unvoiced_events", "event", 1),
)


def build_pairs(manifest, seed=SEED):
    """Return the frozen list of 40 pairs plus 6 swapped repeats, in presentation order."""
    rng = np.random.default_rng(seed)
    by_key = {s["key"]: s for s in manifest["stimuli"]}
    cases = [c["id"] for c in manifest["chosen"]]
    if len(cases) != 20:
        raise ValueError("RULER-R1 expects 20 ladder sentences")
    order = [cases[i] for i in rng.permutation(len(cases))]
    pairs = []

    def pair(group, a, b, expect=None):
        for key in (a, b):
            if key not in by_key:
                raise KeyError(key)
        pairs.append({"group": group, "a": a, "b": b, "expect": expect})

    for i, uid in enumerate(order[:12]):
        k = i % 3
        hi, lo = f"ladder/{uid}/ladder_{k}", f"ladder/{uid}/ladder_{k + 1}"
        pair("ladder_adjacent", hi, lo, hi)
    for uid in order[12:16]:
        pair("ladder_ends", f"ladder/{uid}/ladder_0", f"ladder/{uid}/ladder_3", f"ladder/{uid}/ladder_0")
    for uid in order[16:20]:
        pair("human_vs_c0", f"ladder/{uid}/human", f"ladder/{uid}/ladder_0", f"ladder/{uid}/human")

    reread = defaultdict(list)
    for s in manifest["stimuli"]:
        if s["group"] == "reread" and s["condition"] == "base":
            reread[words(s["text"])].append(s["case"])
    texts = sorted(reread)
    texts = [texts[i] for i in rng.permutation(len(texts))]
    if len(texts) < 10:
        raise ValueError("RULER-R1 expects ten re-read texts")
    for text in texts[:6]:
        uid = sorted(reread[text])[int(rng.integers(len(reread[text])))]
        pair("reread_vs_base", f"reread/{uid}/other_human", f"reread/{uid}/base", f"reread/{uid}/other_human")
    for text in texts[6:10]:
        uid = sorted(reread[text])[int(rng.integers(len(reread[text])))]
        pair("human_vs_human", f"reread/{uid}/human", f"reread/{uid}/other_human")

    for study, arm, count in HISTORY_PAIRS:
        available = sorted({s["case"] for s in manifest["stimuli"] if s.get("study") == study and s["condition"] == arm})
        picks = rng.choice(len(available), size=count, replace=False)
        for j in sorted(picks):
            uid = available[j]
            pair("history", f"history:{study}/{uid}/baseline", f"history:{study}/{uid}/{arm}")

    if len(pairs) != 40:
        raise ValueError(f"Expected 40 pairs, built {len(pairs)}")
    for i, p in enumerate(pairs):
        p["id"] = f"p{i:02d}"
        p["left_is_a"] = bool(rng.integers(2))
    main = [pairs[i] for i in rng.permutation(len(pairs))]
    repeats = []
    for i, src in enumerate(rng.choice(len(pairs), size=N_REPEATS, replace=False)):
        p = dict(pairs[src])
        p["id"] = f"r{i}"
        p["repeat_of"] = pairs[src]["id"]
        p["left_is_a"] = not pairs[src]["left_is_a"]
        repeats.append(p)
    # Repeats are interleaved into the second half so they are not heard back to back.
    half = len(main) // 2
    tail = main[half:]
    for p in repeats:
        tail.insert(int(rng.integers(len(tail) + 1)), p)
    return main[:half] + tail


def spec(out=OUT):
    manifest = load_stimuli(out)
    pairs = build_pairs(manifest)
    keys = sorted({k for p in pairs for k in (p["a"], p["b"])})
    rng = np.random.default_rng(SEED + 1)
    audio_ids = {k: f"a{i:03d}" for i, k in zip(rng.permutation(len(keys)), keys)}
    by_key = {s["key"]: s for s in manifest["stimuli"]}
    presented = []
    for p in pairs:
        left, right = (p["a"], p["b"]) if p["left_is_a"] else (p["b"], p["a"])
        presented.append({**p, "left": left, "right": right,
                          "left_audio": audio_ids[left], "right_audio": audio_ids[right]})
    payload = {"schema": "ruler-r1-listen-v1", "seed": SEED, "stimuli_sha256": file_sha(out / "stimuli.json"),
               "pairs": presented, "audio": {aid: by_key[k]["path"] for k, aid in audio_ids.items()}}
    payload["fingerprint"] = file_fingerprint(payload)
    return payload


def file_fingerprint(payload):
    from hashlib import sha256
    core = {k: payload[k] for k in ("seed", "stimuli_sha256", "pairs", "audio")}
    return sha256(dumps(core).encode("utf-8")).hexdigest()[:16]


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>PyBotTTS RULER-R1 盲听</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:760px;margin:2em auto;padding:0 1em;color:#222}
h1{font-size:1.3em}.card{border:1px solid #ccc;border-radius:10px;padding:1.2em;margin:1em 0}
.row{display:flex;gap:1em;margin:1em 0}.row>div{flex:1;text-align:center}
button{font-size:1.05em;padding:.6em 1.2em;border-radius:8px;border:1px solid #888;background:#f6f6f6;cursor:pointer}
button.choice{width:100%;padding:1em}button:disabled{opacity:.45;cursor:not-allowed}
.played{background:#e6f4ea}.muted{color:#777;font-size:.92em}#bar{height:8px;background:#eee;border-radius:4px}
#fill{height:8px;background:#4a8;border-radius:4px;width:0}
</style></head><body>
<h1>PyBotTTS RULER-R1 盲听（__N__ 对）</h1>
<p>每题两段录音，内容相同。请回答：<b>哪一段更像真人在自然地说话？</b>两段都要听过才能选。
可以反复听。没把握时凭第一感觉选，不要求有把握。进度自动保存在本浏览器，刷新不丢。</p>
<p class="muted">快捷键：1 / 2 播放左 / 右，← / → 选择左 / 右。</p>
<div id="bar"><div id="fill"></div></div>
<div class="card" id="task">
 <div id="title"></div>
 <div class="row"><div><button id="pl">▶ 播放 左</button></div><div><button id="pr">▶ 播放 右</button></div></div>
 <div class="row"><div><button class="choice" id="cl" disabled>左边更自然</button></div>
 <div><button class="choice" id="cr" disabled>右边更自然</button></div></div>
 <div class="muted"><button id="back">上一题</button></div>
</div>
<div class="card" id="done" style="display:none">
 <p>全部完成，谢谢！请点下面按钮导出答案文件，放到 <code>D:\\ZaWu\\PyBotTTS\\Downloads\\</code>。</p>
 <button id="export">导出答案 JSON</button> <button id="review">返回检查</button>
</div>
<audio id="player"></audio>
<script>
const FP="__FP__", PAIRS=__PAIRS__, AUDIO=__AUDIO__;
const store="ruler-r1-"+FP;
let st=JSON.parse(localStorage.getItem(store)||"null")||{i:0,answers:{},started:new Date().toISOString()};
let played={l:0,r:0}, shownAt=0;
const $=id=>document.getElementById(id), player=$("player");
function save(){localStorage.setItem(store,JSON.stringify(st));}
function play(side){const p=PAIRS[st.i];player.src=AUDIO[side==="l"?p[1]:p[2]];player.play();
 played[side]++;$(side==="l"?"pl":"pr").classList.add("played");
 $("cl").disabled=$("cr").disabled=!(played.l&&played.r);}
function show(){
 $("fill").style.width=(100*Object.keys(st.answers).length/PAIRS.length)+"%";
 if(st.i>=PAIRS.length){$("task").style.display="none";$("done").style.display="";return;}
 $("task").style.display="";$("done").style.display="none";
 played={l:0,r:0};shownAt=performance.now();
 $("pl").classList.remove("played");$("pr").classList.remove("played");
 $("cl").disabled=$("cr").disabled=true;player.pause();
 $("title").textContent="第 "+(st.i+1)+" / "+PAIRS.length+" 题";}
function choose(side){if($("cl").disabled)return;const p=PAIRS[st.i];
 st.answers[p[0]]={choice:side==="l"?"left":"right",plays_left:played.l,plays_right:played.r,
   ms:Math.round(performance.now()-shownAt),at:new Date().toISOString()};
 st.i++;save();show();}
$("pl").onclick=()=>play("l");$("pr").onclick=()=>play("r");
$("cl").onclick=()=>choose("l");$("cr").onclick=()=>choose("r");
$("back").onclick=()=>{if(st.i>0){st.i--;save();show();}};
$("review").onclick=()=>{st.i=0;save();show();};
document.onkeydown=e=>{if(e.key==="1")play("l");else if(e.key==="2")play("r");
 else if(e.key==="ArrowLeft")choose("l");else if(e.key==="ArrowRight")choose("r");};
$("export").onclick=()=>{const out={schema:"ruler-r1-answers-v1",fingerprint:FP,started:st.started,
  finished:new Date().toISOString(),user_agent:navigator.userAgent,answers:st.answers};
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
 a.download="ruler_r1_answers.json";a.click();};
show();
</script></body></html>
"""


def page(out, html_path):
    payload = spec(out)
    write_json(out / "listen_spec.json", payload)
    audio = {aid: "data:audio/wav;base64," + base64.b64encode(resolve(path).read_bytes()).decode("ascii")
             for aid, path in payload["audio"].items()}
    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (PAGE.replace("__N__", str(len(pairs))).replace("__FP__", payload["fingerprint"])
            .replace("__PAIRS__", json.dumps(pairs)).replace("__AUDIO__", json.dumps(audio)))
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    print(f"Wrote {html_path} ({html_path.stat().st_size / 1e6:.1f} MB, {len(pairs)} pairs, "
          f"{len(audio)} clips, fingerprint {payload['fingerprint']})", flush=True)


def import_answers(out, answers_path):
    payload = read_json(out / "listen_spec.json")
    if payload["fingerprint"] != file_fingerprint(payload) or payload["stimuli_sha256"] != file_sha(out / "stimuli.json"):
        raise ValueError("Listening spec no longer matches the frozen stimuli")
    answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    if answers.get("schema") != "ruler-r1-answers-v1" or answers.get("fingerprint") != payload["fingerprint"]:
        raise ValueError("Answer file belongs to a different listening page")
    rows = []
    for p in payload["pairs"]:
        a = answers["answers"].get(p["id"])
        if a is None:
            raise ValueError(f"Unanswered pair {p['id']}")
        preferred = p["left"] if a["choice"] == "left" else p["right"]
        rows.append({"id": p["id"], "group": p["group"], "a": p["a"], "b": p["b"], "expect": p["expect"],
                     "repeat_of": p.get("repeat_of"), "preferred": preferred,
                     "plays": a["plays_left"] + a["plays_right"], "ms": a["ms"]})
    result = {"schema": "ruler-r1-human-v1", "fingerprint": payload["fingerprint"],
              "answers_sha256": file_sha(answers_path), "started": answers["started"],
              "finished": answers["finished"], "imported": datetime.now(timezone.utc).isoformat(), "rows": rows}
    write_json(out / "human.json", result)
    print(f"Imported {len(rows)} answers", flush=True)
    return result

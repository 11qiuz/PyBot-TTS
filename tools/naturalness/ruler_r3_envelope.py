"""RULER-R3: 2x2 decomposition of full_envelope (spectral shape x frame energy) + voiced/unvoiced energy.

Commands:
    build                  render full_level, level_voiced, level_unvoiced for the 8 probe sentences
    utmos                  score the 24 new WAVs offline with UTMOS22 and merge with RULER-R2 modes
    listen --html PATH     build the 32-pair (28 main + 4 swapped repeats) blind A/B HTML page
    import ANSWERS.json    import exported ruler_r3_answers.json into human.json
    report                 summarize blind A/B wins, Wilson CIs, binomial p-values, and UTMOS22 deltas
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT

from .m15_lj_data import read_json, write_json
from .ruler_r1_data import SAMPLES, dumps, file_sha
from .ruler_r1_stats import wilson
from .ruler_r2_diag import _factor_cases, _factor_wav_path, one_sided_binomial_p

OUT = SAMPLES / "ruler_r3_envelope"
SEED = 202612063
CACHE = REPO_ROOT.parent / ".cache"

NEW_MODES = (("full_level", "level_all"), ("level_voiced", "level_voiced"), ("level_unvoiced", "level_unvoiced"))
R2_MODES = ("baseline", "clock", "full_shape", "full_envelope", "c0", "human")
ALL_MODES = ("human", "c0", "full_envelope", "full_level", "level_voiced", "baseline", "full_shape", "clock", "level_unvoiced")

CONTRASTS = (
    ("level_vs_clock", "full_level", "clock", 4),
    ("level_vs_shape", "full_level", "full_shape", 8),
    ("env_vs_level", "full_envelope", "full_level", 8),
    ("voiced_vs_unvoiced_level", "level_voiced", "level_unvoiced", 4),
    ("level_voiced_vs_clock", "level_voiced", "clock", 4),
)
REPEAT_GROUPS = ("level_vs_shape", "env_vs_level", "voiced_vs_unvoiced_level", "level_vs_clock")


def _new_wav_path(out: Path, uid: str, mode: str) -> Path:
    return out / "wavs" / uid / f"{mode}.wav"


def _wav_path(out: Path, uid: str, mode: str) -> Path:
    if mode in ("full_level", "level_voiced", "level_unvoiced"):
        return _new_wav_path(out, uid, mode)
    return _factor_wav_path(uid, mode)


def build(out: Path = OUT, log=print):
    """Render full_level, level_voiced, and level_unvoiced on the 8 reference-control sentences."""
    from .m14_probe import put_on_clock, seed_for
    from .m14_ruler import decode
    from .m15_lj import align, analyze, load_aligner, save_wave, speech_file
    from .m15_lj_model import base_control, render
    from .m17_level_control import level_variations

    short, long = _factor_cases()
    cases = short + long
    aligner = load_aligner()
    rows = []

    for uid in cases:
        text = next(
            r["text"] for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
            if r["id"] == uid
        )
        seed = seed_for(uid)
        phones, spans, base, subharm = base_control(text, seed)
        original = decode(speech_file(uid))
        ref = analyze(original)
        ref_spans = align(aligner, original, ref, phones)
        clock = put_on_clock(base, spans, ref, ref_spans)
        controls = level_variations(clock, ref, ref_spans)

        for req in ("clock", "full_shape", "full_envelope"):
            existing = _factor_wav_path(uid, req)
            if not existing.is_file():
                raise FileNotFoundError(f"Missing existing reference-control WAV: {existing}")

        shas = {}
        for out_name, ctrl_key in NEW_MODES:
            wave = render(controls[ctrl_key], seed, subharm)
            if len(wave) != len(original):
                raise ValueError(f"Length mismatch for {uid}/{out_name}: {len(wave)} != {len(original)}")
            dst = _new_wav_path(out, uid, out_name)
            save_wave(dst, wave)
            shas[out_name] = file_sha(dst)
        rows.append({"id": uid, "stratum": "short" if uid in short else "long", "n_samples": len(original), "wav_sha256": shas})
        log(f"Built {uid}: {len(original)} samples")

    payload = {
        "schema": "ruler-r3-built-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "cases": rows,
    }
    write_json(out / "built.json", payload)
    return payload


def run_utmos(out: Path = OUT, log=print):
    """Score the 24 new WAVs offline with UTMOS22 and merge with RULER-R2 factor scores."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    r2 = read_json(SAMPLES / "ruler_r2_diag/factor_utmos22.json")
    r2_by_id = {r["id"]: r["utmos22"] for r in r2["rows"]}
    short, long = _factor_cases()
    cases = short + long
    for uid in cases:
        if uid not in r2_by_id:
            raise KeyError(f"{uid} missing from ruler_r2_diag/factor_utmos22.json")

    judge = UTMOS22()
    rows = []
    for uid in cases:
        merged = {m: float(r2_by_id[uid][m]) for m in R2_MODES}
        for out_name, _ in NEW_MODES:
            wav = _new_wav_path(out, uid, out_name)
            if not wav.is_file():
                raise FileNotFoundError(f"Missing rendered R3 WAV: {wav}")
            val = float(judge(wav, {"ref": None, "group": "factor_r3"}))
            if not np.isfinite(val):
                raise ValueError(f"Non-finite UTMOS22 score for {uid}/{out_name}")
            merged[out_name] = val
        rows.append({"id": uid, "stratum": "short" if uid in short else "long", "utmos22": merged})
        log(
            f"UTMOS22 {uid}: clock={merged['clock']:.3f} unv={merged['level_unvoiced']:.3f} "
            f"voi={merged['level_voiced']:.3f} lvl={merged['full_level']:.3f} "
            f"shp={merged['full_shape']:.3f} env={merged['full_envelope']:.3f}"
        )

    clock_mean = float(np.mean([r["utmos22"]["clock"] for r in rows]))
    base_mean = float(np.mean([r["utmos22"]["baseline"] for r in rows]))
    c0_gap = float(np.mean([r["utmos22"]["c0"] for r in rows])) - clock_mean

    summary = []
    for mode in ALL_MODES:
        vals = [r["utmos22"][mode] for r in rows]
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        summary.append({
            "mode": mode,
            "mean": mean,
            "sd": sd,
            "delta_vs_clock": mean - clock_mean,
            "delta_vs_baseline": mean - base_mean,
            "pct_of_c0_minus_clock": (100.0 * (mean - clock_mean) / c0_gap) if c0_gap > 0 else None,
        })
    summary.sort(key=lambda s: s["mean"], reverse=True)

    payload = {
        "schema": "ruler-r3-utmos22-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "n_sentences": len(rows),
        "summary": summary,
        "rows": rows,
    }
    write_json(out / "utmos22.json", payload)

    lines = [
        "| Mode | UTMOS22 Mean (SD) | Δ vs Clock | Δ vs Baseline | % of C0–Clock Gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        pct = "—" if s["pct_of_c0_minus_clock"] is None else f"{s['pct_of_c0_minus_clock']:+.1f}%"
        lines.append(
            f"| {s['mode']} | {s['mean']:.3f} ({s['sd']:.3f}) | "
            f"{s['delta_vs_clock']:+.3f} | {s['delta_vs_baseline']:+.3f} | {pct} |"
        )
    table = "\n".join(lines)
    (out / "utmos22.md").write_text(table + "\n", encoding="utf-8")
    log("\n" + table)
    return payload


def build_pairs_from_cases(factor_short: list[str], factor_long: list[str], seed: int = SEED) -> tuple[list[dict], dict]:
    """Build 28 main pairs + 4 swapped repeats in the second half."""
    rng = np.random.default_rng(seed)
    if len(factor_short) != 4 or len(factor_long) != 4:
        raise ValueError("RULER-R3 expects 4 short and 4 long factor IDs")

    all_cases = factor_short + factor_long
    pairs = []
    for group, target_mode, base_mode, count in CONTRASTS:
        if count == 8:
            chosen = list(all_cases)
        elif count == 4:
            s_idx = sorted(int(i) for i in rng.choice(len(factor_short), size=2, replace=False))
            l_idx = sorted(int(i) for i in rng.choice(len(factor_long), size=2, replace=False))
            chosen = [factor_short[i] for i in s_idx] + [factor_long[i] for i in l_idx]
        else:
            raise ValueError(f"Unsupported contrast count: {count}")
        for uid in chosen:
            t_key, b_key = f"{uid}/{target_mode}", f"{uid}/{base_mode}"
            pairs.append({
                "group": group,
                "case": uid,
                "a": t_key,
                "b": b_key,
                "target": t_key,
                "target_mode": target_mode,
                "base_mode": base_mode,
                "stratum": "short" if uid in factor_short else "long",
            })

    if len(pairs) != 28:
        raise ValueError(f"Expected 28 main pairs, got {len(pairs)}")
    for i, p in enumerate(pairs):
        p["id"] = f"p{i:02d}"

    sides = np.array([True] * 14 + [False] * 14, dtype=bool)
    rng.shuffle(sides)
    for p, flag in zip(pairs, sides):
        p["left_is_a"] = bool(flag)

    main = [pairs[i] for i in rng.permutation(len(pairs))]

    repeats = []
    for i, group in enumerate(REPEAT_GROUPS):
        pool = [p for p in pairs if p["group"] == group]
        src = pool[int(rng.integers(len(pool)))]
        r = dict(src)
        r["id"] = f"r{i}"
        r["repeat_of"] = src["id"]
        r["left_is_a"] = not src["left_is_a"]
        repeats.append(r)

    half = len(main) // 2
    tail = main[half:]
    for r in repeats:
        tail.insert(int(rng.integers(len(tail) + 1)), r)
    presented = main[:half] + tail
    return presented, {"short": factor_short, "long": factor_long}


def spec(out: Path = OUT) -> dict:
    short, long = _factor_cases()
    pairs, meta = build_pairs_from_cases(short, long, seed=SEED)
    audio_paths = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in audio_paths:
                continue
            uid, mode = key.split("/", 1)
            wav = _wav_path(out, uid, mode)
            if not wav.is_file():
                raise FileNotFoundError(f"Missing audio for {key}: {wav}")
            audio_paths[key] = wav

    keys = sorted(audio_paths)
    rng = np.random.default_rng(SEED + 1)
    audio_ids = {k: f"a{i:03d}" for i, k in zip(rng.permutation(len(keys)), keys)}

    presented = []
    for p in pairs:
        left, right = (p["a"], p["b"]) if p["left_is_a"] else (p["b"], p["a"])
        presented.append({
            **p,
            "left": left,
            "right": right,
            "left_audio": audio_ids[left],
            "right_audio": audio_ids[right],
        })

    payload = {
        "schema": "ruler-r3-listen-v1",
        "seed": SEED,
        "meta": meta,
        "pairs": presented,
        "audio": {aid: audio_paths[k].relative_to(EXP_DIR).as_posix() for k, aid in audio_ids.items()},
    }
    payload["fingerprint"] = file_fingerprint(payload)
    return payload


def file_fingerprint(payload: dict) -> str:
    core = {k: payload[k] for k in ("seed", "meta", "pairs", "audio")}
    return sha256(dumps(core).encode("utf-8")).hexdigest()[:16]


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>PyBotTTS RULER-R3 包络拆解盲听</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:760px;margin:2em auto;padding:0 1em;color:#222}
h1{font-size:1.3em}.card{border:1px solid #ccc;border-radius:10px;padding:1.2em;margin:1em 0}
.row{display:flex;gap:1em;margin:1em 0}.row>div{flex:1;text-align:center}
button{font-size:1.05em;padding:.6em 1.2em;border-radius:8px;border:1px solid #888;background:#f6f6f6;cursor:pointer}
button.choice{width:100%;padding:1em}button:disabled{opacity:.45;cursor:not-allowed}
.played{background:#e6f4ea}.muted{color:#777;font-size:.92em}#bar{height:8px;background:#eee;border-radius:4px}
#fill{height:8px;background:#4a8;border-radius:4px;width:0}
</style></head><body>
<h1>PyBotTTS RULER-R3 包络拆解盲听（__N__ 对）</h1>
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
const store="ruler-r3-"+FP;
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
$("export").onclick=()=>{const out={schema:"ruler-r3-answers-v1",fingerprint:FP,started:st.started,
  finished:new Date().toISOString(),user_agent:navigator.userAgent,answers:st.answers};
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
 a.download="ruler_r3_answers.json";a.click();};
show();
</script></body></html>
"""


def page(out: Path, html_path: Path):
    payload = spec(out)
    write_json(out / "listen_spec.json", payload)
    audio = {
        aid: "data:audio/wav;base64," + base64.b64encode((EXP_DIR / rel).read_bytes()).decode("ascii")
        for aid, rel in payload["audio"].items()
    }
    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        PAGE.replace("__N__", str(len(pairs)))
        .replace("__FP__", payload["fingerprint"])
        .replace("__PAIRS__", json.dumps(pairs))
        .replace("__AUDIO__", json.dumps(audio))
    )
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    print(
        f"Wrote {html_path} ({html_path.stat().st_size / 1e6:.1f} MB, {len(pairs)} pairs, "
        f"{len(audio)} clips, fingerprint {payload['fingerprint']})",
        flush=True,
    )


def import_answers(out: Path, answers_path: Path):
    payload = read_json(out / "listen_spec.json")
    if payload["fingerprint"] != file_fingerprint(payload):
        raise ValueError("Listening spec fingerprint is invalid")
    answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    if answers.get("schema") != "ruler-r3-answers-v1" or answers.get("fingerprint") != payload["fingerprint"]:
        raise ValueError("Answer file belongs to a different listening page")
    rows = []
    for p in payload["pairs"]:
        a = answers["answers"].get(p["id"])
        if a is None:
            raise ValueError(f"Unanswered pair {p['id']}")
        preferred = p["left"] if a["choice"] == "left" else p["right"]
        rows.append({
            "id": p["id"],
            "group": p["group"],
            "case": p["case"],
            "a": p["a"],
            "b": p["b"],
            "target": p["target"],
            "target_mode": p["target_mode"],
            "base_mode": p["base_mode"],
            "repeat_of": p.get("repeat_of"),
            "preferred": preferred,
            "plays": a["plays_left"] + a["plays_right"],
            "ms": a["ms"],
        })
    result = {
        "schema": "ruler-r3-human-v1",
        "fingerprint": payload["fingerprint"],
        "answers_sha256": file_sha(answers_path),
        "started": answers["started"],
        "finished": answers["finished"],
        "imported": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    }
    write_json(out / "human.json", result)
    print(f"Imported {len(rows)} answers", flush=True)
    return result


def report(out: Path = OUT):
    human = read_json(out / "human.json")
    rows = human["rows"]
    originals = {r["id"]: r for r in rows if not r["repeat_of"]}
    repeats = [r for r in rows if r["repeat_of"]]
    inconsistent = [
        {"repeat_id": r["id"], "original_id": r["repeat_of"], "group": r["group"], "case": r["case"]}
        for r in repeats
        if originals[r["repeat_of"]]["preferred"] != r["preferred"]
    ]

    utmos = read_json(out / "utmos22.json") if (out / "utmos22.json").is_file() else None
    utmos_by_case = {r["id"]: r["utmos22"] for r in utmos["rows"]} if utmos else {}

    by_group = defaultdict(list)
    for r in originals.values():
        by_group[r["group"]].append(r)

    groups = {}
    for group, target_mode, base_mode, _ in CONTRASTS:
        g_rows = by_group.get(group, [])
        n = len(g_rows)
        wins = sum(r["preferred"] == r["target"] for r in g_rows)
        lo, hi = wilson(wins, n)
        entry = {
            "target_mode": target_mode,
            "base_mode": base_mode,
            "wins": wins,
            "n": n,
            "rate": wins / n if n else None,
            "wilson95": [lo, hi],
            "p_one_sided": one_sided_binomial_p(wins, n),
        }
        if utmos_by_case and g_rows:
            deltas = [utmos_by_case[r["case"]][target_mode] - utmos_by_case[r["case"]][base_mode] for r in g_rows]
            all_deltas = [scores[target_mode] - scores[base_mode] for scores in utmos_by_case.values()]
            entry["utmos22_mean_delta_sampled"] = float(np.mean(deltas))
            entry["utmos22_mean_delta_all8"] = float(np.mean(all_deltas))
        groups[group] = entry

    payload = {
        "schema": "ruler-r3-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "listener": {
            "pairs": len(originals),
            "repeats": len(repeats),
            "consistent_repeats": len(repeats) - len(inconsistent),
            "inconsistent": inconsistent,
            "median_ms": float(np.median([r["ms"] for r in rows])),
        },
        "groups": groups,
    }
    write_json(out / "report.json", payload)

    lines = [
        f"Listener: {payload['listener']['consistent_repeats']}/{payload['listener']['repeats']} repeats consistent; "
        f"median {payload['listener']['median_ms'] / 1000:.1f} s/pair.",
        "",
        "| Contrast (Target vs Base) | Wins / N | Rate [Wilson 95%] | One-sided p | UTMOS22 Δ (sampled / all 8) |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, s in groups.items():
        lo, hi = s["wilson95"]
        u = "—"
        if "utmos22_mean_delta_sampled" in s:
            u = f"{s['utmos22_mean_delta_sampled']:+.3f} / {s['utmos22_mean_delta_all8']:+.3f}"
        lines.append(
            f"| {group} (`{s['target_mode']}` vs `{s['base_mode']}`) | {s['wins']}/{s['n']} | "
            f"{s['rate']:.0%} [{lo:.0%}, {hi:.0%}] | {s['p_one_sided']:.4f} | {u} |"
        )
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "utmos", "listen", "import", "report"))
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.out)
    elif args.action == "utmos":
        run_utmos(args.out)
    elif args.action == "listen":
        if args.html is None:
            parser.error("listen requires --html")
        page(args.out, args.html)
    elif args.action == "import":
        if args.answers is None:
            parser.error("import requires the exported answers path")
        import_answers(args.out, args.answers)
    else:
        report(args.out)


if __name__ == "__main__":
    main()

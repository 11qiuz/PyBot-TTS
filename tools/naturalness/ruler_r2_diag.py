"""RULER-R2: factor localization on M17 reference controls + formal 20-pair blind A/B gates.

Reuses existing 24 kHz level-matched WAVs on disk (zero synthesis required):
* ``utmos``: score all 8 reference-control sentences x 14 modes (112 WAVs) offline with UTMOS22.
* ``listen``: build a 74-pair (68 main + 6 swapped repeats) blind A/B HTML page.
* ``import``: validate exported ``ruler_r2_answers.json`` and save ``human.json``.
* ``report``: compute exact binomial p-values, Wilson CIs, repeat consistency, and gate verdicts.
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT

from .m15_lj_data import read_json, write_json
from .ruler_r1_data import SAMPLES, dumps, file_sha
from .ruler_r1_stats import wilson

OUT = SAMPLES / "ruler_r2_diag"
SEED = 202612062
CACHE = REPO_ROOT.parent / ".cache"

FACTOR_MODES = (
    "baseline",
    "clock",
    "vowel_shape",
    "vowel_pitch",
    "vowel_level",
    "vowel_all",
    "voiced_shape",
    "full_shape",
    "full_envelope",
    "full_source",
    "full_f0_voicing",
    "full_bap",
    "c0",
    "human",
)

FACTOR_CONTRASTS = (
    ("factor_clock_vs_base", "clock", "baseline", 4),
    ("factor_env_vs_clock", "full_envelope", "clock", 4),
    ("factor_src_vs_clock", "full_source", "clock", 4),
    ("factor_env_vs_src", "full_envelope", "full_source", 8),
    ("factor_env_vs_shape", "full_envelope", "full_shape", 4),
    ("factor_full_vs_vowel_shape", "full_shape", "vowel_shape", 4),
)

R1_M15_OVERLAP = ("LJ020-0039", "LJ025-0047")
R1_M17_EXCLUDED = ("LJ019-0083", "LJ038-0111")
GATE_THRESHOLD_20 = 15


def one_sided_binomial_p(wins: int, n: int) -> float:
    """Exact one-sided binomial p-value for >= ``wins`` out of ``n`` under p0 = 0.5."""
    if n <= 0:
        return float("nan")
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)


def _factor_cases():
    ref_ctrl = read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
    split = read_json(SAMPLES / "m17_vowel_trajectory/split.json")
    short_ids = {r["id"] for r in split["heldout"][:12]}
    short, long = [], []
    for row in ref_ctrl:
        uid = row["id"]
        (short if uid in short_ids else long).append(uid)
    if len(short) != 4 or len(long) != 4:
        raise ValueError(f"Expected 4 short + 4 long factor cases, got {len(short)}+{len(long)}")
    return short, long


def _factor_wav_path(uid: str, mode: str) -> Path:
    if mode == "baseline":
        return SAMPLES / "m17_vowel_trajectory/wavs" / uid / "baseline.wav"
    return SAMPLES / "m17_vowel_trajectory/reference_control/wavs" / uid / f"{mode}.wav"


def run_utmos(out: Path = OUT, log=print):
    """Score all 8 reference-control sentences across 14 modes with offline UTMOS22."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    short, long = _factor_cases()
    cases = short + long
    judge = UTMOS22()
    rows = []
    for uid in cases:
        scores = {}
        for mode in FACTOR_MODES:
            wav = _factor_wav_path(uid, mode)
            if not wav.is_file():
                raise FileNotFoundError(f"Missing factor WAV: {wav}")
            val = float(judge(wav, {"ref": None, "group": "factor"}))
            if not np.isfinite(val):
                raise ValueError(f"Non-finite UTMOS22 score for {uid}/{mode}")
            scores[mode] = val
        rows.append({"id": uid, "stratum": "short" if uid in short else "long", "utmos22": scores})
        log(f"UTMOS22 {uid}: base={scores['baseline']:.3f} clock={scores['clock']:.3f} "
            f"env={scores['full_envelope']:.3f} c0={scores['c0']:.3f} human={scores['human']:.3f}")

    base_mean = float(np.mean([r["utmos22"]["baseline"] for r in rows]))
    clock_mean = float(np.mean([r["utmos22"]["clock"] for r in rows]))
    c0_mean = float(np.mean([r["utmos22"]["c0"] for r in rows]))
    c0_gap = c0_mean - base_mean

    summary = []
    for mode in FACTOR_MODES:
        vals = [r["utmos22"][mode] for r in rows]
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        summary.append({
            "mode": mode,
            "mean": mean,
            "sd": sd,
            "delta_vs_baseline": mean - base_mean,
            "delta_vs_clock": mean - clock_mean,
            "pct_of_c0_gap": (100.0 * (mean - base_mean) / c0_gap) if c0_gap > 0 else None,
        })
    summary.sort(key=lambda r: r["mean"], reverse=True)

    payload = {
        "schema": "ruler-r2-factor-utmos22-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "n_sentences": len(rows),
        "n_modes": len(FACTOR_MODES),
        "total_wavs": len(rows) * len(FACTOR_MODES),
        "c0_minus_baseline": c0_gap,
        "summary": summary,
        "rows": rows,
    }
    write_json(out / "factor_utmos22.json", payload)

    lines = [
        "| Mode | UTMOS22 Mean (SD) | Δ vs Baseline | Δ vs Clock | % of C0–Base Gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        pct = "—" if s["pct_of_c0_gap"] is None else f"{s['pct_of_c0_gap']:+.1f}%"
        lines.append(
            f"| {s['mode']} | {s['mean']:.3f} ({s['sd']:.3f}) | "
            f"{s['delta_vs_baseline']:+.3f} | {s['delta_vs_clock']:+.3f} | {pct} |"
        )
    table = "\n".join(lines)
    (out / "factor_utmos22.md").write_text(table + "\n", encoding="utf-8")
    log("\n" + table)
    return payload


def _select_m17_gate_cases(m17_split: dict) -> list[dict]:
    excluded = set(R1_M17_EXCLUDED)
    short = [r for r in m17_split["heldout"][:12] if r["id"] not in excluded][:10]
    long = [r for r in m17_split["heldout"][12:] if r["id"] not in excluded][:10]
    if len(short) != 10 or len(long) != 10:
        raise ValueError(f"Expected 10 short + 10 long remaining M17 heldout cases, got {len(short)}+{len(long)}")
    return [{**r, "stratum": "short"} for r in short] + [{**r, "stratum": "long"} for r in long]


def build_pairs_from_lists(
    m15_ids: list[str],
    m17_cases: list[dict],
    factor_short: list[str],
    factor_long: list[str],
    seed: int = SEED,
) -> tuple[list[dict], dict]:
    """Construct the 68 main + 6 swapped-repeat pairs deterministically."""
    rng = np.random.default_rng(seed)
    if len(m15_ids) != 20:
        raise ValueError(f"Expected 20 M15 heldout cases, got {len(m15_ids)}")
    if len(m17_cases) != 20:
        raise ValueError(f"Expected 20 M17 gate cases, got {len(m17_cases)}")
    if any(c["id"] in R1_M17_EXCLUDED for c in m17_cases):
        raise ValueError("M17 gate cases must exclude R1-heard IDs")
    if len(factor_short) != 4 or len(factor_long) != 4:
        raise ValueError("Factor localization requires 4 short and 4 long IDs")

    pairs = []

    def add_pair(group: str, case: str, target_mode: str, base_mode: str, target_key: str, base_key: str, meta: dict | None = None):
        pairs.append({
            "group": group,
            "case": case,
            "a": target_key,
            "b": base_key,
            "target": target_key,
            "target_mode": target_mode,
            "base_mode": base_mode,
            "meta": meta or {},
        })

    for uid in m15_ids:
        add_pair(
            "gate_m15_joint",
            uid,
            "joint",
            "baseline",
            f"m15:{uid}/joint",
            f"m15:{uid}/baseline",
            {"seen_in_r1": uid in R1_M15_OVERLAP},
        )

    for case in m17_cases:
        uid = case["id"]
        add_pair(
            "gate_m17_centered",
            uid,
            "centered",
            "baseline",
            f"m17:{uid}/centered",
            f"m17:{uid}/baseline",
            {"stratum": case["stratum"]},
        )

    all_factor = factor_short + factor_long
    for group, target_mode, base_mode, count in FACTOR_CONTRASTS:
        if count == 8:
            chosen = list(all_factor)
        elif count == 4:
            s_idx = sorted(int(i) for i in rng.choice(len(factor_short), size=2, replace=False))
            l_idx = sorted(int(i) for i in rng.choice(len(factor_long), size=2, replace=False))
            chosen = [factor_short[i] for i in s_idx] + [factor_long[i] for i in l_idx]
        else:
            raise ValueError(f"Unsupported factor count {count}")
        for uid in chosen:
            add_pair(
                group,
                uid,
                target_mode,
                base_mode,
                f"factor:{uid}/{target_mode}",
                f"factor:{uid}/{base_mode}",
                {"stratum": "short" if uid in factor_short else "long"},
            )

    if len(pairs) != 68:
        raise ValueError(f"Expected 68 main pairs, got {len(pairs)}")

    for i, p in enumerate(pairs):
        p["id"] = f"p{i:02d}"
    # Assign balanced left/right placement (exact 34/34 split shuffled).
    sides = np.array([True] * 34 + [False] * 34, dtype=bool)
    rng.shuffle(sides)
    for p, flag in zip(pairs, sides):
        p["left_is_a"] = bool(flag)

    main = [pairs[i] for i in rng.permutation(len(pairs))]

    m15_pool = [p for p in pairs if p["group"] == "gate_m15_joint"]
    m17_pool = [p for p in pairs if p["group"] == "gate_m17_centered"]
    fac_pool = [p for p in pairs if p["group"].startswith("factor_")]
    repeat_sources = (
        [m15_pool[int(i)] for i in rng.choice(len(m15_pool), size=2, replace=False)]
        + [m17_pool[int(i)] for i in rng.choice(len(m17_pool), size=2, replace=False)]
        + [fac_pool[int(i)] for i in rng.choice(len(fac_pool), size=2, replace=False)]
    )
    repeats = []
    for i, src in enumerate(repeat_sources):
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

    meta = {
        "m15_overlap_r1": list(R1_M15_OVERLAP),
        "m17_excluded_r1": list(R1_M17_EXCLUDED),
        "m17_chosen": [c["id"] for c in m17_cases],
        "factor_short": factor_short,
        "factor_long": factor_long,
    }
    return presented, meta


def _resolve_audio_map(pairs: list[dict]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in paths:
                continue
            kind, rest = key.split(":", 1)
            uid, mode = rest.split("/", 1)
            if kind == "m15":
                wav = SAMPLES / "m15_lj_prosody/heldout/wavs" / uid / f"{mode}.wav"
            elif kind == "m17":
                wav = SAMPLES / "m17_vowel_trajectory/wavs" / uid / f"{mode}.wav"
            elif kind == "factor":
                wav = _factor_wav_path(uid, mode)
            else:
                raise ValueError(f"Unknown stimulus key prefix: {key}")
            if not wav.is_file():
                raise FileNotFoundError(f"Missing audio file for {key}: {wav}")
            paths[key] = wav
    return paths


def spec(out: Path = OUT) -> dict:
    m15_split = read_json(SAMPLES / "m15_lj_prosody/split.json")
    m17_split = read_json(SAMPLES / "m17_vowel_trajectory/split.json")
    m15_ids = [r["id"] for r in m15_split["heldout"]]
    m17_cases = _select_m17_gate_cases(m17_split)
    factor_short, factor_long = _factor_cases()

    pairs, meta = build_pairs_from_lists(m15_ids, m17_cases, factor_short, factor_long, seed=SEED)
    audio_paths = _resolve_audio_map(pairs)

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
        "schema": "ruler-r2-listen-v1",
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
<title>PyBotTTS RULER-R2 诊断与盲听门禁</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:760px;margin:2em auto;padding:0 1em;color:#222}
h1{font-size:1.3em}.card{border:1px solid #ccc;border-radius:10px;padding:1.2em;margin:1em 0}
.row{display:flex;gap:1em;margin:1em 0}.row>div{flex:1;text-align:center}
button{font-size:1.05em;padding:.6em 1.2em;border-radius:8px;border:1px solid #888;background:#f6f6f6;cursor:pointer}
button.choice{width:100%;padding:1em}button:disabled{opacity:.45;cursor:not-allowed}
.played{background:#e6f4ea}.muted{color:#777;font-size:.92em}#bar{height:8px;background:#eee;border-radius:4px}
#fill{height:8px;background:#4a8;border-radius:4px;width:0}
</style></head><body>
<h1>PyBotTTS RULER-R2 盲听（__N__ 对）</h1>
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
const store="ruler-r2-"+FP;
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
$("export").onclick=()=>{const out={schema:"ruler-r2-answers-v1",fingerprint:FP,started:st.started,
  finished:new Date().toISOString(),user_agent:navigator.userAgent,answers:st.answers};
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
 a.download="ruler_r2_answers.json";a.click();};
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
    if answers.get("schema") != "ruler-r2-answers-v1" or answers.get("fingerprint") != payload["fingerprint"]:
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
            "meta": p.get("meta", {}),
            "repeat_of": p.get("repeat_of"),
            "preferred": preferred,
            "plays": a["plays_left"] + a["plays_right"],
            "ms": a["ms"],
        })
    result = {
        "schema": "ruler-r2-human-v1",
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


def summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    wins = sum(r["preferred"] == r["target"] for r in rows)
    lo, hi = wilson(wins, n)
    return {
        "wins": wins,
        "n": n,
        "rate": wins / n if n else None,
        "wilson95": [lo, hi],
        "p_one_sided": one_sided_binomial_p(wins, n),
    }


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
    inconsistent_ids = {x["original_id"] for x in inconsistent}

    by_group = defaultdict(list)
    for r in originals.values():
        by_group[r["group"]].append(r)

    factor_utmos = read_json(out / "factor_utmos22.json") if (out / "factor_utmos22.json").is_file() else None
    utmos_by_case = {r["id"]: r["utmos22"] for r in factor_utmos["rows"]} if factor_utmos else {}

    groups = {}
    for group in ("gate_m15_joint", "gate_m17_centered") + tuple(c[0] for c in FACTOR_CONTRASTS):
        g_rows = by_group.get(group, [])
        stats = summarize_group(g_rows)
        if group.startswith("gate_"):
            stats["gate_pass"] = stats["n"] == 20 and stats["wins"] >= GATE_THRESHOLD_20
            if group == "gate_m15_joint":
                unseen = [r for r in g_rows if not r.get("meta", {}).get("seen_in_r1")]
                stats["unseen_subset"] = summarize_group(unseen)
        else:
            if utmos_by_case and g_rows:
                t_mode, b_mode = g_rows[0]["target_mode"], g_rows[0]["base_mode"]
                deltas = [utmos_by_case[r["case"]][t_mode] - utmos_by_case[r["case"]][b_mode] for r in g_rows]
                stats["utmos22_mean_delta_sampled"] = float(np.mean(deltas))
                all_deltas = [scores[t_mode] - scores[b_mode] for scores in utmos_by_case.values()]
                stats["utmos22_mean_delta_all8"] = float(np.mean(all_deltas))
        groups[group] = stats

    payload = {
        "schema": "ruler-r2-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "listener": {
            "pairs": len(originals),
            "repeats": len(repeats),
            "consistent_repeats": len(repeats) - len(inconsistent),
            "inconsistent": inconsistent,
            "inconsistent_original_ids": sorted(inconsistent_ids),
            "median_ms": float(np.median([r["ms"] for r in rows])),
        },
        "gate_threshold_20": GATE_THRESHOLD_20,
        "groups": groups,
    }
    write_json(out / "report.json", payload)

    lines = [
        f"Listener: {payload['listener']['consistent_repeats']}/{payload['listener']['repeats']} repeats consistent; "
        f"median {payload['listener']['median_ms'] / 1000:.1f} s/pair.",
        "",
        "| Group | Wins / N | Rate [Wilson 95%] | One-sided p | Gate / UTMOS22 Δ |",
        "|---|---:|---:|---:|---|",
    ]
    for group, s in groups.items():
        lo, hi = s["wilson95"]
        extra = ""
        if "gate_pass" in s:
            extra = "**PASS** (>=15/20)" if s["gate_pass"] else "**FAIL** (<15/20)"
            if "unseen_subset" in s:
                u = s["unseen_subset"]
                extra += f"; unseen {u['wins']}/{u['n']} (p={u['p_one_sided']:.3f})"
        elif "utmos22_mean_delta_sampled" in s:
            extra = f"UTMOS22 {s['utmos22_mean_delta_sampled']:+.3f} (all8 {s['utmos22_mean_delta_all8']:+.3f})"
        lines.append(
            f"| {group} | {s['wins']}/{s['n']} | {s['rate']:.0%} [{lo:.0%}, {hi:.0%}] | "
            f"{s['p_one_sided']:.4f} | {extra} |"
        )
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("utmos", "listen", "import", "report"))
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.action == "utmos":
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

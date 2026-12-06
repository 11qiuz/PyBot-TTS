"""Evaluate RULER-R1 acceptance criteria C1-C4 and score M15-M18 retrospectively."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from .m15_lj_data import read_json, words, write_json
from .ruler_r1_data import HISTORY, LEVEL_NAMES, OUT, RETEST_OFFSETS, load_stimuli
from .ruler_r1_stats import binomial_threshold, grouped_bootstrap, ladder_monotonicity, mde, seed_sigma, wilson

C1_MIN_RHO = 0.9
C2_MIN_WIN = 0.9
C3_MIN_AGREEMENT = 0.8
N_SENTENCES = 20


def _matrix(scores, cases, keys):
    rows = []
    for case in cases:
        row = [scores.get(k.format(case=case)) for k in keys]
        if any(v is None for v in row):
            return None
        rows.append(row)
    return np.asarray(rows, float)


def human_rows(out):
    path = out / "human.json"
    if not path.is_file():
        return None
    data = read_json(path)
    rows = data["rows"]
    originals = {r["id"]: r for r in rows if not r["repeat_of"]}
    repeats = [r for r in rows if r["repeat_of"]]
    inconsistent = {r["repeat_of"] for r in repeats if originals[r["repeat_of"]]["preferred"] != r["preferred"]}
    usable = [r for r in originals.values() if r["id"] not in inconsistent]
    groups = defaultdict(lambda: [0, 0])
    for r in usable:
        if r["expect"] is not None:
            groups[r["group"]][0] += r["preferred"] == r["expect"]
            groups[r["group"]][1] += 1
    history = defaultdict(lambda: [0, 0])
    for r in usable:
        if r["group"] == "history":
            study_arm = r["b"].split(":", 1)[1].rsplit("/", 2)
            history[f"{study_arm[0]}:{study_arm[2]}"][0] += r["preferred"] == r["b"]
            history[f"{study_arm[0]}:{study_arm[2]}"][1] += 1
    control = [r for r in usable if r["group"] == "human_vs_human"]
    summary = {"pairs": len(originals), "repeats": len(repeats),
               "consistent_repeats": len(repeats) - len(inconsistent),
               "expected_choice_rate": {g: {"hit": h, "n": n} for g, (h, n) in sorted(groups.items())},
               "history_prefers_candidate": {k: {"hit": h, "n": n} for k, (h, n) in sorted(history.items())},
               "human_vs_human_first_take_rate": {"hit": sum(r["preferred"] == r["a"] for r in control), "n": len(control)},
               "median_ms": float(np.median([r["ms"] for r in rows]))}
    judged = [r for r in usable if r["group"] != "human_vs_human"]
    return judged, summary


def evaluate_judge(name, scores, manifest, judged):
    cases = [c["id"] for c in manifest["chosen"]]
    result = {"judge": name}
    ladder = _matrix(scores, cases, [f"ladder/{{case}}/{n}" for n in LEVEL_NAMES])
    if ladder is None:
        result["status"] = "incomplete"
        return result
    c1 = ladder_monotonicity(ladder)
    gap = float(np.mean(ladder[:, 0] - ladder[:, -1]))
    c1["gap_c0_minus_base"] = gap
    c1["level_means"] = ladder.mean(axis=0).tolist()
    c1["pass"] = c1["mean_rho"] >= C1_MIN_RHO
    result["C1"] = c1

    reread = [s for s in manifest["stimuli"] if s["group"] == "reread" and s["condition"] == "base"]
    diffs, groups = [], []
    for s in reread:
        other, base = scores.get(f"reread/{s['case']}/other_human"), scores.get(f"reread/{s['case']}/base")
        if other is not None and base is not None:
            diffs.append(other - base)
            groups.append(words(s["text"]))
    if diffs:
        mean, lo, hi = grouped_bootstrap(diffs, groups)
        win = float(np.mean(np.asarray(diffs) > 0))
        result["C2"] = {"directions": len(diffs), "texts": len(set(groups)), "win_rate": win,
                        "mean_diff": mean, "ci95": [lo, hi], "pass": win >= C2_MIN_WIN and lo > 0}
    else:
        result["C2"] = {"pass": False, "note": "no scores"}

    retest = _matrix(scores, cases, ["retest/{case}/seed_0", *[f"retest/{{case}}/seed_{o}" for o in RETEST_OFFSETS]])
    sigma_seed = seed_sigma(retest) if retest is not None else float("nan")
    arm_sigmas = {}
    for folder, arms in HISTORY.items():
        study = folder.removesuffix("/wavs")
        ids = sorted({s["case"] for s in manifest["stimuli"] if s.get("study") == study})
        for arm in arms:
            d = [scores[f"history:{study}/{u}/{arm}"] - scores[f"history:{study}/{u}/baseline"] for u in ids
                 if f"history:{study}/{u}/{arm}" in scores and f"history:{study}/{u}/baseline" in scores
                 and scores[f"history:{study}/{u}/{arm}"] is not None and scores[f"history:{study}/{u}/baseline"] is not None]
            if len(d) >= 3:
                arm_sigmas[f"{study}:{arm}"] = float(np.std(d, ddof=1))
    sigma_hist = float(np.median(list(arm_sigmas.values()))) if arm_sigmas else float("nan")
    sigma = float(np.nanmax([sigma_seed, sigma_hist]))
    value = mde(sigma, N_SENTENCES)
    result["C4"] = {"sigma_seed": sigma_seed, "sigma_history_median": sigma_hist, "sigma_used": sigma,
                    "mde": value, "mde_pct_of_gap": 100 * value / gap if gap > 0 else None,
                    "pass": bool(np.isfinite(value) and gap > 0)}

    if judged is None:
        result["C3"] = {"pass": None, "note": "waiting for blind listening answers"}
    else:
        hits, rows = 0, []
        for r in judged:
            sa, sb = scores.get(r["a"]), scores.get(r["b"])
            if sa is None or sb is None:
                continue
            pick = r["a"] if sa > sb else r["b"] if sb > sa else None
            hits += pick == r["preferred"]
            rows.append({"id": r["id"], "group": r["group"], "agree": pick == r["preferred"]})
        n = len(rows)
        lo, hi = wilson(hits, n)
        by_group = defaultdict(lambda: [0, 0])
        for row in rows:
            by_group[row["group"]][0] += row["agree"]
            by_group[row["group"]][1] += 1
        result["C3"] = {"agree": hits, "n": n, "rate": hits / n if n else None, "wilson95": [lo, hi],
                        "by_group": {g: {"agree": a, "n": m} for g, (a, m) in sorted(by_group.items())},
                        "pass": bool(n and hits / n >= C3_MIN_AGREEMENT)}

    verdicts = {}
    for folder, arms in HISTORY.items():
        study = folder.removesuffix("/wavs")
        ids = sorted({s["case"] for s in manifest["stimuli"] if s.get("study") == study})
        for arm in arms:
            pairs = [(u, scores.get(f"history:{study}/{u}/{arm}"), scores.get(f"history:{study}/{u}/baseline")) for u in ids]
            pairs = [(u, a, b) for u, a, b in pairs if a is not None and b is not None]
            if len(pairs) < 3:
                continue
            d = [a - b for _, a, b in pairs]
            mean, lo, hi = grouped_bootstrap(d, [u for u, _, _ in pairs])
            verdict = ("detectable gain" if lo > 0 and mean > value else
                       "detectable loss" if hi < 0 and -mean > value else "within noise")
            verdicts[f"{study}:{arm}"] = {"n": len(d), "mean_diff": mean, "ci95": [lo, hi], "verdict": verdict}
    result["retrospective"] = verdicts
    gates = [result["C1"]["pass"], result["C2"]["pass"], result["C4"]["pass"]]
    result["status"] = ("pass" if all(gates) and result["C3"]["pass"] else
                        "fail" if not all(gates) or result["C3"]["pass"] is False else "pending C3")
    return result


def clean(node):
    """Replace non-finite floats (e.g. a missing historical sigma) with None for strict JSON."""
    if isinstance(node, dict):
        return {k: clean(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [clean(v) for v in node]
    if isinstance(node, float) and not np.isfinite(node):
        return None
    return node


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def markdown(results, human_summary):
    lines = ["| Ruler | C1 mean ρ | C2 win rate [95% CI of diff] | C3 agreement | C4 MDE (% of gap) | Status |",
             "|---|---:|---:|---:|---:|---|"]
    for r in results:
        if r.get("status") == "incomplete":
            lines.append(f"| {r['judge']} | incomplete | | | | |")
            continue
        c1, c2, c3, c4 = r["C1"], r["C2"], r["C3"], r["C4"]
        c2_text = f"{c2.get('win_rate', 0):.0%} [{fmt(c2['ci95'][0])}, {fmt(c2['ci95'][1])}]" if "ci95" in c2 else "—"
        c3_text = "pending" if c3["pass"] is None else f"{c3['agree']}/{c3['n']} ({c3['rate']:.0%})"
        c4_text = f"{fmt(c4['mde'])} ({fmt(c4['mde_pct_of_gap'], 1)}%)"
        mark = lambda ok: "✅" if ok else ("⏳" if ok is None else "❌")
        lines.append(f"| {r['judge']} | {c1['mean_rho']:.3f} {mark(c1['pass'])} | {c2_text} {mark(c2['pass'])} | "
                     f"{c3_text} {mark(c3['pass'])} | {c4_text} | **{r['status']}** |")
    if human_summary:
        lines += ["", f"Listener: {human_summary['consistent_repeats']}/{human_summary['repeats']} repeated pairs consistent; "
                      f"median {human_summary['median_ms'] / 1000:.1f} s per pair."]
    return "\n".join(lines)


def report(out=OUT):
    from .ruler_r1_judges import CONTROLS, JUDGES, load_scores, provenance
    manifest = load_stimuli(out)
    table, _ = load_scores(out)
    human = human_rows(out)
    judged, human_summary = (None, None) if human is None else human
    results = clean([evaluate_judge(name, table[name], manifest, judged) for name in JUDGES if name in table])
    passing = [r["judge"] for r in results if r.get("status") == "pass" and r["judge"] not in CONTROLS]
    payload = {"schema": "ruler-r1-report-v1", "created": datetime.now(timezone.utc).isoformat(),
               "criteria": {"C1_min_mean_rho": C1_MIN_RHO, "C2_min_win_rate": C2_MIN_WIN,
                            "C3_min_agreement": C3_MIN_AGREEMENT, "C4_sentences": N_SENTENCES,
                            "fallback_ab_threshold_of_20": binomial_threshold(20)},
               "controls": list(CONTROLS), "passing_rulers": passing, "human": human_summary,
               "judges": results, "provenance": provenance()}
    payload = clean(payload)
    write_json(out / "report.json", payload)
    text = markdown(results, human_summary)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    print(f"Passing rulers: {passing or 'none'}", flush=True)
    return payload

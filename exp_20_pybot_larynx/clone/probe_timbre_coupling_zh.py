"""Cross Mandarin voiced-rime carriers with actual Studio target profiles, at fixed controls.

Only the middle spectral envelope can differ. Uses different recordings for carrier
banks, target enrollment and reference galleries, and different texts for the probe.
Run with python -m exp_20_pybot_larynx.clone.probe_timbre_coupling_zh.
"""

from collections import defaultdict
from itertools import combinations
import hashlib
import json
import zlib

import numpy as np
from scipy.ndimage import uniform_filter1d

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.clone import probe_zh_final_coverage as cv
from exp_20_pybot_larynx.clone.adapter import apply_clone_to_control
from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import active_rms
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.profile import (
    _populate_source_trueharm_fields,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.clone.verify_clone_melcd import (
    _active_slice,
    _read_wav,
    _rms_norm,
)
from exp_20_pybot_larynx.clone.verify_studio_pairs import recordings_by_speaker
from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k
from pybot_webui import engine

OUT = EXP_DIR / "samples" / "timbre_coupling_zh"
ACTORS = ("BZNSYP", "SSB0502", "SSB1593")
SOURCES = ("stage7", *ACTORS)
BINS = np.geomspace(250.0, 4500.0, 30)
TAPER = np.interp(cv.FREQ, [0, 150, 250, 4500, 5600, 12000], [0, 0, 1, 1, 0, 0])
AXES = tuple(combinations(ACTORS, 2))


def schedule(text, uid, assets):
    seed = zlib.crc32(text.encode()) % 1000000
    control, phase, spans = cv.plan_zh_spans_and_control(
        text,
        kb7=assets[0],
        base_coh_phasor=assets[1],
        utt_id=uid,
        params=cv.VoiceParams(seed=seed),
    )
    settings = dict(
        seed=seed,
        glottal_mode="dynamic_coherent",
        coherent_phasor=phase,
        uv_level_boost_db=cv.DEFAULT_UV_LEVEL_BOOST_DB_S7,
        subharm_strength=0.0,
    )
    return control, spans, settings


def recordings():
    _, dev, held = get_splits()
    corpus = load_v15_index_cached()
    aishell = recordings_by_speaker()
    pools = {}
    for actor in ACTORS:
        if actor == "BZNSYP":
            ids = sorted(
                dev, key=lambda s: hashlib.sha256(("carrier-zh" + s).encode()).digest()
            )[:16]
            rows = []
            for uid in ids:
                m = corpus["train_utt_metas"][uid]
                w = read_bznsyp_wav_24k(EXP_DIR.parent / "legacy" / m["wav_path"])
                rows.append((uid, m["text"], _active_slice(w, None, None)))
        else:
            items = sorted(
                aishell["zh", actor],
                key=lambda r: hashlib.sha256(("carrier-zh" + r.uid).encode()).digest(),
            )
            rows = [
                (r.uid, r.text, _active_slice(_read_wav(r.path), r.start, r.stop))
                for r in items
            ]
        assert len(rows) == 16
        pools[actor] = dict(bank=rows[:5], enroll=rows[5:10], gallery=rows[10:])

    def prompts(ids):
        return [(u, corpus["held_utt_metas"][u]["text"]) for u in ids]

    calibration, query = prompts(held[::2]), prompts(held[1::2])
    named = [
        text
        for group in pools.values()
        for roles in group.values()
        for _, text, _ in roles
    ]
    assert not set(named) & {t for _, t in calibration + query}
    assert len(set(named)) == len(named)
    return pools, calibration, query


def extract_tokens(item, assets):
    uid, text, wave = item
    ctrl, spans, opts = schedule(text, uid, assets)
    natural = cv.analyse(wave)
    synth = cv.analyse(cv.synthesize_larynx_v2(ctrl, **opts))
    shapes = cv.frame_shape(natural[0])
    result = []
    for sp, obs, clock in cv.matched_frames(natural, synth, ctrl, spans):
        frac = (clock - sp.split_fr + 0.5) / max(1, sp.end_fr - sp.split_fr)
        take = obs[(frac >= 0.25) & (frac <= 0.75)]
        if len(np.unique(take)) >= 3:
            result.append((sp.final, uid, shapes[take].mean(0)))
    return result


def centroids(items):
    sentences = defaultdict(lambda: defaultdict(list))
    for final, uid, vector in items:
        sentences[final][uid].append(vector)
    return {
        f: np.mean([np.mean(rows, axis=0) for rows in by_uid.values()], axis=0)
        for f, by_uid in sentences.items()
    }


def make_sources(ctrl, spans, banks, common):
    # Write the source mean only on measured, common rimes. The shared native trajectory
    # within each rime is retained. Every donor receives the same smoothing and support.
    real = cv.frame_shape(ctrl.log_env)
    chosen = []
    mask = np.zeros(len(real), dtype=bool)
    for span in spans:
        if span.final not in common:
            continue
        frames = np.arange(span.split_fr, span.end_fr)
        idx = frames[ctrl.voiced[frames]]
        phase = (idx - span.split_fr + 0.5) / max(1, span.end_fr - span.split_fr)
        middle = idx[(phase >= 0.25) & (phase <= 0.75)]
        if len(middle) >= 3:
            mask[idx] = True
            chosen.append((span.final, idx, middle, phase))
    output = {"stage7": ctrl}
    for actor, bank in banks.items():
        wanted = ctrl.log_env.copy()
        for final, idx, middle, phase in chosen:
            delta = (bank[final] - real[middle].mean(0)) / cv.DB
            change = np.interp(cv.FREQ, BINS, delta) * TAPER
            fade = np.clip(np.minimum(phase, 1 - phase) / 0.2, 0, 1)
            wanted[idx] += fade[:, None] * change
        result = exchange_envelope(ctrl, wanted, mask)
        assert_matched(ctrl, result, mask)
        output[actor] = result
    return output, chosen, mask


def source_profiles(calibration, assets, banks, common):
    # Match the source estimator used for the shipped Stage 7 profile: render unrelated
    # texts, measure wave-domain profile, then fill source-domain fields from controls.
    frames = {s: dict(waves=[], env=[], bap=[], f0=[]) for s in ACTORS}
    for uid, text in calibration:
        ctrl, spans, opts = schedule(text, uid, assets)
        carriers, _, _ = make_sources(ctrl, spans, banks, common)
        for actor, store in frames.items():
            c = carriers[actor]
            v = c.voiced & (c.f0_hz > 40)
            store["waves"].append(_rms_norm(cv.synthesize_larynx_v2(c, **opts), -20))
            store["env"].append(normalize_env_shared_band(c.log_env[v], cv.FREQ))
            store["bap"].append(c.bap[v])
            store["f0"].append(c.f0_hz[v])
    result = {"stage7": cv.load_base_speaker_profile()}
    for actor, store in frames.items():
        p = cv.extract_clone_profile(
            store["waves"],
            name=actor,
            profile_id="source_" + actor,
            include_codebook=False,
        )
        result[actor] = _populate_source_trueharm_fields(
            p, store["env"], store["bap"], store["f0"], max_kv=24
        )
    return result


def energy_match(w, ref):
    def power(x):
        return np.maximum(
            uniform_filter1d(x * x, round(0.020 * SR), mode="constant"), 1e-12
        )

    expected = power(ref)
    mask = expected > expected.max() * 0.001
    for _ in range(2):
        ratio = np.sqrt(expected / power(w))
        w = w * np.clip(ratio, 0.25, 4)
    discrepancy = abs(10 * np.log10(power(w)[mask] / expected[mask]))
    return w, float(np.percentile(discrepancy, 90))


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def axis(v, a, b):
    delta = b - a
    return float(np.dot(v, delta) / max(1e-9, np.dot(delta, delta)))


def run():
    OUT.mkdir(exist_ok=True)
    groups, calib, queries = recordings()
    examples = {actor: groups[actor]["gallery"][0] for actor in ("BZNSYP", "SSB0502")}
    level = min(
        0.085, *(0.88 * active_rms(w) / abs(w).max() for _, _, w in examples.values())
    )
    for actor, (uid, _, w) in examples.items():
        (OUT / f"reference_{actor}_{uid}.wav").write_bytes(
            engine.encode_wav_bytes(w * level / active_rms(w))
        )
    kb = cv.AcousticKnowledgeStage7.load(cv.STAGE7_KNOWLEDGE_PATH)
    ph = cv.load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    assets = (kb, ph)
    banks, refs, held_tokens, profiles = {}, {}, {}, {}
    split = {}
    for actor, roles in groups.items():
        print("speaker", actor, flush=True)
        split[actor] = {key: [uid for uid, _, _ in rs] for key, rs in roles.items()}
        profiles[actor] = cv.extract_clone_profile(
            [_rms_norm(w, -20) for _, _, w in roles["enroll"]],
            name=actor,
            profile_id="enroll_" + actor,
        )
        banks[actor] = centroids(
            [t for row in roles["bank"] for t in extract_tokens(row, assets)]
        )
        held_tokens[actor] = [
            t for row in roles["gallery"] for t in extract_tokens(row, assets)
        ]
        refs[actor] = centroids(held_tokens[actor])
    common = set.intersection(*(set(x) for x in [*banks.values(), *refs.values()]))
    positive = {a: [] for a in ACTORS}
    for actor in ACTORS:
        # Leave the entire query recording out, including repeated tokens in that file.
        for uid, _, _ in groups[actor]["gallery"]:
            gallery = {
                a: centroids(t for t in held_tokens[a] if t[1] != uid) for a in ACTORS
            }
            for f, _, v in (
                t for t in held_tokens[actor] if t[1] == uid and t[0] in common
            ):
                if all(f in gallery[a] for a in ACTORS):
                    dist = {a: rms(v - gallery[a][f]) for a in ACTORS}
                    positive[actor].append(
                        dict(
                            uid=uid,
                            final=f,
                            nearest=min(dist, key=dist.get),
                            distances=dist,
                        )
                    )
    print("common", sorted(common), "calibrating carrier source profiles", flush=True)
    source_profiles_by_actor = source_profiles(calib, assets, banks, common)
    tokens = []
    levels = []
    modes = set()
    for uid, text in queries:
        ctrl, spans, opts = schedule(text, uid, assets)
        carriers, chosen, mask = make_sources(ctrl, spans, banks, common)
        if not chosen:
            continue
        reference = cv.synthesize_larynx_v2(ctrl, **opts)
        entries = [
            dict(uid=uid, index=i, final=f, frames=len(middle), cells={})
            for i, (f, _, middle, _) in enumerate(chosen)
        ]
        saves = {}
        for source, carrier in carriers.items():
            raw, _ = energy_match(cv.synthesize_larynx_v2(carrier, **opts), reference)
            raw_shapes = cv.frame_shape(cv.analyse(raw)[0])
            for entry, (_, _, middle, _) in zip(entries, chosen):
                entry["cells"][f"raw/{source}"] = raw_shapes[middle].mean(0).tolist()
            for policy in ("fixed", "matched"):
                src = source_profiles_by_actor[
                    "stage7" if policy == "fixed" else source
                ]
                for target in ACTORS:
                    # clone_f0 must be enabled inside the existing V9 release adapter
                    # to run its spectral branch; only its log-envelope output is kept.
                    temp, _, diag = apply_clone_to_control(
                        carrier,
                        src,
                        profiles[target],
                        strength=0.90,
                        clone_f0=True,
                        clone_glottal=True,
                        base_coherent_phasor=ph,
                        ceiling="release",
                    )
                    modes.add(
                        (
                            diag["ceiling"],
                            diag["manifold_mode"],
                            bool(diag["trueharm_v9"]),
                        )
                    )
                    c = exchange_envelope(ctrl, temp.log_env, mask)
                    assert_matched(ctrl, c, mask)
                    w, p90 = energy_match(cv.synthesize_larynx_v2(c, **opts), reference)
                    levels.append(p90)
                    obs = cv.frame_shape(cv.analyse(w)[0])
                    key = f"{policy}/{source}/{target}"
                    for entry, (_, _, middle, _) in zip(entries, chosen):
                        entry["cells"][key] = obs[middle].mean(0).tolist()
                    if (
                        uid == "004343"
                        and policy == "matched"
                        and source in ("stage7", "SSB0502")
                        and target in ("BZNSYP", "SSB0502")
                    ):
                        saves[f"{source}_to_{target}"] = w
        if saves:
            factor = 0.9 / max(abs(w).max() for w in saves.values())
            for label, w in saves.items():
                (OUT / f"{uid}_{label}.wav").write_bytes(
                    engine.encode_wav_bytes(w * factor)
                )
        tokens.extend(entries)
        print("text", uid, "eligible", len(entries), flush=True)
    result = {}
    for policy in ("fixed", "matched"):
        rows = {}
        for ai, bi in AXES:
            per = defaultdict(list)
            for t in tokens:
                f = t["final"]
                a, b = refs[ai][f], refs[bi][f]

                def cell(s, y):
                    return np.array(t["cells"][f"{policy}/{s}/{y}"])

                # Same-speaker pair labels in both factorial dimensions, matched natural banks.
                ds = 0.5 * (
                    (cell(bi, ai) - cell(ai, ai)) + (cell(bi, bi) - cell(ai, bi))
                )
                dt = 0.5 * (
                    (cell(ai, bi) - cell(ai, ai)) + (cell(bi, bi) - cell(bi, ai))
                )
                native = cell("stage7", bi) - cell("stage7", ai)
                raw = np.array(t["cells"][f"raw/{bi}"]) - np.array(
                    t["cells"][f"raw/{ai}"]
                )
                per[t["uid"]].append(
                    [
                        rms(ds),
                        rms(dt),
                        axis(ds, a, b),
                        axis(dt, a, b),
                        rms(native),
                        axis(native, a, b),
                        rms(b - a),
                        rms(raw),
                        axis(raw, a, b),
                        axis(cell("stage7", ai) - a, a, b),
                        axis(cell("stage7", bi) - a, a, b),
                        axis(np.array(t["cells"]["raw/stage7"]) - a, a, b),
                    ]
                )
            utterances = {u: np.mean(v, axis=0).tolist() for u, v in per.items()}
            x = np.array(list(utterances.values()))
            ix = np.random.default_rng(2921).integers(len(x), size=(5000, len(x)))
            draws = x[ix].mean(1)
            keys = (
                "source_rms_db",
                "target_rms_db",
                "source_projection",
                "target_projection",
                "default_stage7_target_rms_db",
                "default_stage7_target_projection",
                "real_ref_rms_db",
                "pre_adapter_source_rms_db",
                "pre_adapter_source_projection",
                "native_target_a_position",
                "native_target_b_position",
                "native_no_target_position",
            )
            rows[f"{ai}_vs_{bi}"] = dict(
                means=dict(zip(keys, x.mean(0).tolist())),
                utterance_means=utterances,
                source_minus_target_db_ci95=np.quantile(
                    draws[:, 0] - draws[:, 1], [0.025, 0.975]
                ).tolist(),
                projection_source_minus_target_ci95=np.quantile(
                    draws[:, 2] - draws[:, 3], [0.025, 0.975]
                ).tolist(),
            )
        result[policy] = rows
    report = dict(
        method="Release adapter spectral branch, 0.90. Native Stage7 versus three experimental source banks. "
        "Banks write the mean central voiced-rime 250-4500 Hz spectral shape from five disjoint natural recordings while preserving within-rime motion. "
        "Same common-rime support, native F0/voicing, envelope power, timing, excitation, phase, seed, vocoder, 20ms RMS matching; no waveform concatenation. "
        "Only voiced rime envelopes change. No text model trained; this is an intermediate intervention, not independently retrained whole-language bases. "
        "Fixed uses the shipping synthesized BZNSYP source profile for every condition. Matched uses the same source-profile estimator on ten separate query texts emitted by each artificial carrier. "
        "All three target profiles use five real recordings via the Studio profile extractor. Six distinct recordings per speaker make the same-rime, cross-text gallery. "
        "Nearest-identity positive control omits the whole query sentence. Energy-normalized 30-band true-harmonic waveform envelopes at 250-4500 Hz; "
        "projection=component of the emitted difference along the two natural reference means divided by their squared separation. Equal weight per probe sentence. "
        "Between-corpus references also carry channel coloration; the two AISHELL speakers form a within-corpus comparison.",
        actors=ACTORS,
        data=split,
        adapter_modes=sorted(modes),
        source_calibration_texts=[u for u, _ in calib],
        probe_texts=queries,
        common_rimes=sorted(common),
        token_count=len(tokens),
        texts_scored=len({t["uid"] for t in tokens}),
        max_across_renders_p90_local_rms_error_db=max(levels),
        real_gallery_loo={
            a: dict(n=len(v), correct=sum(t["nearest"] == a for t in v))
            for a, v in positive.items()
        },
        real_gallery_rows=positive,
        real_gallery_two_way={
            f"{a}_vs_{b}": {
                s: dict(
                    n=len(positive[s]),
                    correct=sum(
                        t["distances"][s] < t["distances"][other] for t in positive[s]
                    ),
                )
                for s, other in ((a, b), (b, a))
            }
            for a, b in AXES
        },
        gallery={a: {f: v.tolist() for f, v in tab.items()} for a, tab in refs.items()},
        effects=result,
    )
    (OUT / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf8"
    )
    (OUT / "rime_cells.json").write_text(
        json.dumps(tokens, ensure_ascii=False, allow_nan=False) + "\n", "utf8"
    )
    print("positive", report["real_gallery_loo"], "local RMS", max(levels), flush=True)
    for p, rs in result.items():
        print(p, {k: v["means"] for k, v in rs.items()}, flush=True)


if __name__ == "__main__":
    run()

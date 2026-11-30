"""Compare independently aligned and in-house LJSpeech phone envelopes on the same training audio."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import json
import pickle
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import EXP_DIR, HOP, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.lj_context_templates import TRAIN, calibrated_context_control, fitted_context_control
from exp_20_pybot_larynx.clone.lj_spectral_calibration import Calibration, native_input
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_lj_spectral_calibration import (
    MANIFEST, MEL_BANDS, OUT, dataset, metric_features, normalized, read_ref,
)
from exp_20_pybot_larynx.clone.probe_native_lj_base_floor import SEED
from exp_20_pybot_larynx.clone.verify_clone_melcd import _read_wav
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep, retime
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v5_eval.metrics import _dtw_mean_l2
from pybot_webui.engine import encode_wav_bytes


ROOT = OUT / "alignments"
LABS = OUT / "merlin_labs"
PHASES = 7
SIL = {"", "SIL", "PAU", "SP", "SPN", "#"}


def train_order():
    manifest = json.loads(MANIFEST.read_text("utf8"))
    by_id = {r["id"]: r for r in manifest["utterances"]}
    def order(uid):
        return hashlib.sha256(("lj-template-20261129:"+uid).encode()).digest()
    train = sorted(manifest["train_ids"], key=order)
    assert set(train).isdisjoint(manifest["heldout_ids"]) and all(not u.startswith("LJ050-") for u in train)
    return [by_id[uid] for uid in train]


def extract(item):
    path = ROOT / "frames" / (item["id"] + ".npz")
    if path.is_file():
        return
    wav = _read_wav(REPO_ROOT / item["path"])
    env, f0, voiced, bap = analyze_true_harmonic_env(wav, bap_scale=1.)
    # All utterances share a voiced envelope energy reference. This removes only recording gain.
    level = np.median(log_level(env[voiced]))
    cep = log_env_to_cep(env - level, n_cep=80)
    np.savez_compressed(path, cep=cep.astype("float16"), f0=f0.astype("float32"),
                        voiced=voiced, bap=bap.astype("float16"), samples=len(wav))


def raw_phone(label):
    base = re.sub("[0-9]", "", str(label).upper())
    return {"AX": "AH", "AXR": "ER", "IX": "IH", "AX-H": "AH"}.get(base, base)


def read_labels(uid):
    rows = []
    for line in (LABS/(uid+".lab")).read_text("utf8").splitlines():
        a, b, phone = line.split()
        rows.append((float(a), float(b), raw_phone(phone)))
    return rows


def bands(token, start, stop):
    """Mean frame-domain controls in short, fixed phone phases."""
    width = stop-start
    edges = np.linspace(start, stop, PHASES+1).astype(int)
    return np.stack([token[min(a, stop-1):max(min(a, stop-1)+1, b)].mean(axis=0)
                     for a,b in zip(edges[:-1], edges[1:])])


def collect(tokens, frames):
    f0, voiced = frames["f0"], frames["voiced"]
    f0_interp = np.interp(np.arange(len(f0)), np.flatnonzero(voiced), np.log(f0[voiced]))
    mat = np.column_stack([frames["cep"], frames["bap"], voiced, f0_interp])
    observed = [(max(0, round(a*SR/HOP)), min(len(mat), round(b*SR/HOP)), p) for a,b,p in tokens]
    return [(phone, observed[i-1][2] if i else "SIL", observed[i+1][2] if i+1<len(observed) else "SIL",
             b-a, bands(mat, a, b)) for i,(a,b,phone) in enumerate(observed) if phone not in SIL and b>a]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")


def build(records):
    ids = {r["id"] for r in records}
    with TRAIN.open("rb") as fh:
        old = pickle.load(fh)
    utterances = {u["id"]:u for u in old["utterances"] if u["id"] in ids}
    rows = []
    for item in records:
        uid = item["id"]
        if not (LABS/(uid+".lab")).is_file():
            continue
        u = utterances[uid]
        labels = read_labels(uid)
        internal = [(float(u["trim_s0"]+p["p_start"]*HOP)/SR, float(u["trim_s0"]+p["p_end"]*HOP)/SR,
                     raw_phone(p["arpabet"])) for p in u["phones"]]
        phones1 = [(a,b,p) for a,b,p in internal if p not in SIL]
        phones2 = [(a,b,p) for a,b,p in labels if p not in SIL]
        matcher = SequenceMatcher(None, [p[2] for p in phones1], [p[2] for p in phones2], autojunk=False)
        with np.load(ROOT/"frames"/(uid+".npz")) as archive:
            length = float(archive["samples"])/SR
        delta = labels[-1][1] - length
        if matcher.ratio() < .75 or abs(delta) > .08:
            print("invalid", uid, round(matcher.ratio(), 3), round(delta, 3), flush=True)
            continue
        errors = []
        for block in matcher.get_matching_blocks():
            for j in range(block.size):
                a,b,_ = phones1[block.a+j]
                c,d,_ = phones2[block.b+j]
                errors.append([(a-c)*1000, (b-d)*1000])
        rows.append(dict(uid=uid, sequence_match=matcher.ratio(), duration_delta=delta,
                         endpoint_errors=errors, internal=internal, merlin=labels))
    assert len(rows) >= min(80, int(.75*len(records))), f"Too few verified labels: {len(rows)}"
    for source in ("internal", "merlin"):
        tokens = []
        for row in rows:
            with np.load(ROOT/"frames"/(row["uid"]+".npz")) as frames:
                tokens.extend(collect(row[source], frames))
        names, prev, nex, durations, controls = zip(*tokens)
        np.savez_compressed(ROOT/(source+".npz"), names=np.asarray(names), prev=np.asarray(prev), nex=np.asarray(nex),
                            durations=np.asarray(durations), controls=np.asarray(controls,dtype=np.float16))
    errors = np.concatenate([r["endpoint_errors"] for r in rows]).ravel()
    write_json(ROOT/"inventory.json", dict(training_requested=len(records), training_used=len(rows),
               ids=[r["uid"] for r in rows], sequence_match_median=float(np.median([r["sequence_match"] for r in rows])),
               signed_endpoint_offset_ms=float(np.median(errors)), endpoint_disagreement_median_ms=float(np.median(abs(errors))),
               fraction_endpoints_over_40ms=float(np.mean(abs(errors)>40)),
               maximum_duration_delta_s=float(max(abs(r["duration_delta"]) for r in rows))))


CLASSES = {p: label for label, group in enumerate((
    "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW", "B D G P T K", "CH JH",
    "F V TH DH S Z SH ZH HH", "L R W Y", "M N NG", "SIL SP PAU",
)) for p in group.split()}


@lru_cache(2)
def load_bank(source):
    with np.load(ROOT/(source+".npz")) as file:
        arrays = {k: file[k] for k in file.files}
    names = arrays.pop("names")
    return {p:{k:v[names==p] for k,v in arrays.items()} for p in np.unique(names)}


def from_bank(base, plans, details, *, source, neighbor_count=16, base_mix=.15, source_mix=.75, dur_mix=0.):
    bank = load_bank(source)
    out = base.copy()
    spoken = [p for p in plans if not p.get("is_pause")]
    assert len(spoken) == len(details)
    names = [raw_phone(ph["arpabet"]) for ph in details]
    natural_level = np.median(log_level(base.log_env[base.voiced]))
    frame_count = len(base.voiced)
    frame_durations = np.ones(frame_count)
    good = np.flatnonzero(base.voiced)
    pitch_line = np.interp(np.arange(frame_count), good, np.log(base.f0_hz[good]))
    used = np.zeros(frame_count, dtype=bool)
    for i,(name,p) in enumerate(zip(names,spoken)):
        a,b = p["start_fr"],p["end_fr"]
        if name not in bank or b<=a:
            continue
        c = bank[name]
        pre = names[i-1] if i and float(spoken[i-1].get("pause_after_ms",0)) < 25 else "SIL"
        nex = names[i+1] if i+1<len(names) and float(p.get("pause_after_ms",0)) < 25 else "SIL"
        adjacent_cost = (c["prev"] != pre).astype(float) + (c["nex"] != nex).astype(float)
        adjacent_cost += np.array([CLASSES.get(x, -1) != CLASSES.get(pre, -1) for x in c["prev"]]) * .85
        adjacent_cost += np.array([CLASSES.get(x, -1) != CLASSES.get(nex, -1) for x in c["nex"]]) * .85
        difference = abs(np.log(c["durations"]/(b-a)))
        cost = adjacent_cost + .8*difference
        count = min(len(cost), neighbor_count)
        keep = np.argpartition(cost, count-1)[:count]
        w = np.exp(-(cost[keep]-min(cost[keep]))/.85)
        w /= w.sum()
        controls = np.tensordot(w, c["controls"][keep], axes=1)
        u = np.clip((np.arange(b-a)+.5)/(b-a)*PHASES-.5,0,PHASES-1)
        lo, hi = u.astype(int), np.ceil(u).astype(int)
        f = u[:,None] - lo[:,None]
        mapped = controls[lo]*(1-f)+controls[hi]*f
        env = cep_to_log_env(mapped[:, :80]) + natural_level
        out.log_env[a:b] = base_mix*base.log_env[a:b] + (1.-base_mix)*env
        out.bap[a:b] = (1-source_mix)*base.bap[a:b] + source_mix*np.clip(mapped[:, 80:86], .001,.999)
        if source_mix > .5:
            voiced = ((1-source_mix)*base.voiced[a:b] + source_mix*mapped[:,86]) >= .5
            out.voiced[a:b] = voiced
            logpitch = .65*pitch_line[a:b]+.35*mapped[:,87]
            out.f0_hz[a:b] = np.where(voiced, np.exp(logpitch), 0.)
        duration = w @ np.log(c["durations"][keep])
        frame_durations[a:b] = np.clip(np.exp(dur_mix*(duration - np.log(b-a))),.45,2.2)
        used[a:b] = True
    if used.any():
        out.log_env[used] = gaussian_filter1d(out.log_env, .7, axis=0)[used]
    if dur_mix:
        times = np.cumsum(frame_durations) - .5*frame_durations
        n = max(1, round(frame_durations.sum()))
        positions = np.interp(np.arange(n)+.5, times, np.arange(frame_count))
        out = retime(out, positions, n*HOP)
    return out


CONFIGS = {
    "base": None,
    "old_fullbank_cal": dict(source="fullbank_cal"),
    "fit_context": dict(source="fit_context", strength=1., level_strength=.7),
    "fit_context_soft": dict(source="fit_context", strength=.7, level_strength=.7),
    "internal": dict(source="internal"),
    "merlin": dict(source="merlin"),
    "merlin_shape": dict(source="merlin", source_mix=0.),
    "merlin_timing": dict(source="merlin", dur_mix=.9),
    "merlin_crisp": dict(source="merlin", neighbor_count=5, base_mix=.08, dur_mix=.6),
    "merlin_mean": dict(source="merlin", neighbor_count=48, base_mix=.05, dur_mix=.7),
    "merlin_mix": dict(source="merlin", neighbor_count=32, base_mix=.38, dur_mix=.6),
    "alignment_delta": dict(source="alignment_delta", blend=.6),
}


def score_one(job):
    rec, seed, policy, keep_audio = job
    ctrl, plans = native_input(rec["text"], seed)
    details = plan_en_v2(rec["text"])["phones"]
    generated = {}
    for name, options in policy.items():
        if options is None:
            candidate = ctrl
        elif options["source"] == "fit_context":
            model = Calibration.load(OUT/"context_model.npz")
            candidate = fitted_context_control(rec["text"], ctrl, plans, model, strength=options["strength"],
                                               level_strength=options["level_strength"])
        elif options["source"] in ("fullbank_cal", "alignment_delta"):
            candidate = calibrated_context_control(rec["text"], ctrl, plans, Calibration.load(OUT/"model.npz"))
            if options["source"]=="alignment_delta":
                left = from_bank(ctrl, plans, details, source="internal", neighbor_count=48)
                right = from_bank(ctrl, plans, details, source="merlin", neighbor_count=48)
                candidate.log_env += options["blend"]*np.clip(right.log_env-left.log_env, -1.7, 1.7)
        else:
            candidate = from_bank(ctrl, plans, details, **options)
        wav = normalized(synthesize_larynx_v2(candidate, seed=seed))
        generated[name] = metric_features(wav)
        if keep_audio:
            (ROOT/(rec["id"]+"_"+name+".wav")).write_bytes(encode_wav_bytes(wav))
    reference = read_ref(rec)
    if keep_audio:
        (ROOT/(rec["id"]+"_recording.wav")).write_bytes(encode_wav_bytes(reference))
    real = metric_features(reference)
    def variation(values):
        return dict(band_variation_db=float(np.sqrt(values.var(axis=0).mean())),
                    frame_step_db=float(np.median(np.sqrt(np.mean(np.diff(values, axis=0)**2, axis=1)))),
                    mean_shape_error_db=float(np.sqrt(np.mean((real.mean(axis=0)-values.mean(axis=0))**2))))
    return dict(uid=rec["id"], text=rec["text"], seed=seed,
                scores_db={k: float(_dtw_mean_l2(real, v)/np.sqrt(MEL_BANDS)) for k,v in generated.items()},
                variation={k: variation(v) for k,v in {"recording":real, **generated}.items()})


def evaluate(stage, workers):
    _, dev, test = dataset()
    previous = json.loads((EXP_DIR/"samples/native_lj_base_floor/scores.json").read_text("utf8"))
    old_seeds = {r["uid"]:r["seed"] for r in previous["rows"]}
    signature = {file.name:hashlib.sha256(file.read_bytes()).hexdigest() for file in
                 (ROOT/"merlin.npz", ROOT/"internal.npz", OUT/"context_model.npz", OUT/"model.npz")}
    if stage=="dev":
        records, configs = dev, CONFIGS
    else:
        frozen = json.loads((ROOT/"dev.json").read_text("utf8"))
        assert frozen["model_sha256"] == signature
        best = frozen["best"]
        records, configs = test, {"base":None, best:frozen["configs"][best]}
    jobs = [(r, old_seeds.get(r["id"],SEED+100+i), configs, stage=="test" and i<2)
            for i,r in enumerate(records)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(score_one, jobs))
    means = {k: float(np.mean([r["scores_db"][k] for r in rows])) for k in configs}
    best = min(means, key=means.get) if stage=="dev" else best
    gains = np.array([r["scores_db"]["base"]-r["scores_db"][best] for r in rows])
    boot = np.random.default_rng(SEED).choice(gains, size=(5000,len(rows)),replace=True).mean(axis=1)
    summary = dict(mean_drop=float(gains.mean()), improved=int((gains>0).sum()),
                   median_drop=float(np.median(gains)), mean_drop_ci95=np.quantile(boot,[.025,.975]).tolist())
    write_json(ROOT/(stage+".json"), dict(means_db=means,best=best,configs=configs,rows=rows,
                          paired_summary=summary, model_sha256=signature))
    print(stage, means, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "build", "dev", "test"))
    parser.add_argument("--train", type=int, default=144)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    records = train_order()[:args.train]
    if args.stage == "cache":
        (ROOT/"frames").mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,_ in enumerate(pool.map(extract, records, chunksize=2),1):
                if i % 50 == 0:
                    print("frames", i, flush=True)
    elif args.stage == "build":
        build(records)
    else:
        evaluate(args.stage, args.workers)


if __name__ == "__main__":
    main()

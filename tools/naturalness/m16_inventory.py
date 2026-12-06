"""How close can the recorded vowel-parameter inventory get with known target controls?"""

from collections import defaultdict

import numpy as np

from exp_20_pybot_larynx import N_BINS, N_CEP
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep

from .m14_ruler import decode
from .m15_lj import align, analyze, load_aligner, speech_file
from .m15_lj_data import DB_PER_NEPER, N_KNOTS, write_json
from .m16_spectral_model import contexts, measure_training
from .m16_study import OUT, freeze, frozen_model


SCALE = DB_PER_NEPER / np.sqrt(N_BINS)
POOL_SIZE = 32


def adjacent(v):
    return tuple(next(k for k in v.features if k.startswith(edge)) for edge in ("left=", "right="))


def spectral_distance(spectra, target):
    return np.sqrt(np.mean(np.sum((spectra - target) ** 2, axis=-1), axis=-1)) * SCALE


def run(root=OUT):
    split = freeze(root)
    model, info = frozen_model(root)
    samples, names, labels, _ = measure_training(split["fit_ids"])
    buckets = defaultdict(list)
    for i, symbol in enumerate(names):
        buckets[symbol].append(i)
    bank = {symbol: (samples[ids, :, 1:], np.asarray([labels[j].stress for j in ids]),
                     np.asarray([adjacent(labels[j]) for j in ids])) for symbol, ids in buckets.items()}
    aligner = load_aligner()
    sentence_rows = []
    for case in split["heldout"]:
        source = decode(speech_file(case["id"]))
        real = analyze(source)
        phones = plan_en_v2(case["text"])["phones"]
        spans = align(aligner, source, real, phones)
        entries = list(contexts(phones))
        direct, _ = model.predict(entries)
        cep = log_env_to_cep(real.log_env, n_cep=N_CEP)[:, 1:]
        errors = []
        for i, (name, v) in enumerate(entries):
            a, b = spans[v.phone]
            if name not in bank or b-a < N_KNOTS or real.voiced[a:b].mean() < .70:
                continue
            edges = np.arange(N_KNOTS+1) * (b-a) // N_KNOTS
            target = np.stack([cep[a+s:a+t].mean(axis=0) for s, t in zip(edges, edges[1:])])
            values, stress, neighbors = bank[name]
            left, right = adjacent(v)
            costs = 2. * (neighbors[:, 0] != left) + 2. * (neighbors[:, 1] != right) + (stress != v.stress)
            index = np.argsort(costs, kind="stable")[:POOL_SIZE]
            candidates = spectral_distance(values, target)
            errors.append({"predict": float(spectral_distance(direct[i, :, 1:], target)),
                           "oracle_same_vowel": float(np.min(candidates)),
                           "oracle_context_32": float(np.min(candidates[index]))})
        if not errors:
            raise ValueError(f"No voiced vowels in {case['id']} for inventory comparison")
        sentence_rows.append({"id": case["id"], "vowels": len(errors),
                              "db": {k: float(np.mean([r[k] for r in errors])) for k in errors[0]}})
    summary = {k: float(np.mean([row["db"][k] for row in sentence_rows])) for k in sentence_rows[0]["db"]}
    write_json(root / "inventory.json", {"model_sha256": info["model_sha256"],
                                         "scope": "Distances to known five-bin reference envelopes before DSP; reference selects the oracle curves.",
                                         "pool_size": POOL_SIZE, "mean_db": summary, "rows": sentence_rows})
    print(summary, flush=True)


if __name__ == "__main__":
    run()

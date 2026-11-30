"""Development comparison of lexical-context phone envelope trajectories on LJSpeech."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from exp_20_pybot_larynx.clone.lj_context_templates import context_control
from exp_20_pybot_larynx.clone.lj_spectral_calibration import Calibration, MEL_BANDS, native_input
from exp_20_pybot_larynx.clone.probe_lj_spectral_calibration import (
    OUT, dataset, metric_features, normalized, read_ref, write,
)
from exp_20_pybot_larynx.clone.probe_native_lj_base_floor import SEED
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import _dtw_mean_l2


CONFIGS = {
    "calibrated": None, "single": (1, .15, .7, .1),
    "six": (6, .25, .6, .25), "average": (24, .15, .8, .1),
    "mixed": (10, .55, .45, .6),
    "average_source": (24, .15, .8, .1), "average_cal": (24, .15, .8, .1),
    "source_cal": (24, .15, .8, .1),
}


def score(job):
    item, seed, configs = job
    ctrl, plans = native_input(item["text"], seed)
    model = Calibration.load(OUT/"model.npz")
    current = model.correct(ctrl, plans, strength=1., level_strength=.7)
    generated = {}
    for name in configs:
        if name == "calibrated":
            candidate = current
        else:
            k, fraction, source, level = CONFIGS[name]
            candidate = context_control(item["text"], ctrl, plans, k=k, keep_fine=fraction,
                                        mix_source=source, keep_level=level,
                                        predict_source=name in ("average_source", "source_cal"))
            if name.endswith("_cal"):
                candidate.log_env += .75*(current.log_env - ctrl.log_env)
        generated[name] = metric_features(normalized(synthesize_larynx_v2(candidate, seed=seed)))
    reference = metric_features(read_ref(item))
    return dict(uid=item["id"], seed=seed, scores_db={name: _dtw_mean_l2(reference, v)/np.sqrt(MEL_BANDS)
                                                     for name,v in generated.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    _, dev, _ = dataset()
    jobs = [(r, SEED+100+i, list(CONFIGS)) for i,r in enumerate(dev)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(score, jobs))
    means = {k: float(np.mean([r["scores_db"][k] for r in rows])) for k in CONFIGS}
    write("context_dev.json", dict(means_db=means, configs=CONFIGS, rows=rows))
    print(means, flush=True)


if __name__ == "__main__":
    main()

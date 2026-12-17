"""Reproduce the offline paired readout, with synthesis and each judge in separate processes."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import wave

from tools.naturalness.cyber_r3.common import REPO, DEFAULT_OUT as R3
from tools.naturalness.cyber_r4.corpus import OUT as R4
from tools.naturalness.cyber_r4.run import environment

from .corpus import BASE, CLONE, FRESH, NATIVE, PROOF, SETS
from .freeze import verify
from .release_data import READERS, VARIANTS, VOICES, grid

STAGES = ("render", "score", "extended", "report")
CORPORA = (*SETS, "scenes")
EVALUATE = "tools.naturalness.cyber_r4.evaluate"


def invoke(kind, module, *args):
    env = environment(kind)
    env["NUMEXPR_NUM_THREADS"] = "1"
    cmd = [sys.executable, "-B", "-u", "-m", module, *map(str, args)]
    print(f"[{kind}] {subprocess.list2cmdline(cmd)}", flush=True)
    subprocess.run(cmd, env=env, cwd=REPO, check=True)


def jobs(names, variants):
    """Previous R4 files are immutable inputs. Only rebuild the fresh R4 prompts."""
    return [(n, v) for v in variants for n in names if v not in BASE or n == FRESH]


def batches(todo):
    """Reuse one bank and one set of enrollments across matching corpus lists."""
    groups = {}
    for arm in VARIANTS:
        names = tuple(n for n, v in todo if v == arm)
        if names:
            key = ("native" if arm in READERS else "clones", names)
            groups.setdefault(key, []).append(arm)
    return groups


def pending(out, previous, prior, work):
    for name, arm in work:
        try:
            grid(out, previous, prior, name, arm)
        except (OSError, ValueError, KeyError, TypeError, EOFError, wave.Error):
            yield name, arm
        else:
            print(f"Verified {name}_{arm}", flush=True)


def run(
    phase, *, out=PROOF, previous=R4, prior=R3, sets=CORPORA, variants=VARIANTS, workers=1, force=False
):
    if phase not in (*STAGES, "all"):
        raise ValueError(phase)
    if not 1 <= workers <= 6:
        raise ValueError("Use between 1 and 6 independent CPU workers")
    if phase in {"report", "all"} and (set(sets) != set(CORPORA) or set(variants) != set(VARIANTS)):
        raise ValueError("A final report requires the complete grid")
    stages = STAGES if phase == "all" else (phase,)
    work = jobs(sets, variants)
    if not work:
        raise ValueError("R4 controls on earlier texts are read directly from the prior release")
    if FRESH in sets:
        print("Frozen inputs", verify(), flush=True)
    loc = ("--out", out, "--prior", prior)
    if "render" in stages:
        todo = work if force else list(pending(out, previous, prior, work))
        for (mode, names), arms in batches(todo).items():
            invoke("runtime", __package__ + ".render", mode, *loc, "--sets", *names, "--variants", *arms)
    if not ({"score", "extended", "report"} & set(stages)):
        return
    for name, arm in work:
        grid(out, previous, prior, name, arm)
    if "score" in stages:
        for subset in (READERS, VOICES):
            keys = [f"{n}_{v}" for n, v in work if v in subset]
            if not keys:
                continue
            invoke("check", EVALUATE, "checks", *keys, "--out", out)
            invoke("quality", EVALUATE, "quality", *keys, "--out", out)
            if subset == VOICES:
                invoke("quality", EVALUATE, "w2v", *keys, "--out", out)
    if "extended" in stages:
        details = [(n, v) for n, v in work if n in ("dev10", FRESH)]
        if details:
            keys = [f"{n}_{v}" for n, v in details]
            invoke("quality", EVALUATE, "physics", *keys, "--out", out)
            # Preserve one fixed schedule of five crops per clip. Parallelize across groups only.
            loads = [0] * workers
            tasks = [[] for _ in loads]
            for n, v in sorted(details, key=lambda pair: (pair[1] in READERS, pair[0] != FRESH)):
                j = loads.index(min(loads))
                tasks[j].append(f"{n}_{v}")
                loads[j] += (36 if n == FRESH else 10) * (1 if v in READERS else 4)

            def score(group):
                invoke("quality", EVALUATE, "mos", *group, "--out", out)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(score, filter(bool, tasks)))
    if "report" in stages:
        invoke("runtime", __package__ + ".report", *loc, "--previous", previous)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=(*STAGES, "all"))
    p.add_argument("--out", type=Path, default=PROOF)
    p.add_argument("--prior", type=Path, default=R3)
    p.add_argument("--previous", type=Path, default=R4)
    p.add_argument("--sets", nargs="+", choices=CORPORA, default=CORPORA)
    p.add_argument("--variants", nargs="+", choices=(*NATIVE, *CLONE, *BASE), default=VARIANTS)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=1, help="Parallel CPU MOS judges")
    p.add_argument("--force", action="store_true", help="Regenerate complete audio groups as well")
    args = p.parse_args()
    if len(set(args.sets)) != len(args.sets) or len(set(args.variants)) != len(args.variants):
        p.error("Specify each prompt list and voice option at most once")
    for k in ("out", "previous", "prior"):
        setattr(args, k, getattr(args, k).resolve())
    run(**vars(args))

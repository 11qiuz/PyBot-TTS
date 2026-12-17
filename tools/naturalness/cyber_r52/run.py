"""Verify pinned inputs, render the paired grids, and run isolated evaluators."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.naturalness.cyber_r5.run import EVALUATE, invoke

from .corpus import ARMS, CLONE, DETAILED, NATIVE, OUT, SETS, grid, schedule
from .freeze import verify

STAGES = ("render", "checks", "quality", "w2v", "physics", "mos", "report")
RENDER = "tools.naturalness.cyber_r52.render"


def partition(work, workers):
    """Distribute entire manifest groups. Keep each file owned by just one process."""
    slots = [[] for _ in range(min(len(work), workers))]
    effort = [0] * len(slots)
    sizes = {item: len(schedule(*item)) for item in work}
    for item in sorted(work, key=sizes.get, reverse=True):
        target = effort.index(min(effort))
        slots[target].append("_".join(item))
        effort[target] += sizes[item]
    return slots


def _parallel(calls):
    if calls:
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            futures = [pool.submit(invoke, *call) for call in calls]
            for job in futures:
                job.result()


def _synthesis(out, names, arms, workers):
    # Avoid loading several independent copies of the acoustic bank by default.
    if workers == 1:
        for group in (NATIVE, CLONE):
            chosen = [a for a in arms if a in group]
            if chosen:
                invoke("runtime", RENDER, "--out", out, "--names", *names, "--arms", *chosen)
    else:
        calls = [("runtime", RENDER, "--out", out, "--names", *names, "--arms", a) for a in arms]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(invoke, *call) for call in calls]
            for job in jobs:
                job.result()


def execute(stages, names=SETS, arms=ARMS, out=OUT, workers=1):
    if not 1 <= workers <= 8:
        raise ValueError("Expected one to eight independent workers")
    if "report" in stages and (set(names) != set(SETS) or set(arms) != set(ARMS)):
        raise ValueError("The report requires all corpora and arm settings")
    if any(not seq or len(set(seq)) != len(seq) for seq in (stages, names, arms)):
        raise ValueError("Empty or duplicate stage, corpus or setting")
    version = verify()
    if "render" in stages:
        _synthesis(out, names, arms, workers)
    work = [(name, arm) for arm in arms for name in names]
    for name, arm in work:
        grid(out, name, arm, version)
    for stage in STAGES[1:-1]:
        if stage not in stages:
            continue
        items = work
        if stage == "w2v":
            items = [(n, a) for n, a in work if a in CLONE]
        if stage in ("mos", "physics"):
            items = [(n, a) for n, a in work if n in DETAILED]
        if stage == "checks":
            # A single ASR process at a time, with a clean environment per task.
            for group in (NATIVE, CLONE):
                keys = [f"{n}_{a}" for n, a in items if a in group]
                if keys:
                    invoke("check", EVALUATE, stage, *keys, "--out", out)
        else:
            count = workers if stage in ("mos", "physics") else 1
            _parallel(
                [
                    ("quality", EVALUATE, stage, *keys, "--out", out)
                    for keys in partition(items, count)
                ]
            )
    if "report" in stages:
        invoke("runtime", "tools.naturalness.cyber_r52.report", "--out", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", nargs="+", choices=STAGES)
    p.add_argument("--names", choices=SETS, default=SETS, nargs="+")
    p.add_argument("--arms", choices=ARMS, default=ARMS, nargs="+")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    execute(a.stages, a.names, a.arms, a.out, a.workers)


if __name__ == "__main__":
    main()

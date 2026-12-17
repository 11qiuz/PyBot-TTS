"""W40a storage fix. Convert scalar frame positions to Python types before JSON export."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream
from ..c0_dynamics.corpus import read, save
from . import dental_fit as df
from .freeze import lock


def native(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: native(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [native(v) for v in x]
    return x


def verify(record=False):
    return lock(
        "dental_cache",
        {"a": df.verify()},
        ("dental_cache",),
        record=record,
        observed=df.MODEL.exists() or df.TABLE.exists() or (df.ROOT / "rows.json").exists(),
    )


def run(report, workers):
    tag = df.verify()
    path = df.ROOT / "rows.json"
    if not path.exists() and not report:
        records = []
        ledger = read(df.dt.INDEX)
        for group in stream(df.extract, ledger["items"], workers):
            records.extend(native(group))
        save(path, dict(version=tag, items=records))
    df.run(tag, workers, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(verify(a.task == "record"), flush=True)
    if a.task in ("run", "report"):
        run(a.task == "report", a.workers)

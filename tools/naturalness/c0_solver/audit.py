"""Reconstruct S1 statistics from the per-sentence exports, without using the fitting loop."""

from __future__ import annotations
import csv
from collections import defaultdict
import numpy as np

from ..c0_dynamics.corpus import read, SPEAKERS
from ..c0_prediction.corpus import DOCS as P6
from . import study
from .corpus import DOCS, rows, verify

META = ["corpus", "speaker", "uid", "arm", "sites"]
POSITIVE = {"witness", "same_dry", "other_dry"} | {
    f"{case}_{mode}{steps}"
    for case in ("same", "other")
    for mode in ("plain", "free")
    for steps in (22, 66)
}
REAL = {
    f"{case}_{mode}{steps}"
    for case in ("mix", "full", "pred")
    for mode in ("plain", "free", "diag", "rank")
    for steps in (22, 66)
    if (case, mode) != ("pred", "free")
}


def near(actual, expected):
    if not np.isfinite([actual, expected]).all() or abs(actual - expected) > 1.0e-9:
        raise ValueError(f"Wrong numerical result {actual} vs {expected}")


def check_case(arm, z):
    n = int(z["steps"])
    if n != z["steps"] or n < 0:
        raise ValueError("Invalid optimizer budget")
    if arm.endswith("dry") or arm == "witness":
        if n != 0:
            raise ValueError("Optimized the no-solve controls")
    elif not 1 <= n <= int(arm[-2:]):
        raise ValueError("Wrong number of steps")
    if not np.isfinite(list(z.values())).all():
        raise ValueError("Nonfinite result")
    if (
        min(z[k] for k in ("q_raw", "r", "s", "power", "m", "loss")) < 0
        or z["loss"] > z["regular"] + 1e-11
    ):
        raise ValueError("Invalid nonnegative objective")
    if arm == "witness" and any(z[k] != 0.0 for k in ("q_raw", "r", "s", "power", "m")):
        raise ValueError("No exact forward construction")
    for method in ("cm", "ac"):
        key = method + "_"
        if key + "mismatch" in z:
            rates = [z[key + k] for k in ("lost", "extra", "gross")]
            if min(rates) < 0 or sum(rates) > 1.0 + 1e-12:
                raise ValueError("Invalid confusion matrix")
            near(sum(rates), z[key + "mismatch"])


def previous():
    table = {}
    with (P6 / "order.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] not in ("oo", "pp"):
                continue
            arm = {"oo": "mix_plain22", "pp": "pred_plain22"}[row["arm"]]
            key = (row["speaker"], row["uid"], arm)
            if key in table:
                raise ValueError("Duplicate P6 baseline")
            table[key] = row
    if len(table) != 144:
        raise ValueError("Incomplete P6 baseline")
    return table


def same(a, b):
    for k in ["q_reference", "repeat1", "repeat3", "fine", "motion", "cm_mismatch", "ac_mismatch"]:
        near(a[k], float(b["achieved" if k == "q_reference" else k]))


def check_panel(name, tag, items):
    is_real = name == "real"
    primary = study.REAL if is_real else study.PLANTED
    arms = REAL if is_real else POSITIVE
    table = read(DOCS / (name + ".json"))
    if (
        table["version"] != tag
        or table["count"] != 72
        or table["matched"] != 144
        or table["primary"] != [["train", *t] for t in primary]
        or set(table["scores"]) != arms
    ):
        raise ValueError("Unexpected S1 summary")
    order = [(s, r["uid"]) for s in SPEAKERS for r in items if r["sp"] == s]
    if len(set(order)) != 72 or any(sum(t == s for t, _ in order) != 12 for s in SPEAKERS):
        raise ValueError("Wrong registered utterances")
    old = previous() if is_real else {}
    fields = list(next(iter(table["scores"].values())))
    if len(set(fields)) != len(fields):
        raise ValueError("Duplicate metric")
    cases = {}
    sizes = defaultdict(set)
    with (DOCS / (name + ".csv")).open(encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != META + fields:
            raise ValueError("Wrong CSV header")
        for fold, sp, uid, arm, sites, *values in reader:
            key = (sp, uid, arm)
            if fold != "follow" or key in cases or arm not in arms:
                raise ValueError("Invalid case")
            x = list(map(float, values))
            z = dict(zip(fields, x, strict=True))
            check_case(arm, z)
            if key in old:
                baseline = old.pop(key)
                same(z, baseline)
                near(int(sites), int(baseline["sites"]))
            cases[key] = x
            sizes[(sp, uid)].add(int(sites))
    if (
        old
        or set(cases) != {(s, u, a) for s, u in order for a in arms}
        or any(len(v) != 1 or min(v) <= 0 for v in sizes.values())
        or sum(min(v) for v in sizes.values()) != table["sites"]
    ):
        raise ValueError("Missing cell or position count")
    rng = np.random.default_rng(16122026)
    boot = (
        np.column_stack([rng.multinomial(12, [1.0 / 12] * 12, size=10000) for _ in SPEAKERS]) / 72
    )
    checked = set()

    def confirm(x, summary, left, right=None):
        if set(summary) != set(fields):
            raise ValueError("Inconsistent measurements")
        for j, key in enumerate(fields):
            values = x[:, j]
            d = summary[key]
            near(values.mean(), d["mean"])
            near(int(np.count_nonzero(values < 0)), d["negative"])
            for s, v in zip(SPEAKERS, values.reshape(6, 12), strict=True):
                near(v.mean(), d["by_speaker"][s])
            item = (left, right, key)
            if item in primary:
                checked.add(item)
                tail = 0.025 / len(primary)
                low, high = np.quantile(boot @ values, [tail, 1 - tail])
                near(low, d["lo"])
                near(high, d["hi"])
                near(1 - 2 * tail, d["coverage"])

    arrays = {a: np.array([cases[s, u, a] for s, u in order]) for a in arms}
    for a, x in arrays.items():
        confirm(x, table["scores"][a], a)
        if a.endswith("66"):
            column = "loss" if "free" in a else "regular" if "plain" in a else None
            if column:
                j = fields.index(column)
                if np.max(x[:, j] - arrays[a[:-2] + "22"][:, j]) > 1.0e-9:
                    raise ValueError("Ordinary objective increased with additional iterations")
    for pair, summary in table["contrasts"].items():
        a, b = pair.split("-")
        confirm(arrays[a] - arrays[b], summary, a, b)
    if checked != set(primary):
        raise ValueError("Wrong registered intervals")
    return len(cases), len(checked)


def validate():
    tag = verify()
    counts = [check_panel(k, tag, rows()) for k in ("positive", "real")]
    if counts != [(792, 8), (1584, 20)]:
        raise ValueError("Incomplete S1 matrix")
    print("S1: checked 2,376 rows, 28 primary intervals, 144 repeated P6 results")
    return tag


if __name__ == "__main__":
    validate()

"""Join the sealed judges on content hashes and export acoustic and text evidence."""

from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import io
from pathlib import Path
import numpy as np
from . import registry as reg, study as st, judge

MODELS = judge.MODELS
DOC = st.DOCS / "results"


def center(v):
    u = np.asarray(v, dtype=np.float64).mean(axis=0)
    if u.ndim != 1 or not np.isfinite(u).all() or np.linalg.norm(u) < 1.0e-9:
        raise ValueError("Invalid speaker average")
    return u / np.linalg.norm(u)


def certificate(panel, g):
    d = st.read(judge.receipt(panel, g))
    if d["version"] != st.read(st.DOCS / "judge-lock.json")["sha256"] or d["source"] != st.sha(
        reg.path(panel)
    ):
        raise ValueError("Unconfirmed scorer")
    return d


def load(panel):
    rows = reg.inputs(panel)
    h = st.read(st.DOCS / "judge-lock.json")["sha256"]
    vectors = defaultdict(dict)
    prediction = {}
    for g in judge.GROUPS:
        hashes = certificate(panel, g)["results"]
        required = {r["sha256"] for r in rows if g != "cer" or r["panel"] != "real"}
        if set(hashes) != required:
            raise ValueError("Incomplete scoring group")
        for k, digest in hashes.items():
            p = judge.packet(g, h, k)
            if st.sha(p) != digest:
                raise ValueError("Modified observation")
            v = judge.embed(p, g)
            if g == "cer":
                prediction[k] = v
            else:
                vectors[k].update(v)
    if any(
        {m: len(a) for m, a in d.items()} != {"ecapa": 192, "campp": 192, "wavlm": 256}
        for d in vectors.values()
    ):
        raise ValueError("Unexpected feature size")
    return rows, vectors, prediction


def targets(rows, vectors):
    groups = defaultdict(list)
    for r in rows:
        if r["panel"] == "real":
            groups[r["sp"], r["arm"]].append(r["sha256"])
    centroids = {
        (sp, role, m): center([vectors[k][m] for k in ids])
        for (sp, role), ids in groups.items()
        for m in MODELS
    }
    return groups, centroids


def identity(r, vectors, centroids):
    sp = r["sp"]
    result = {}
    for m in MODELS:
        p = vectors[r["sha256"]][m]
        for role in reg.MARGINS:
            if (sp, role, m) in centroids:
                result[m + "_" + role] = float(p @ centroids[sp, role, m])
        impostors = {
            name: float(p @ centroids[name, "prompt", m]) for name in reg.VOICES if name != sp
        }
        best = max(impostors, key=impostors.get)
        result[m + "_impostor"] = best
        result[m + "_other"] = impostors[best]
        result[m + "_margin"] = result[m + "_prompt"] - impostors[best]
        result[m + "_own_first"] = int(result[m + "_margin"] > 0)
        result[m + "_other_mean"] = float(np.mean(list(impostors.values())))
    return result


def enrich(panel, inputs, vectors, prediction):
    from tools.judge.judge_cli import _edit_distance
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cer_text

    a = st.read(st.DOCS / (panel + "-acoustics.json"))
    if a["source"] != st.sha(reg.path(panel)) or a["code"] != st.sha(st.HERE / "acoustic.py"):
        raise ValueError("Different signals")
    _, centroids = targets(inputs, vectors)
    out = []
    for r in inputs:
        if r["panel"] == "real":
            continue
        k = r["sha256"]
        original = normalize_zh_cer_text(r["text"])
        predicted = normalize_zh_cer_text(prediction[k])
        if not original:
            raise ValueError("Empty reference")
        entry = dict(
            **r,
            prediction=prediction[k],
            n=len(original),
            edits=_edit_distance(original, predicted),
            **identity(r, vectors, centroids),
            **a["signals"][k],
        )
        if panel == "bank":
            import re

            t = re.sub("[^一-鿿0-9]", "", r["text"])
            flag = a["text_matches"][t]
            if any(
                flag[key] != r[u]
                for key, u in (
                    ("identifier", "train_id"),
                    ("registry", "registry"),
                    ("full", "train_text"),
                )
            ):
                raise ValueError("Bank flag changed")
        out.append(entry)
    return out


def replication(rows):
    group = st.read(st.R3 / "checks/F5_Direct.json")
    prior = {"f5": [r for r in group["rows"] if r["sp"] == "welt"], "r52": []}
    for key in reg.CORPORA:
        d = st.read(st.R52 / "checks" / (key + "_Calibrated.json"))
        if (
            d["backend"] != list(judge.BACKEND)
            or d["reference_sha256"] != group["reference_sha256"]
        ):
            raise ValueError("Incompatible published checks")
        prior["r52"].extend(v for v in d["rows"] if v["sp"] == "welt")
    out = []
    for arm, entries in prior.items():
        current = {r["uid"]: r for r in rows if r["target"] == "welt" and r["arm"] == arm}
        if len(current) != len(entries):
            raise ValueError("No archived counterpart")
        for old in entries:
            new = current[old["uid"]]
            if any(old[k] != new[k] for k in ("sha256", "text", "n")):
                raise ValueError("Historical identity mismatch")
            q = dict(
                arm=arm,
                uid=old["uid"],
                n=old["n"],
                before=old["edits"],
                after=new["edits"],
                different_prediction=int(old["prediction"] != new["prediction"]),
                previous_text=old["prediction"],
            )
            for k in ("ecapa", "campp"):
                for role, prefix in (("prompt", ""), ("ind", "ind_")):
                    q[k + "_" + role] = new[k + "_" + role] - old[prefix + k]
            out.append(q)
    return out


def table(items):
    raw = io.StringIO(newline="")
    names = list(dict.fromkeys(k for r in items for k in r))
    if not names:
        raise ValueError("Empty output")
    writer = csv.DictWriter(raw, names, lineterminator="\n")
    writer.writeheader()
    for row in items:
        out = {}
        for k, v in row.items():
            if isinstance(v, (np.number, float)) and not np.isfinite(v):
                raise ValueError("Nonfinite result " + k)
            if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
                v = "'" + v
            out[k] = v
        writer.writerow(out)
    return raw.getvalue().encode("utf-8-sig")


def write(panel):
    q, v, p = load(panel)
    data = enrich(panel, q, v, p)
    if panel == "main":
        diffs = replication(data)
        st.store(DOC / "historical-differences.csv", table(diffs))
        print(
            "replicated",
            len(diffs),
            "max deviation",
            max(
                abs(t[k])
                for k in ("ecapa_prompt", "campp_prompt", "ecapa_ind", "campp_ind")
                for t in diffs
            ),
            "different recognitions",
            sum(t["different_prediction"] for t in diffs),
            flush=True,
        )
    st.store(DOC / (panel + "-utterances.csv"), table(data))
    st.save(
        st.CACHE / "measures" / (panel + ".json"),
        dict(code=st.sha(Path(__file__).resolve()), data=data),
    )
    print(panel, len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=reg.PANELS)
    write(p.parse_args().panel)

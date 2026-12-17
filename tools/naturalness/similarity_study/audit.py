"""Re-audit the frozen input files, selected statistics, published files and links."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import re
import numpy as np
import soundfile as sf

from . import study as st, judge as ju, registry as reg

CODA = st.REPO / "docs/coda_study"
Y = st.OUT.parent / "PyBotTTS-Coda"
B = st.DOCS / "results"
CACHE = st.CACHE.parent / "coda_study"
OLD = "a8810cea80412d7ee99d9dcec5940d0aedc06b128c6865135e17eed6f31ed772"


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


@lru_cache(None)
def hashfile(p):
    need(p.resolve() == p and p.is_file(), p)
    return st.sha(p)


def matches(p, h):
    need(hashfile(p) == h, "Digest mismatch " + str(p))


def locks():
    matches(st.STAGE, st.PIN)
    matches(st.OUT.parent / "PyBotTTS-Segments/PyBotTTS-Segments-W79d.zip", OLD)
    receipts = {}
    all_files = {}
    for home in (CODA, st.DOCS):
        for p in sorted(home.glob("*-lock.json")):
            data = st.read(p)
            raw = data["inputs"]
            if home == CODA:
                token = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
                files = raw
            else:
                token = st.token(raw)
                files = raw["files"]
            need(token == data["sha256"], p)
            for name, h in files.items():
                if (
                    p.name == "listener-lock.json"
                    and name == "PyBot-TTS/tools/naturalness/coda_study/listener.py"
                ):
                    # Only the failed first attempt used the pre-correction source.
                    name = st.rel(CODA / "attempts/listener.py.txt")
                if name in all_files:
                    need(all_files[name] == h, "Conflicting locks " + name)
                all_files[name] = h
                matches(st.checked(st.WORK, name), h)
            receipts[st.rel(p)] = dict(count=len(files), sha256=hashfile(p))
    for sp, h in st.read(st.DOCS / "synthesis-lock.json")["inputs"]["external"].items():
        matches(st.local_path(sp), h)
    return dict(locks=receipts, files=len(all_files), prior=OLD, parent=st.PIN)


def audio(p, h):
    matches(p, h)
    z, sr = sf.read(p)
    need(
        sr == 24000
        and z.ndim == 1
        and sf.info(p).subtype == "PCM_24"
        and np.isfinite(z).all()
        and 0.0001 < abs(z).max() < 1,
        p,
    )
    return len(z)


def coda():
    records = {}
    for nm in ("trail", "gate", "restore", "upstream", "schedule", "randomness", "condition"):
        raw = st.read(CODA / (nm + ".json"))["cases"]
        for key, item in raw.items():
            ext, h = (".json", item) if nm != "upstream" else (".npz", item["file"])
            p = CACHE / nm / (key + ext)
            if h is None:
                need(nm == "upstream" and not p.exists(), key)
            else:
                matches(p, h)
        records[nm] = len(raw)
    scenes = st.read(CODA / "scenes.json")["cases"]
    cnt = {}
    for key, x in scenes.items():
        for arm, d in x.items():
            p = Y / "renders" / (key.replace("_", "-") + "-" + arm + ".wav")
            cnt[p] = audio(p, d["pcm"])
            q = p.with_suffix(".json")
            matches(q, d["receipt"])
            r = st.read(q)
            need(r["source"] == "text" and r["sha256"] == d["pcm"] and r["frames"] == cnt[p], p)
            if key.endswith("_day"):
                need([b["stop"] - b["start"] for b in r["rests"]] == [7200, 5040], p)
                if arm == "fixed":
                    need([b["end"] - b["start"] for b in r["units"][:2]] == [4320, 8160], p)
    need(len(cnt) == 27, len(cnt))
    for key, x in st.read(CODA / "factor.json")["cases"].items():
        length = set()
        for arm, d in x["arms"].items():
            p = Y / "factor" / (key.replace("_", "-") + "-" + arm + ".wav")
            cnt[p] = audio(p, d["sha256"])
            length.add(cnt[p])
        need(len(length) == 1, key)
    need(len(cnt) == 57, len(cnt))
    for name, d in st.read(CODA / "factor-key.json")["auditions"].items():
        p = Y / "Blind" / name
        cnt[p] = audio(p, d["sha256"])
        need(len(d["entries"]) == 4, name)
    need(set(cnt) == set(Y.rglob("*.wav")) and len(cnt) == 61, "Unexpected Coda media")
    return dict(cases=records, wavs=len(cnt), frames=sum(cnt.values()))


def blind():
    main = st.read(reg.path("main"))["rows"]
    by = {r["id"]: r for r in main}
    files = {}
    originals = []
    for r in st.read(st.DOCS / "answer-key.json")["items"]:
        p = st.OUT / "Blind" / r["file"]
        files[p] = audio(p, r["sha256"])
        need(files[p] == r["frames"], p)
        prior = None
        for entry in r["takes"]:
            q = by[entry["id"]]
            need(
                q["sha256"] == entry["sha256"] and q["text"] == r["text"] and q["sp"] == r["sp"],
                p,
            )
            if prior is not None:
                need(entry["start"] - prior == 19680, p)
            prior = entry["end"]
            need(0 <= entry["start"] < entry["end"] <= files[p], p)
            originals.append(entry["id"])
    need(
        len(files) == 13
        and set(files) == set(st.OUT.rglob("*.wav"))
        and len(set(originals)) == len(originals) == 35,
        "Incorrect audition",
    )
    return dict(wavs=len(files), takes=len(originals), frames=sum(files.values()))


def csvrows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def archived():
    old = csvrows(B / "historical-differences.csv")
    need(len(old) == 172 and len(set((r["arm"], r["uid"]) for r in old)) == 172, "Not 172 pairs")
    need(
        all(r["before"] == r["after"] and int(r["different_prediction"]) == 0 for r in old),
        "ASR mismatch",
    )
    peak = max(
        abs(float(r[m + "_" + k]))
        for r in old
        for m in ("ecapa", "campp")
        for k in ("prompt", "ind")
    )
    need(peak < 1.51e-7, peak)
    return dict(rows=len(old), max_error=peak)


def scores(panels):
    version = st.read(st.DOCS / "judge-lock.json")["sha256"]
    roles = st.read(reg.REFS)
    aux = st.read(st.DOCS / "holdout.json")["rows"]
    need(len(roles) == 98 and len(aux) == 24, "Real recordings")
    real = {r["sha256"] for r in roles + aux}
    need(len(real) == 122, "Duplicate real speech")
    for r in roles + aux:
        matches(reg.resolve(r), r["sha256"])
    all_synthetic = set()
    summary = {}
    done = set()
    vectors = {}
    asr = {}
    for name, expected in panels.items():
        index = reg.path(name) if name in reg.PANELS else st.DOCS / (name + ".json")
        incoming = st.read(index)["rows"]
        hashes = {r["sha256"] for r in incoming}
        if name != "holdout":
            need(not (hashes & real), "Observed a reference copy")
            all_synthetic.update(hashes)
            need(st.read(index)["anchors"] == hashfile(reg.REFS), "Anchor mismatch")
        for r in incoming:
            matches(reg.resolve(r), r["sha256"])
        need((len(incoming), len(hashes)) == expected, name)
        for group in ju.GROUPS:
            h = st.read(ju.receipt(name, group))
            base = version == h["version"] if name != "holdout" else h["judge"] == version
            need(base and h["source"] == hashfile(index), name + " receipt")
            req = incoming if name == "holdout" or group == "cer" else incoming + roles
            need(set(h["results"]) == {r["sha256"] for r in req}, name + " coverage")
            for key, digest in h["results"].items():
                p = ju.packet(group, version, key)
                matches(p, digest)
                if (key, group) in done:
                    continue
                value = ju.embed(p, group)
                if group == "cer":
                    asr[key] = value
                else:
                    vectors.setdefault(key, {}).update(value)
                done.add((key, group))
        if name != "holdout":
            m = st.read(st.CACHE / "measures" / (name + ".json"))["data"]
            table = csvrows(B / (name + "-utterances.csv"))
            need(
                [r["id"] for r in m] == [r["id"] for r in incoming] and len(table) == len(m),
                name + " table",
            )
            for r, u in zip(m, table, strict=True):
                need(
                    r["id"] == u["id"]
                    and r["sha256"] == u["sha256"]
                    and r["prediction"] == asr[r["sha256"]]
                    and r["edits"] == int(u["edits"])
                    and r["n"] == int(u["n"]),
                    r["id"],
                )
        summary[name] = dict(rows=len(incoming), distinct=len(hashes))
    need(all(set(q) == set(ju.MODELS) for q in vectors.values()), "Missing identities")
    need(set(vectors) == real | all_synthetic, "Unexpected scoring pool")
    by = {
        (s, m): [
            vectors[r["sha256"]][m] for r in roles + aux if r["sp"] == s and r["arm"] == "ind"
        ]
        for s in st.SP
        for m in ju.MODELS
    }
    need(all(len(x) == 12 for x in by.values()), "Reference balance")
    anchors = {k: np.sum(x, axis=0) / np.linalg.norm(np.sum(x, axis=0)) for k, x in by.items()}
    metrics = []

    def verify(rows, g, gg):
        need(len(rows) == g["count"] == gg["count"], "Set size")
        need(
            sum(r["edits"] for r in rows) == g["cer"]["edits"]
            and sum(r["n"] for r in rows) == g["cer"]["n"],
            "CER changed",
        )
        for m in ju.MODELS:
            speaker = rows[0]["sp"]
            x = np.stack([vectors[r["sha256"]][m] for r in rows])
            vals = x @ anchors[speaker, m]
            # Independent direct dot-products for the upper triangle excluding self pairs.
            t = np.concatenate([x[j + 1 :] @ x[j] for j in range(len(x) - 1)])
            q = g[m]["pairs"]
            need(q["count"] == len(t) == len(x) * (len(x) - 1) // 2, "Pair count")
            obs = [t.mean(), t.std(ddof=1), np.quantile(t, 0.05), vals.mean(), vals.std(ddof=1)]
            expected = [q["mean"], q["sd"], q["p05"], gg[m]["ind"]["mean"], gg[m]["ind"]["sd"]]
            if "ind_first" in gg[m]:
                competitor = np.stack([x @ anchors[t, m] for t in st.SP if t != speaker])
                hits = vals > competitor.max(0)
                need(
                    int(hits.sum()) == round(gg[m]["ind_first"]["mean"] * len(hits)), "First rank"
                )
            metrics.extend(np.abs(np.array(obs) - np.array(expected)).tolist())

    for panel in panels:
        if panel not in ("main", "bank", "crossing", "enrollment", "components", "bands"):
            continue
        rows = st.read(st.CACHE / "measures" / (panel + ".json"))["data"]
        if panel == "enrollment":
            for r in st.read(st.CACHE / "measures/main.json")["data"]:
                if r["target"] == "welt" and r["arm"] in ("read", "r52"):
                    rows.append(dict(r, source_id="welt", method=r["arm"]))
        sets = st.read(B / (panel + "-summary.json"))["groups"]
        supplement = st.read(B / "holdout-main.json")["groups"] if panel == "main" else sets
        if panel == "crossing":
            supplement = sets = st.read(B / "holdout-crossing.json")["groups"]
        for key, g in sets.items():
            if panel == "main":
                if ".full." not in key:
                    continue
                target, _, arm = key.split(".")
                data = [r for r in rows if r["target"] == target and r["arm"] == arm]
            elif panel == "bank":
                if ".all." not in key:
                    continue
                target, _, arm = key.split(".")
                chosen = {r["uid"] for r in rows if r["arm"] == "read"}
                data = [
                    r
                    for r in rows
                    if r["uid"] in chosen and r["target"] == target and r["arm"] == arm
                ]
            elif panel == "crossing":
                target, _, arm = key.split(".")
                data = [r for r in rows if r["sp"] == target and r["arm"] == arm]
            elif panel == "enrollment":
                scope, target, arm = key.split(".")
                data = [
                    r
                    for r in rows
                    if r["source_id"] == target
                    and r["method"] == arm
                    and (
                        scope == "all"
                        or scope == "focus"
                        and r["corpus"] in reg.FOCUS
                        or scope == "more"
                        and r["corpus"] != "dev10"
                    )
                ]
            elif panel == "bands":
                carrier, mask = key.split(".")
                data = [r for r in rows if r["carrier"] == int(carrier) and r["shape"] == mask]
            else:
                data = [r for r in rows if r["cell"] == key]
            verify(data, g, supplement[key])
    need(metrics and max(metrics) < 1e-10, max(metrics))
    return dict(
        panels=summary,
        judgments=len(done),
        vectors=len(vectors),
        stimuli=len(all_synthetic),
        real=len(real),
        recalculations=len(metrics),
        largest_error=max(metrics),
    )


def links():
    seen = 0
    for home in (CODA, st.DOCS, st.HERE, st.HERE.parent / "coda_study", Y, st.OUT):
        for p in home.rglob("*.md"):
            for href in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf-8-sig")):
                if href.startswith(("https:", "http:", "#")):
                    continue
                q = (p.parent / href.split("#")[0]).resolve()
                need(q.is_relative_to(st.WORK) and q.exists(), str(p) + " " + href)
                seen += 1
    return seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("base", "check", "write", "verify"))
    arg = parser.parse_args().task
    current = locks()
    current.update(coda=coda(), blind=blind(), historical=archived())
    print(
        "Inputs",
        current["files"],
        "locks",
        len(current["locks"]),
        "WAV",
        current["blind"]["wavs"] + current["coda"]["wavs"],
        flush=True,
    )
    grid = dict(
        main=(2760, 2383),
        contexts=(114, 90),
        bank=(2496, 2496),
        crossing=(462, 462),
        holdout=(24, 24),
    )
    if arg != "base":
        grid.update(enrollment=(1176, 1176), components=(748, 748), bands=(484, 484))
    current["observations"] = scores(grid)
    print(current["observations"], flush=True)
    if arg != "base":
        current["links"] = links()
        current["code"] = hashfile(st.HERE / "audit.py")
        dest = B / "audit.json"
        if arg == "write":
            st.save(dest, current)
        if arg in ("write", "verify"):
            need(st.read(dest) == current, "Changed audit")
        print("Examined", current["links"], "links")


if __name__ == "__main__":
    main()

"""W59a. Matched explicit prominence under changes of voice and register."""

from __future__ import annotations
from dataclasses import asdict
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import stats
from ..harmonic_study import flow, examples as ex
from . import study as st, ear, delivery, focus, ensemble, parts, repertoire as rep, score

NAME = "focus_test"
OTHER = {
    "light": "大家",
    "door": "外面",
    "stay": "真的",
    "lightning": "慢慢",
    "arrival": "回家",
    "miss": "再也",
    "normal": "下一站",
    "late": "还没",
}
CASES = delivery.CASES
MAIN = ("upper", "duration", "level", "brightness", "failure", "unmarked")
PAIRS = (
    ("protected", "full"),
    ("redirect", "combined"),
    ("gentle", "redirect"),
    ("protected", "gentle"),
)
MODULES = (*delivery.MODULES, "focus", NAME)


def tag(record=False):
    delivery.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (*rep.inputs(delivery.IDS, rep.SP), ear.LIB, st.DOCS / "delivery.json"),
        False,
    )


def script(uid):
    orig = parts.SCENE[uid]
    if uid not in OTHER:
        if "*" not in orig:
            raise ValueError("Missing focus")
        return orig
    seq = OTHER[uid]
    if seq not in orig or "*" in orig:
        raise ValueError("Bad extra focus")
    return orig.replace(seq, "**" + seq + "**", 1)


def measure(x, ref, item, marked, nucleus, base_p85):
    z = x.words
    other = ~marked
    nuclei = np.concatenate(
        [np.arange(i, j) for (_, i, j), ok in zip(item.spans, nucleus, strict=True) if ok]
    )
    rime = np.concatenate(
        [np.arange(i, j) for (_, i, j), ok in zip(item.spans, marked, strict=True) if ok]
    )
    use = x.voice[nuclei]
    where = nuclei[use]
    obs = x.pitch[where]
    ver = obs > 0
    pitch = ear.st(obs[ver])
    if not len(pitch):
        raise ValueError("Unmeasured accent")
    f0 = ear.st(x.command[where])
    m0 = np.median(z[other, 1])
    m1 = np.median(ref.words[other, 1])
    audible = np.sum(x.level[where] - m0 >= -12.0)
    weak = rime[x.voice[rime]]
    f = x.pitch[weak]
    err = np.abs(ear.st(f) - ear.st(x.command[weak]))
    out = z[other, 5:] - ref.words[other, 5:]
    return dict(
        upper=float(np.percentile(pitch, 85) - base_p85),
        hz=float(np.percentile(obs[ver], 85)),
        command=float(np.percentile(f0, 85) - base_p85),
        duration=float(np.mean(z[nucleus, 4]) * 5.0),
        audible=float(audible * 5.0 / nucleus.sum()),
        focus_time=float(z[marked, 4].sum() * 5.0),
        level=float(np.mean(z[nucleus, 1]) - m0),
        brightness=float(np.mean(z[nucleus, 2])),
        main_boost=float(np.mean(z[nucleus, 1] - ref.words[nucleus, 1]) - (m0 - m1)),
        all_boost=float(np.mean(z[marked, 1] - ref.words[marked, 1]) - (m0 - m1)),
        failure=float(np.mean(err > 2.0)),
        unmarked=float(np.sqrt(np.mean(out * out))),
        unmarked_time=float(np.sum(np.abs(z[other, 4] - ref.words[other, 4])) * 5.0),
    )


def compare(sp, uid):
    a, row = rep.material(sp, uid)
    c = a.plan.control
    text = script(uid)
    r = focus.prepare(a, score.parse(text))
    base = flow.voice(a, "moving")
    hz = float(np.median(c.f0_hz[c.voiced]))
    base_p85 = np.percentile(ear.st(c.f0_hz[c.voiced]), 85)
    reference = read(st.DOCS / "delivery.json")["pcm"][ensemble.key(sp, uid)]["full"]
    marks = np.array([b.focus > 0.0 for b in r.plan.beats])
    nuc = marks & np.array([w["tone"] != 5 for w in a.words])
    if not nuc.any():
        raise ValueError("No stressed rime")
    ref = None
    pcm, rows, accent = {}, {}, {}
    for k in focus.ARMS:
        item = focus.render(a, r, k, base)
        y = ex.render(item.src)
        pcm[k] = [pcm_hash(y)]
        if k == ("plain" if uid in OTHER else "full") and pcm[k] != reference:
            raise ValueError("Unreproduced historical render")
        bad, pairs = delivery.verify_tone(base, item, a.words)
        if bad:
            raise ValueError("Direction disrupted tone")
        x = ear.detect(y, item, a.words, hz)
        if ref is None:
            if k != "plain":
                raise ValueError("Comparison order")
            ref = x
        rows[k] = dict(**measure(x, ref, item, marks, nuc, base_p85), bad=bad, pairs=pairs)
        accent[k] = x.words[marks, :5].tolist()
    return dict(
        pcm=pcm, scores=rows, text=text, words=accent, changes=[asdict(z) for z in r.changes]
    )


def summary(rows):
    def group(items):
        out = stats.describe(items, tuple((a, b, k) for a, b in PAIRS for k in MAIN))
        n = {k: sum(r["scores"][k]["pairs"] for r in items) for k in focus.ARMS}
        return dict(**out, checks=n)

    extra = group([r for r in rows if r["uid"] in OTHER])
    old = group([r for r in rows if r["uid"] not in OTHER])
    return dict(**group(rows), extra=extra, prior=old)


def show(out):
    print(*MAIN)
    for sp, v in out.items():
        for k in ("plain", "full", "combined", "redirect", "protected"):
            print(sp, k, *[round(v["means"][k][q], 4) for q in MAIN])


if __name__ == "__main__":
    ensemble.main(NAME, tag, compare, summary, CASES, show)

"""W67a. Matched-timing phonation, projection and catch experiments."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..source_study import delivery, ear, pauses, timed
from . import actor, corpus, panel, probe, states, study as st, tone_check as tc

NAME = "drama"
MODULES = (*tc.MODULES, "states", "constraints", NAME)
SCRIPTS = {
    "home": "[轻声]我没事。[停顿 510ms][强忍哭声]真的，[停顿 360ms][逐渐转为哭腔]我只是有点想家了。",
    "again": "[压抑愤怒]我说了，[停顿 285ms][怒吼]别再跟着我！",
    "returning": "[松口气]你回来了。[停顿 520ms][含泪]我还以为，[停顿 400ms][哽咽]**再也**见不到你了。",
    "shout": "[大喊]快回来！[停顿 230ms][示警，大喊]桥要塌了！",
    "back": "[警告，大喊]别过来！[停顿 235ms]往后退，[停顿 205ms][强烈，大喊]快！",
    "alone": "[强忍哭声]你先走，[停顿 340ms][哽咽]我很快就来。",
    "forgive": "[低落]没关系，[停顿 420ms][哭腔]我没有怪你。",
    "night": "[压抑愤怒]我等了你整整一夜。[停顿 385ms][气愤]你知道吗？",
    "touch": "[低声]别碰它。[停顿 420ms][压抑愤怒]我说了，[停顿 255ms][大喊，强烈]别碰它！",
    "rain": "[轻声]雨停了。[停顿 580ms][试探，哭腔]你还会回来吗？",
    "lost": "[呼唤，大喊]我在这里，[停顿 260ms][喊话]你听得到吗？",
    "rain_hold": "[轻声]雨停了。[停顿 580ms][试探，强忍哭声]你还会回来吗？",
    "night_call": "[气愤]我等了你整整一夜。[停顿 385ms][怒吼]你知道吗？",
    "touch_low": "[低声]别碰它。[停顿 420ms][压抑愤怒]我说了，[停顿 255ms][压抑愤怒，强烈]别碰它！",
    "keep": "[试探，轻声]你先别走。[停顿 365ms][挽留，温柔]我还有话想跟你说。",
}
ALIAS = {"rain_hold": "rain", "night_call": "night", "touch_low": "touch"}
CASES = tuple((sp, u) for sp in st.SP for u in SCRIPTS)
ARMS = {
    "off": ("off", 0.0),
    "light": ("bounded", 0.45),
    **{
        k: (k, 1.16) for k in ("level", "colour", "pitch", "drive", "no_break", "full", "bounded")
    },
}
CRY = ("home", "returning", "alone", "forgive", "rain", "rain_hold")


def tag(record=False):
    tc.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (
            *corpus.inputs(corpus.SCENES),
            ear.LIB,
            st.DOCS / "listening-principles.md",
            st.REPO / "exp_20_pybot_larynx/expressive/acting/projection.py",
        ),
    )


def prepare(sp, uid):
    key = ALIAS.get(uid, uid)
    a = corpus.setup(sp, key)
    script, req = timed.parse(SCRIPTS[uid])
    if script.text != corpus.TEXTS[key]:
        raise ValueError("Text mismatch")
    s = actor.prepare(a, script, req)
    return a, s, actor.stage(a, s, actor.Style())


def catch(x, p):
    """Central energy deficit vs two flanks at 2.1 widths each."""

    def mean(k):
        t = round(p.at + k * p.width)
        return np.mean(x.level[t - 1 : t + 2])

    return float(0.5 * (mean(-2.1) + mean(2.1)) - mean(0))


def locations(s, t, d):
    c = t.item.src.control
    group = np.full(len(c.voiced), "", dtype="U10")
    for (_, u, w), b in zip(t.item.spans, s.score.beats, strict=True):
        if b.truncate:
            continue
        for k, styles in (
            ("cry", ("cry", "choked", "restrained")),
            ("hold", ("suppressed",)),
            ("angry", ("angry",)),
            ("shout", ("shout", "loud")),
        ):
            if max(map(b.weight, styles)) > 0.0:
                group[u:w] = k
                break
    v = c.voiced & (d.level > -23.0)
    return {k: v & (group == k) for k in np.unique(group) if k and np.sum(v & (group == k)) >= 7}


def region(x, ref, h, before, ids):
    good = ids & (x.pitch > 0) & (ref.pitch > 0)
    diff = ear.st(x.pitch[good]) - ear.st(ref.pitch[good])
    delta = ear.st(x.command[ids]) - ear.st(ref.command[ids])
    return dict(
        frames=int(ids.sum()),
        mean_command=float(delta.mean()),
        delta=float(np.mean(diff)) if len(diff) else None,
        peak=float(np.max(x.command[ids])),
        fail=float(np.mean(x.pitch[ids] <= 0)),
        high=float(np.mean(x.brightness[ids] - ref.brightness[ids])),
        level=float(np.mean(x.level[ids] - ref.level[ids])),
        periodicity=float(np.mean(x.strength[ids] - ref.strength[ids])),
        hnr=float(np.mean(h[ids] - before[ids])),
    )


def compare(sp, uid):
    a, s, t = prepare(sp, uid)
    v = a.plan.control
    hz = float(np.median(v.f0_hz[v.voiced]))
    breaks = states.motion(s, t.item, a.words).events
    old = tc.jumps(t.item.src.control)
    scores, pcm = {}, {}
    for key, (arm, amount) in ARMS.items():
        b, field = states.apply(a, s, t, amount, component=arm)
        item = b.item
        u = item.src.control
        bad, n = delivery.verify_tone(a.plan, item, a.words)
        if not (
            np.array_equal(item.spans, t.item.spans)
            and np.array_equal(u.voiced, t.item.src.control.voiced)
        ):
            raise ValueError("Spurious state timing")
        jumps = int(np.sum(tc.jumps(u) > np.maximum(0.62, old) + 1e-6))
        y, z = actor.emit(s, b, True)
        if any(e.stop - e.start != e.requested for e in z.events):
            raise ValueError("Unexpected rest")
        x = ear.detect(y, item, a.words, hz)
        h = probe.hnr(item.src)
        if key == "off":
            ref = x
            before = h
            points = ear.anchors(item.spans, a.words, x.voice)
            scopes = locations(s, t, ref)
        pcm[key] = pcm_hash(z.y)
        scores[key] = dict(
            commands=n,
            violations=bad,
            jumps=jumps,
            measurement=ear.match(replace(x, pos=np.arange(len(x.pos))), ref, points),
            region={g: region(x, ref, h, before, w) for g, w in scopes.items()},
            catch=[dict(unit=e.unit, at=e.at, drop=catch(x, e) - catch(ref, e)) for e in breaks],
            peak=float(u.f0_hz.max()),
            rest=[pauses.info(z.y, e) for e in z.events],
            frames=len(z.y),
            samples=len(y),
        )
    if uid == "keep" and len(set(pcm.values())) != 1:
        raise ValueError("Changed a reading without a state request")
    return dict(pcm=pcm, scores=scores)


def stats(data):
    events = [v for r in data for v in r["rest"]]
    drops = [v["drop"] for r in data for v in r["catch"]]
    scopes = {}
    for name in ("cry", "hold", "angry", "shout"):
        rec = [r["region"][name] for r in data if name in r["region"]]
        if rec:
            scopes[name] = dict(
                n=len(rec),
                **{k: float(np.mean([r[k] for r in rec if r[k] is not None])) for k in rec[0]},
            )

    def count(k):
        return sum(r["measurement"][k] for r in data)

    def mean(k):
        return count(k) / len(data)

    return dict(
        n=len(data),
        commands=sum(r["commands"] for r in data),
        violations=sum(r["violations"] for r in data),
        jumps=sum(r["jumps"] for r in data),
        peak=max(r["peak"] for r in data),
        catch=dict(n=len(drops), mean=float(np.mean(drops)), above3=sum(x > 3.0 for x in drops)),
        pauses=pauses.describe(events),
        region=scopes,
        **{
            k: count(k)
            for k in (
                "pairs",
                "missing",
                "flat",
                "reverse",
                "alt_pairs",
                "alt_missing",
                "alt_flat",
                "alt_reverse",
            )
        },
        **{k: mean(k) for k in ("read_failure", "gross", "power_gap", "spectral", "air_gap")},
    )


def summary(rows):
    result = {}
    for sp in ("all", *st.SP):
        data = [r for r in rows if sp == "all" or sp == r["sp"]]
        result[sp] = {k: stats([r["scores"][k] for r in data]) for k in ARMS}
    return dict(arms=ARMS, scripts=SCRIPTS, statistics=result)


def show(q):
    for k, r in q["statistics"]["all"].items():
        print(
            k,
            r["violations"],
            r["jumps"],
            round(r["peak"]),
            r["reverse"],
            r["missing"],
            round(r["catch"]["mean"], 2),
            round(r["region"]["shout"]["high"], 2),
        )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)

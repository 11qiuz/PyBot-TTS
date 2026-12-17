"""W52. A calibrated C0, the different text response and a prior user question."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from ..c0_dynamics.excitation import prepare
from ..register_study import playlist, pulse_form, open_controls, register_map as rm, heard
from . import (
    study as st,
    examples as ex,
    mixture as m,
    calibration as cal,
    response_test as trial,
)

INDEX = st.DOCS / "response-audio.json"


def run(check=False):
    record = read(st.DOCS / "response_test.json")
    if record["version"] != trial.tag():
        raise ValueError("Changed study")
    uid = "welt_probe_02"
    r, info = ex.material(uid)
    a = m.setup(*info)
    keys = ("base", "fix", "moving", "heal")
    ys = [ex.render(cal.text(a, k)) for k in keys]
    text = ex.publish(
        "73-Weight", r, keys, ys, check, {k: record["pcm"][uid]["text" + k] for k in keys}
    )
    c = prepare(open_controls.load(r), r["seed"])
    labels = ("base", "bass", "fix")
    ys = [pulse_form.render(pulse_form.build(cal.same(c, k, cal.load()), "base")) for k in labels]
    item = playlist.publish(
        st.DEST,
        "72-Calibrate",
        labels,
        ys,
        sp="welt",
        uid=uid,
        text=r["text"],
        kind="same_utterance_diagnostic",
        only_check=check,
    )
    item["seed"] = r["seed"]
    for take in item["takes"]:
        if take["input_sha256"] != record["pcm"][uid]["c0" + take["label"]][0]:
            raise ValueError("Wrong C0 result")
        take["uses_reference"] = True
    e, ctrl, words, b = heard.question()
    q = m.setup(ctrl, e.seed, words, b)
    if "".join(w["hanzi"] for w in words[7:10]) != "不可能":
        raise ValueError("Unexpected question")
    keys = ("base", "moving", "heal")
    waves = []
    data = {}
    for k in keys:
        src = cal.text(q, k)
        y = ex.render(src)
        waves.append(y)
        band = rm.strength(y, src.control, q.stage.t)
        before = rm.segment(band, 0, 7)
        after = rm.segment(band, 7, 10)
        data[k] = dict(
            before=before, after=after, gap=rm.gap(before, after), middle=rm.segment(band, 3, 7)
        )
    question = playlist.publish(
        st.DEST,
        "74-Answer",
        keys,
        waves,
        sp="welt",
        uid=e.uid,
        text=heard.heard(1)[0]["text"],
        only_check=check,
    )
    question.update(seed=e.seed, regions=data)
    if check and not INDEX.exists():
        raise ValueError("Missing manifest")
    st.preserve(INDEX, [item, text, question])
    print(item["sha256"], question["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

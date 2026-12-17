"""Early listening panel, text-only numerical controls, direct reference-free A/B."""

from __future__ import annotations

import argparse
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.public import examples, load_public, pcm_hash
from ..c0_dynamics.listen import publish
from ..c0_dynamics.render import speech
from ..c0_dynamics.control import clean
from ..c0_prediction.audit_audio import check as check_file
from . import corpus, calibrate, register, inspection

LINES = (
    ("01-Question", "SSB02730124", "这世上还有什么不可能呢。"),
    ("02-Water", "f_103", "桌上那杯水已经凉了，我去给你换一杯。"),
    ("03-Rain", "f_105", "雨停了，树叶上还在往下滴水。"),
    ("04-Compare", "f_108", "咱们先坐一会儿吧，等车来了我叫你。"),
)
INDEX = corpus.DOCS / "preview.json"


def make(check=False):
    prof = calibrate.load("welt")
    src = {e.uid: e for e in examples() if e.sp == "welt"}
    folder = corpus.DEST
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    data = []
    for name, uid, text in LINES:
        r = src[uid]
        c = load_public(r, verify_pcm=True)
        base = speech(c, r.seed)
        new = register.infer(c, r.seed, prof)
        labels = ["R5.2", "W1"]
        waves = [base, new]
        if name == "04-Compare":
            labels[1:1] = ["降两半音", "固定低架 +4 dB"]
            waves[1:1] = [speech(x, r.seed) for x in (inspection.lower(c), inspection.bass(c))]
        if pcm_hash(waves[0]) != r.digest or len({pcm_hash(y) for y in waves}) != len(waves):
            raise ValueError("Unverified baseline or duplicate")
        row = publish(
            folder, name, labels, waves, uid=uid, sp=r.sp, text=text, kind="text", check=check
        )
        check_file(folder, row)
        data.append(row)
        print(row["file"], row["frames"] / 24000, flush=True)
    out = dict(profile=fingerprint(calibrate.path("welt")), items=data)
    if not check and not INDEX.exists():
        save(INDEX, out)
    if read(INDEX) != out:
        raise ValueError("Changed preview")
    clean()
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)

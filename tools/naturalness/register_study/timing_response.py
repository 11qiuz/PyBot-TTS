"""Direct response to the reported rapid sequence. No inference on reference recordings."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.control import clean
from . import timing, release, corpus, body, source, lingual, playlist, heard

INDEX = corpus.DOCS / "timing-response.json"


def generate(r, kind):
    w, b = lingual.load(r)
    s = r["seed"]
    c = corpus.load(r, True)
    p = release.load()
    waves = {}
    spans = {}
    for mode in timing.MODES:
        u, z = timing.place(c, w, b, mode)
        g = release.envelope(w, z, len(u.voiced), p)
        a = release.adjust(body.excitation(u, s, "welt"), g, p, kind)
        waves[mode] = source.render(a).normalized
        spans[mode] = z
    if len(waves["uniform"]) != len(waves["local"]):
        raise ValueError("Different duration")
    return waves, spans


def run(check=False):
    r = corpus.rows("probe", "welt")[0]
    w, b = lingual.load(r)
    old, _ = heard.heard(17)
    known = {z["label"]: z["input_sha256"] for z in old["takes"]}
    data = []
    if "".join(k["hanzi"] for k in w[-6:]) != "暂时安静下来":
        raise ValueError("Changed sentence")
    for kind, idx in (("joint", 18), ("w3", 19)):
        waves, spans = generate(r, kind)
        if known[kind] != pcm_hash(waves["old"]):
            raise ValueError("Different earlier audio")
        item = playlist.publish(
            corpus.DEST,
            f"{idx}-Tempo",
            timing.MODES,
            list(waves.values()),
            sp="welt",
            uid=r["uid"],
            text=r["text"],
            only_check=check,
        )
        item["model"] = kind
        item["durations_ms"] = {
            k: ((e[-6:, 2] - e[-6:, 0]) * 5).tolist() for k, e in dict(r52=b, **spans).items()
        }
        item["windows_ms"] = {
            k: ((e[-4:, 2] - e[-6:-2, 0]) * 5).tolist() for k, e in dict(r52=b, **spans).items()
        }
        data.append(item)
        print(item["file"], item["windows_ms"])
    if not check and not INDEX.exists():
        save(INDEX, data)
    if read(INDEX) != data:
        raise ValueError("Different answers")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

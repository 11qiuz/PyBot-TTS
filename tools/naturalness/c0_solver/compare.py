"""Send a new Mandarin sentence to the three numerical rendering conditions."""

from __future__ import annotations
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits

from ..c0_dynamics.control import clean
from ..c0_dynamics.listen import publish
from ..c0_prediction import audit_audio, ordering
from ..c0_prediction.say import VOICES, from_text
from .listen import ORDER, inference


def write(text, voice, seed, path):
    path = Path(path).resolve()
    if not path.stem or path.suffix.lower() != ".wav":
        raise ValueError("需要以 .wav 结尾的文件名。")
    if path.exists():
        raise FileExistsError(f"已有同名文件，请更换输出路径 {path}")
    with threadpool_limits(limits=1):
        engine = from_text(text, voice, seed)
        track, pi, _ = ordering.make(engine)
        target = ordering.constrain(engine, pi, track["p"])
        signals = [engine.render("anchor").signal]
        for mode in ("diag", "rank"):
            signals.append(inference(engine, pi, target, engine.m, mode))
        clean()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        item = publish(
            path.parent,
            path.stem,
            ORDER,
            signals,
            uid="new",
            sp=voice,
            text=text,
            kind="R52",
            check=False,
        )
        audit_audio.check(path.parent, item)
    return item


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", help="普通话短句")
    p.add_argument("--voice", choices=VOICES, default="studio")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("-o", "--output", type=Path, required=True)
    args = p.parse_args()
    try:
        item = write(args.text, args.voice, args.seed, args.output)
        for x in item["takes"]:
            print(f"{x['start']/item['sr']:.3f} s", x["label"])
        print(args.output.resolve(), item["sha256"])
    except (ValueError, OSError) as e:
        p.error(str(e))

"""Read new Mandarin text with an untranscribed speaker profile and TRAIN controls."""

from __future__ import annotations
import argparse
from pathlib import Path

from ..zh_p9_trajectory import save
from ..zh_p9_trajectory_voice import Enrollment, VOICE
from .voice import Planner, Clone
from .tables import MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", type=Path, default=VOICE)
    parser.add_argument("--tables", type=Path, default=MODEL)
    parser.add_argument("--emphasis", type=float, default=0.88, help="Phrasal emphasis from 0 to 1.5")
    parser.add_argument(
        "--punctuation-only", action="store_true", help="Only insert silence at punctuation"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ref", type=Path, nargs="+")
    group.add_argument("--profile", type=Path)
    parser.add_argument("--save-profile", type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.out.exists() or (args.save_profile and args.save_profile.exists()):
        parser.error("Choose new output paths")
    if args.save_profile and args.out.resolve() == args.save_profile.resolve():
        parser.error("Profile and WAV paths must be different")
    planner = Planner.load(args.voice, args.tables)
    profile = Enrollment.read(args.profile) if args.profile else Enrollment.from_files(args.ref)
    model = Clone(planner, profile)
    x = model.synthesize(
        args.text,
        rate=args.rate,
        seed=args.seed,
        emphasis=args.emphasis,
        allow_pauses=not args.punctuation_only,
    )
    save(args.out, x)
    if args.save_profile:
        profile.write(args.save_profile)


if __name__ == "__main__":
    main()

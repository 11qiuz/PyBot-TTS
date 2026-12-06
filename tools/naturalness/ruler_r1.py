"""RULER-R1: validate naturalness rulers for fixed-speaker text-only English synthesis.

Commands (run from the repository root):
    build                  freeze the split and render ladder / re-read / retest stimuli
    judge --only NAME      score every stimulus with one judge (evaluation environment)
    judge --smoke NAME     score three stimuli and print the values
    listen --out HTML      write the blind A/B page
    import ANSWERS.json    import the exported answers
    report                 evaluate criteria C1-C4 and the M15-M18 retrospective
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .ruler_r1_data import OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "judge", "listen", "import", "report"))
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only")
    parser.add_argument("--smoke")
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        from .ruler_r1_data import build
        build(args.out)
    elif args.action == "judge":
        from .ruler_r1_judges import JUDGES, run
        name = args.smoke or args.only
        if name not in JUDGES:
            parser.error(f"choose a judge with --only or --smoke from {JUDGES}")
        run(name, args.out, smoke=bool(args.smoke), log=lambda m: print(m, flush=True))
    elif args.action == "listen":
        from .ruler_r1_listen import page
        if args.html is None:
            parser.error("listen requires --html")
        page(args.out, args.html)
    elif args.action == "import":
        from .ruler_r1_listen import import_answers
        if args.answers is None:
            parser.error("import requires the exported answers path")
        import_answers(args.out, args.answers)
    else:
        from .ruler_r1_report import report
        report(args.out)


if __name__ == "__main__":
    main()

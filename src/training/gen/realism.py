"""Realism benchmark CLI: generated vs real music on patterns (not timbre).

Usage (repo root, PY=data/.tools/venv/bin/python):
    $PY src/training/gen/realism.py --gen data/gen/tracks --real fma,harmonix --genres all --tag v1
    $PY src/training/gen/realism.py --real fma,harmonix --sanity --tag sanity      # no generated data needed
    $PY src/training/gen/realism.py --compare v1 v2                                # before / after
Writes data/gen/bench/<tag>/report.{json,md}. Features are cached
per track under data/gen/bench/cache/ (re-runs only analyse new or
changed files). See src/training/gen/realism/README.md.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # -> src/training

import argparse  # noqa: E402
import json  # noqa: E402

from gen.realism.genres import parse_genres  # noqa: E402
from gen.realism.sources import BENCH_DIR  # noqa: E402


def main() -> None:
    """Parses arguments and runs the benchmark or the comparison."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", default="", help="comma list of generated set dirs")
    ap.add_argument("--real", default="fma,harmonix", help="comma list of fma, harmonix, local")
    ap.add_argument("--genres", default="all")
    ap.add_argument("--tag", default=None, help="output dir name under data/gen/bench/")
    ap.add_argument("--sanity", action="store_true", help="add click-track fakes and shuffled / looped real tracks")
    ap.add_argument("--workers", type=int, default=4, help="extraction processes (max 4)")
    ap.add_argument("--limit-gen", type=int, default=None, help="max generated tracks per genre")
    ap.add_argument("--limit-real", type=int, default=None, help="max real tracks per genre and source")
    ap.add_argument("--cnn", default=None, help="run the CNN discriminator on device auto|cpu|mps")
    ap.add_argument("--cnn-budget", type=float, default=480.0, help="seconds per CNN run")
    ap.add_argument("--boot", type=int, default=100, help="bootstrap replicates")
    ap.add_argument("--fma-plausible", default="dnb",
                    help="comma list of genres whose FMA tracks must have a plausible tempo flag "
                         "(real/fma/plausibility.csv: ok/octave); 'none' keeps every track")
    ap.add_argument("--extract-only", action="store_true", help="only fill the feature cache")
    ap.add_argument("--findings-only", action="store_true",
                    help="only the ranked give-aways (findings_<set>.md), no discriminators / distances")
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"))
    args = ap.parse_args()

    from gen.realism import report as rp

    if args.compare:
        a, b = args.compare
        ra = json.load(open(os.path.join(BENCH_DIR, a, "report.json")))
        rb = json.load(open(os.path.join(BENCH_DIR, b, "report.json")))
        out = os.path.join(BENCH_DIR, f"compare_{a}__{b}.md")
        text = rp.compare_reports(ra, rb, a, b)
        with open(out, "w") as fh:
            fh.write(text)
        print(text)
        print(f"written {out}")
        return
    if not args.tag:
        ap.error("--tag is required")
    from gen.realism.bench import run_benchmark

    rep = run_benchmark(
        gen_dirs=[d for d in args.gen.split(",") if d], real=[r for r in args.real.split(",") if r],
        genres=parse_genres(args.genres), sanity=args.sanity, workers=min(4, args.workers),
        limit_gen=args.limit_gen, limit_real=args.limit_real, cnn=args.cnn, cnn_budget=args.cnn_budget,
        n_boot=args.boot, extract_only=args.extract_only, findings_only=args.findings_only,
        fma_plausible=tuple(g for g in args.fma_plausible.split(",") if g and g != "none"),
    )
    rep["args"] = vars(args)
    out = os.path.join(BENCH_DIR, args.tag)
    rp.write(rep, out, args.tag)
    print(f"written {out}/" + ("report.md" if "comparisons" in rep else "findings.json") + "".join(f", findings_{s}.md" for s in rep.get("findings") or {}))


if __name__ == "__main__":
    main()

"""Compare the reconstruction with the published one: figures/results and figures/reprojections.

    python make_figures.py [--runs runs] [--out figures]

Also writes scores.json (which share of the atoms was found, and so on) and reprojection_errors.txt.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from plotting import reprojections, results
from reconstruct import RUNS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=RUNS, help="folder made by reconstruct.py")
    parser.add_argument("--out", type=Path, default=RUNS.parent / "figures")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for figure in (results, reprojections):
        figure.make(args.runs / "final", args.out)
    print(f"wrote results and reprojections to {args.out}")

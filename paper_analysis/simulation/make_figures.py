"""Make every figure of the simulated particles, and its numbers, in figures/.

    python make_figures.py [summary sweeps misalignment amplitudes priors gold] [--baselines]

Needs the runs of reconstruct.py. With --baselines, sweeps and misalignment also compare with INR and
GENFIRE, whose volumes must be in baselines/, and everything goes to figures/with_baselines/. The summary
is only made with --baselines.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plotting import amplitudes, gold, misalignment, panels, priors, summary, sweeps
from plotting.panels import DARK, FONT, METHODS
from plotting.scoring import Truth, load_baseline, load_ours

FIGURES = {"summary": summary, "sweeps": sweeps, "misalignment": misalignment, "amplitudes": amplitudes,
           "priors": priors, "gold": gold}


def load_sweeps(truth, baselines) -> dict:
    """{(method, run): reconstruction} for every run of the sweeps."""
    results = {}
    for run in sweeps.RUNS:
        results["gs", run] = load_ours(run, truth)
        for baseline in baselines:
            results[baseline, run] = load_baseline(baseline, run, truth)
        for method in ("gs", *baselines):
            scores = results[method, run].scores()
            print(f"{run:12s} {METHODS[method]:18s}", "  ".join(f"{k} {v:.3f}" for k, v in scores.items()), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figures", nargs="*", metavar="FIGURE", help=f"any of: {', '.join(FIGURES)} (default: all)")
    parser.add_argument("--baselines", action="store_true", help="also show INR and GENFIRE, from baselines/")
    args = parser.parse_args()
    chosen = args.figures or [name for name in FIGURES if args.baselines or name != "summary"]
    if not set(chosen) <= set(FIGURES):
        parser.error(f"choose from {', '.join(FIGURES)}")
    if "summary" in chosen and not args.baselines:
        parser.error("summary compares with INR and GENFIRE, so it needs --baselines")

    baselines = ("inr", "genfire") if args.baselines else ()
    if baselines:
        panels.FIGURES = panels.FIGURES / "with_baselines"
    truth, results = Truth(), None
    with plt.rc_context({**FONT, **DARK}):
        for name in chosen:
            if name in ("summary", "sweeps"):
                results = results or load_sweeps(truth, baselines)
                FIGURES[name].make(truth, results)
            elif name == "misalignment":
                misalignment.make(truth, with_inr=args.baselines)
            else:
                FIGURES[name].make(truth)

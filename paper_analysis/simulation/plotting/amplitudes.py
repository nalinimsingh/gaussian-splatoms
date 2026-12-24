"""Figure amplitudes: Fe and Pt atoms differ in brightness, at every level of every sweep."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

from .panels import ATOM_COLORS, LARGE_FONT, save, save_numbers
from .scoring import MATCH_DISTANCE, align, load_bright_atoms
from .sweeps import RUNS, SWEEPS

TITLES = {"missing_wedge": "Missing Wedge", "angular_step": "Angular Step", "noise": "Electron Dose"}


def make(truth) -> None:
    amplitudes = {run: amplitudes_by_element(run, truth) for run in RUNS}
    with plt.rc_context(LARGE_FONT):
        save(draw_histograms(amplitudes), "amplitudes")
    save_numbers({run: {element: {"atoms": len(values), "median": np.median(values), "mean": np.mean(values)}
                        for element, values in elements.items()} for run, elements in amplitudes.items()}, "amplitudes")


def amplitudes_by_element(run, truth) -> dict:
    """Amplitudes of the atoms that match a true Fe or Pt atom."""
    atoms = load_bright_atoms(run)
    distances, nearest = cKDTree(truth.positions).query(align(atoms.positions, truth.positions)[0])
    elements = np.where(distances <= MATCH_DISTANCE, truth.species[nearest], "")
    return {element: atoms.amplitudes[elements == element] for element in ("Fe", "Pt")}


def draw_histograms(amplitudes):
    shown = [values for runs in SWEEPS.values() for run in runs for values in amplitudes[run].values()]
    low, high = np.percentile(np.concatenate(shown), [0.5, 99.5])
    margin = 0.04 * (high - low)
    bins = np.linspace(low - margin, high + margin, 41)

    figure, axes = plt.subplots(3, 4, figsize=(9.2, 7.75), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.14, right=0.995, top=0.90, bottom=0.10, wspace=0.12, hspace=0.62)
    highest = 0
    for row, letter, (sweep, runs) in zip(axes, "abc", SWEEPS.items()):
        for ax, (run, (_, title)) in zip(row, runs.items()):
            for element, values in amplitudes[run].items():
                counts, *_ = ax.hist(values, bins=bins, color=ATOM_COLORS[element], alpha=0.55, edgecolor="none")
                ax.axvline(np.median(values), color=ATOM_COLORS[element], ls="--", lw=1.0, alpha=0.9)
                highest = max(highest, counts.max())
            ax.set_title(title, fontsize=15, pad=4)
            ax.tick_params(length=3, pad=2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Gaussian Amplitude")
        row[0].set_ylabel("Count")
        row[0].text(-0.78, 1.18, letter, transform=row[0].transAxes, fontsize=16, fontweight="bold",
                    ha="center", va="bottom")
        row[0].text(-0.62, 0.5, TITLES[sweep], transform=row[0].transAxes, rotation=90, va="center", ha="center",
                    fontsize=22, fontweight="bold")
    axes[0, 0].set_ylim(0, np.ceil(1.08 * highest))
    figure.legend(loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=3, frameon=False, fontsize=12, handles=[
        *(Line2D([], [], color=ATOM_COLORS[element], lw=4, alpha=0.7, label=element) for element in ("Fe", "Pt")),
        Line2D([], [], color="0.75", ls="--", lw=1.1, label="Median")])
    return figure

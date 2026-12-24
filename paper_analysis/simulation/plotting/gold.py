"""Figure gold: the same reconstruction on a FePt and on an Au particle."""

import matplotlib.pyplot as plt

from .panels import atom_legend, draw_scale_bar, label_row, save, save_numbers
from .scoring import Truth, load_ours
from .sweeps import draw_column


def make(truth) -> None:
    gold = Truth("Au_NP")
    columns = {("FePt", "Ground truth (FePt)"): (truth, truth),
               ("FePt", "Gaussian Splatoms"): (truth, load_ours("range_70", truth)),
               ("Au", "Ground truth (Au)"): (gold, gold),
               ("Au", "Gaussian Splatoms"): (gold, load_ours("gold", gold))}
    save_numbers(columns["Au", "Gaussian Splatoms"][1].scores(), "gold_scores")
    save(draw(columns), "gold")


def draw(columns):
    figure = plt.figure(figsize=(5.5, 4.85))
    grid = figure.add_gridspec(5, 5, height_ratios=[1, 1, 1, 0.28, 0.22], width_ratios=[1, 1, 0.28, 1, 1],
                               hspace=0.06, wspace=0.04, left=0.08, right=0.995, top=0.90, bottom=0.02)
    for column, ((_, title), (truth, shown)) in zip((0, 1, 3, 4), columns.items()):
        panels = [figure.add_subplot(grid[row, column]) for row in range(3)]
        draw_column(panels, truth, shown)
        panels[0].set_title(title, fontsize=6.5, pad=2)
        if column == 0:
            draw_scale_bar(panels[0], truth.width)
            for ax, label in zip(panels, ("Reconstruction", "Fourier transform", "Atom trace")):
                label_row(ax, label, fontsize=6.5, distance=0.22)
        if shown is not truth:
            match, caption = shown.atoms, figure.add_subplot(grid[3, column])
            caption.set_axis_off()
            caption.text(0.5, 0.72, f"TPR {100 * match.tpr:.0f}%   FPR {100 * match.fpr:.0f}%   RMSD {match.rmsd:.2f} Å",
                         transform=caption.transAxes, ha="center", va="top", fontsize=4.8)

    for first, particle in ((0, "FePt"), (3, "Au")):
        left, right = (grid[0, column].get_position(figure) for column in (first, first + 1))
        figure.text((left.x0 + right.x1) / 2, 0.965, particle, ha="center", va="bottom", fontsize=8, fontweight="medium")
    legend = figure.add_subplot(grid[4, :])
    legend.set_axis_off()
    legend.legend(handles=atom_legend(("Fe", "Pt", "Au"), size=3.2), loc="center", ncol=6, frameon=False)
    return figure

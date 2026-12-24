"""One figure per sweep: missing wedge, angular step, or noise, getting harder to the right.

Figures: missing_wedge, angular_step and noise. With baselines, one of each against inr and genfire.
"""

import matplotlib.pyplot as plt

from .panels import DARK, METHODS, atom_legend, draw_atoms, draw_image, draw_nothing, draw_scale_bar, draw_zoom, \
    label_row, methods_in, save, save_numbers, square_grid

# Sweep: {run: (value, column title)}
SWEEPS = {
    "missing_wedge": {f"range_{tilt}": (tilt, f"±{tilt}°") for tilt in (90, 70, 50, 30)},
    "angular_step": {name: (step, f"Δ{step}°")
                     for name, step in (("range_70", 2), ("step_4", 4), ("step_8", 8), ("step_16", 16))},
    "noise": {name: (7 * 10.0**power, rf"$7\times10^{{{power}}}$ e$^{{-}}$/Å$^{{2}}$")
              for name, power in (("range_70", 5), ("fluence_7e4", 4), ("fluence_7e3", 3), ("fluence_7e2", 2))},
}
RUNS = list(dict.fromkeys(run for sweep in SWEEPS.values() for run in sweep))


def make(truth, results) -> None:
    methods = methods_in(results)
    for sweep, runs in SWEEPS.items():
        save_numbers({run: {"level": level, **{method: results[method, run].scores() for method in methods}}
                      for run, (level, _) in runs.items()}, f"{sweep}_scores")
        for baseline in methods[1:] or [None]:
            with plt.style.context(["default", DARK]):
                save(draw_sweep(truth, results, runs, baseline), f"{sweep}_{baseline}" if baseline else sweep)


def draw_sweep(truth, results, runs, baseline=None):
    """Columns: truth, then the runs. Rows: slice, Fourier transform and atoms, for each method."""
    gap = 0.25                                    # between the methods, in rows
    if baseline:
        height, rows, margin = 0.95 * (6 + gap) + 0.35, [1, 1, 1, gap, 1, 1, 1, 0.16], 0.04
    else:
        height, rows, margin = 3.3, [1, 1, 1, 0.16], 0.075
    figure, grid = square_grid(height, 1 + len(runs), rows, hspace=0.06, left=0.135, right=0.995,
                               top=1 - margin, bottom=margin)
    for first_row, method in ((0, "gs"), (4, baseline)) if baseline else ((0, "gs"),):
        panels = [figure.add_subplot(grid[first_row + row, 0]) for row in range(3)]
        if method == "gs":
            draw_column(panels, truth, truth)
            draw_scale_bar(panels[0], truth.width)
            panels[0].set_title("Ground truth", fontsize=8.5, pad=3)
        else:
            for ax in panels:
                draw_nothing(ax, truth.width)
        for ax, label in zip(panels, ("Reconstruction", "FFT", "Atom Trace")):
            label_row(ax, label)
        top, bottom = panels[0].get_subplotspec().get_position(figure), panels[2].get_subplotspec().get_position(figure)
        figure.text(top.x0 - 0.06, (bottom.y0 + top.y1) / 2, METHODS[method], rotation=90, ha="right", va="center",
                    fontsize=9.5, fontweight="bold")

        for column, (run, (_, title)) in enumerate(runs.items(), start=1):
            panels = [figure.add_subplot(grid[first_row + row, column]) for row in range(3)]
            draw_column(panels, truth, results[method, run])
            if method == "gs":
                panels[0].set_title(title, fontsize=8.5, pad=3)

    legend = figure.add_subplot(grid[-1, :])
    legend.set_axis_off()
    legend.legend(handles=atom_legend(), loc="center", ncol=5, frameon=False, columnspacing=1.4, handlelength=1.6,
                  fontsize=8.5)
    return figure


def draw_column(panels, truth, shown) -> None:
    """Slice, Fourier transform and atoms of the truth or of a reconstruction."""
    draw_image(panels[0], shown.slice, truth.width)
    draw_zoom(panels[0], shown.slice, truth.width, linewidth=0.5)
    draw_image(panels[1], shown.fft, truth.width, cmap="magma")
    draw_atoms(panels[2], truth, None if shown is truth else shown.slab_atoms)

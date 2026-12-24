"""What small errors in the poses do to a reconstruction, and how well the methods correct them."""

from .panels import METHODS, atom_legend, draw_atoms, draw_image, draw_nothing, draw_scale_bar, draw_zoom, \
    label_row, methods_in, save, save_numbers, square_grid
from .scoring import load_baseline, load_ours

TITLES = {"range_70": "±70°", "misaligned": "±70° misaligned", "misaligned_corrected": "±70° + correction"}


def make(truth, with_inr=False) -> None:
    results = {("gs", run): load_ours(run, truth) for run in TITLES}
    if with_inr:
        results.update({("inr", run): load_baseline("inr", run, truth, refine=True) for run in TITLES})
    save(draw_reconstructions(truth, results), "misalignment")
    save_numbers({run: {method: results[method, run].scores() for method in methods_in(results)} for run in TITLES},
                 "misalignment_scores")


def draw_reconstructions(truth, results):
    """Columns: truth, then the runs. Rows: slice and atoms, for each method."""
    methods, gap = methods_in(results), 0.42      # between the methods, in rows
    rows, margin = ([1, 1, gap, 1, 1], 0.07) if len(methods) > 1 else ([1, 1], 0.13)
    figure, grid = square_grid(1.22 * sum(rows) + 0.55, 1 + len(TITLES), rows, hspace=0.04,
                               left=0.10, right=0.995, top=1 - margin, bottom=margin)
    for first_row, method in zip((0, 3), methods):
        for column, run in enumerate((None, *TITLES)):
            slice_ax, atoms_ax = (figure.add_subplot(grid[first_row + row, column]) for row in range(2))
            if run is None:
                name = METHODS[method].replace(" ", "\n")
                label_row(slice_ax, name)
                label_row(atoms_ax, f"{name}\nAtom Trace")
                if method != "gs":
                    draw_nothing(slice_ax, truth.width)
                    draw_nothing(atoms_ax, truth.width)
                    continue
                draw_scale_bar(slice_ax, truth.width)
            shown = truth if run is None else results[method, run]
            draw_image(slice_ax, shown.slice, truth.width)
            draw_zoom(slice_ax, shown.slice, truth.width, linewidth=0.5)
            draw_atoms(atoms_ax, truth, None if run is None else shown.slab_atoms)
            if method == "gs":
                slice_ax.set_title("Ground truth" if run is None else TITLES[run], pad=3, fontsize=8.5)
    figure.legend(handles=atom_legend(), loc="lower center", bbox_to_anchor=(0.52, -0.01), ncol=5, frameon=False,
                  fontsize=8.5)
    return figure

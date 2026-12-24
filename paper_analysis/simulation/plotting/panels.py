"""Panels, colors and styles shared by several figures."""

import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from get_data import HERE

from .scoring import in_slab

FIGURES = HERE / "figures"

ATOM_COLORS = {"Fe": "#E69F00", "Pt": "#3B73B9", "Au": "#C9A227"}
METHODS = {"gs": "Gaussian Splatoms", "inr": "INR", "genfire": "GENFIRE"}
COLORS = {"gs": "#00A63E", "inr": "#C9B3E0", "genfire": "#56B4E9"}
MARKERS = {"gs": "o", "inr": "s", "genfire": "D"}
MISSED, FALSE = "#2CA02C", "#E31A1C"

FONT = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5, "axes.titlesize": 7.5, "axes.labelsize": 6.5,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
}
LARGE_FONT = {
    **FONT, "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "axes.linewidth": 1.0,
}


def colors(background, ink) -> dict:
    return {**{key: background for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor")},
            **{key: ink for key in ("text.color", "axes.labelcolor", "axes.edgecolor", "xtick.color", "ytick.color",
                                    "axes.titlecolor", "legend.labelcolor")}}


DARK = colors("black", "white")


def save(figure, name, dpi=600) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.pdf", dpi=600, bbox_inches="tight")
    figure.savefig(FIGURES / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {FIGURES.relative_to(HERE)}/{name}.pdf and .png", flush=True)


def save_numbers(numbers, name) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / f"{name}.json").write_text(json.dumps(numbers, indent=2))


def methods_in(results) -> list:
    """The methods with reconstructions in ``results``, which is {(method, run): reconstruction}."""
    return [method for method in METHODS if any(method == key[0] for key in results)]


# ---------------------------------------------------------------- panels


def frame(ax, color="white", linewidth=0.7) -> None:
    """No ticks, and a thin frame."""
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(visible=True, color=color, linewidth=linewidth, zorder=10, clip_on=False)


def draw_image(ax, image, width, cmap="inferno", color="white") -> None:
    """A slice, or its Fourier transform; ``width`` is in Å."""
    half = width / 2
    ax.imshow(image.T, cmap=cmap, origin="lower", vmin=0, vmax=1, extent=(-half, half, -half, half))
    frame(ax, color)


def draw_scale_bar(ax, width, fontsize=6) -> None:
    left, bottom = -width / 2 + 2, -width / 2 + 5
    ax.plot([left, left + 20], [bottom, bottom], color="white", lw=1.2)
    ax.text(left + 10, bottom + 3, "2 nm", color="white", ha="center", fontsize=fontsize)


def draw_zoom(ax, image, width, center=(-12.0, 12.0), half=4.5, linewidth=0.7) -> None:
    """Magnify a square of a slice in the lower right corner. ``center`` and ``half`` are in Å."""
    corner = center[0] - half, center[1] - half
    zoom = ax.inset_axes([0.595, 0, 0.405, 0.405])
    zoom.imshow(image.T, cmap="inferno", origin="lower", vmin=0, vmax=1, interpolation="nearest",
                extent=(-width / 2, width / 2, -width / 2, width / 2))
    zoom.set(xlim=(corner[0], corner[0] + 2 * half), ylim=(corner[1], corner[1] + 2 * half), xticks=[], yticks=[])
    zoom.spines[:].set_color("white")
    zoom.spines[:].set_linewidth(linewidth)
    ax.add_patch(Rectangle(corner, 2 * half, 2 * half, fill=False, ec="white", lw=linewidth, zorder=5))


def draw_atoms(ax, truth, match=None, size=2.0, crosses=None) -> None:
    """The atoms near the slice: the true ones, or which of them were found if a ``match`` is given."""
    crosses = crosses or dict(s=3.6, linewidths=0.35, zorder=2)
    near = in_slab(truth.positions)
    dots = dict(c=[ATOM_COLORS[symbol] for symbol in truth.species[near]], lw=0)
    if match is None:
        ax.scatter(*truth.positions[near][:, [0, 2]].T, s=size, **dots)
    else:
        ax.scatter(*truth.positions[near][:, [0, 2]].T, s=1.6, zorder=1, alpha=0.25, **dots)
        ax.scatter(*match.false[:, [0, 2]].T, c=FALSE, marker="x", **crosses)
        ax.scatter(*match.found[:, [0, 2]].T, s=2.0, c="white", lw=0, zorder=3)
        ax.scatter(*match.missed[:, [0, 2]].T, s=2.0, facecolors="none", edgecolors=MISSED, lw=0.35, zorder=3)
    half = truth.width / 2
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal")
    frame(ax)


def draw_nothing(ax, width) -> None:
    """An empty square, to keep a place in the grid."""
    ax.set(xlim=(-width / 2, width / 2), ylim=(-width / 2, width / 2), aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def label_row(ax, text, fontsize=8.5, distance=0.08) -> None:
    ax.set_ylabel(text, fontsize=fontsize, linespacing=1.1)
    ax.yaxis.set_label_coords(-distance, 0.5)


def atom_legend(species=("Fe", "Pt"), size=3) -> list:
    dot = lambda face, label, **style: Line2D(  # noqa: E731
        [], [], **{**dict(marker="o", ls="none", ms=size, mfc=face, mec="none", label=label), **style})
    return [*(dot(ATOM_COLORS[symbol], f"{symbol} (GT)") for symbol in species),
            dot("white", "Found"), dot("none", "Missed", mec=MISSED),
            dot(FALSE, "False positive", marker="x", ms=0.87 * size, color=FALSE, mec=FALSE)]


def square_grid(figure_height, columns, height_ratios, hspace, left, right, top, bottom):
    """A black figure and a grid whose cells are square, with equal gaps between rows and columns."""
    rows = len(height_ratios)
    row_height = (top - bottom) / (rows + hspace * (rows - 1))
    image_height = row_height * rows / sum(height_ratios)
    wspace = hspace * row_height / image_height
    column_width = (right - left) / (columns + wspace * (columns - 1))
    figure = plt.figure(figsize=(image_height * figure_height / column_width, figure_height), facecolor="black")
    return figure, figure.add_gridspec(rows, columns, height_ratios=height_ratios, hspace=hspace, wspace=wspace,
                                       left=left, right=right, top=top, bottom=bottom)

"""Results figure: our reconstruction against GENFIRE, and its scores.

One row of panels per slice plane: 3D render | slice with surface and core zooms | FFT slice.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from get_data import PIXEL_SIZE

from .scoring import Comparison, compare

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
    "pdf.fonttype": 42, "figure.facecolor": "black", "axes.facecolor": "black",
    "text.color": "white", "axes.labelcolor": "white",
}
CMAP = "inferno"
RENDER_COLORS = {"Fe": "#E69F00", "Pt": "#3B73B9"}
DOT_COLORS = {"Fe": "#FF9F1A", "Pt": "#2F6BFF"}
ZOOM_COLORS = {"surface": "#55B8B2", "core": "#E6A1B2"}
ZOOM_FACTOR = {"surface": 6.0, "core": 3.2}
# Per slice: normal axis, (horizontal, vertical) axes, whether up is positive, label,
# and hand-placed (row, column) shifts of the zoom boxes.
PLANES = (
    dict(axis=2, across=0, down=1, flip=False, label="In Missing Wedge",
         shift={"surface": (20, -10), "core": (20, 3)}),
    dict(axis=1, across=0, down=2, flip=True, label="Not In Missing Wedge",
         shift={"surface": (42, -10), "core": (36, 15)}),
)
DOT_SLAB = 0.75       # Å: atoms this close to the slice are drawn as dots


def make(run, out) -> None:
    comparison = compare(run)
    for name, value in comparison.scores.items():
        print(f"  {name:18s} {value if isinstance(value, int) else round(value, 4)}")
    (out / "scores.json").write_text(json.dumps(comparison.scores, indent=1))
    with plt.rc_context(STYLE):
        figure = build_figure(comparison)
        figure.savefig(out / "results.pdf", dpi=600, bbox_inches="tight")
        figure.savefig(out / "results.png", dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------- slices


def slice_image(volume, plane, index):
    image = np.take(volume, index, axis=plane["axis"]).T
    return image[::-1] if plane["flip"] else image


def atomic_plane(c: Comparison, axis: int) -> int:
    """Index of the atomic plane nearest the centre: a peak of the mean intensity along ``axis``."""
    profile = 0
    for volume in (c.genfire, c.volume):
        middle = tuple(slice(None) if k == axis else slice(n // 4, 3 * n // 4) for k, n in enumerate(volume.shape))
        line = volume[middle].mean(axis=tuple(k for k in range(3) if k != axis))
        profile = profile + line / line.max()
    centre = len(profile) // 2
    peaks = [i for i in range(centre - 8, centre + 8) if profile[i - 1] <= profile[i] > profile[i + 1]]
    return min(peaks, key=lambda i: (abs(i - centre), -profile[i]))


def atoms_near_slice(c: Comparison, positions, plane, index):
    """(column, row) pixels of the atoms close to a slice, and which atoms they are."""
    voxels = (positions - c.origin) / PIXEL_SIZE
    near = np.abs(voxels[:, plane["axis"]] - index) * PIXEL_SIZE <= DOT_SLAB
    rows = voxels[near, plane["down"]]
    if plane["flip"]:
        rows = c.genfire.shape[plane["down"]] - 1 - rows
    return np.column_stack((voxels[near, plane["across"]], rows)), near


def zoom_boxes(image, plane):
    """(row, column, height, width) of the surface and core zooms, placed on the GENFIRE slice."""
    boxes = {}
    for name, factor in ZOOM_FACTOR.items():
        size = np.array([int(round(n / factor)) for n in image.shape])
        if name == "core":
            corner = (np.array(image.shape) - size) // 2
        else:                                # the particle's left edge, a third of the way across
            bright = np.argwhere(image >= 0.12 * image.max())
            edge = bright[bright[:, 1] <= np.percentile(bright[:, 1], 5)]
            corner = np.array([int(round(np.median(edge[:, 0]))) - size[0] // 2,
                               int(round(np.percentile(bright[:, 1], 1))) - size[1] // 3])
        limit = np.array(image.shape) - size
        corner = np.clip(np.clip(corner, 0, limit) + plane["shift"][name], 0, limit)
        boxes[name] = (*corner, *size)
    return boxes


# ---------------------------------------------------------------- panels


def draw_image(axis, image, vmin, vmax, frame="white", linewidth=1.2):
    axis.imshow(image, cmap=CMAP, vmin=vmin, vmax=vmax)
    finish(axis, frame, linewidth)


def finish(axis, frame, linewidth=2.6):
    """No ticks, and a coloured frame."""
    axis.set(xticks=[], yticks=[])
    axis.spines[:].set_visible(False)
    axis.add_patch(Rectangle((0, 0), 1, 1, transform=axis.transAxes, fill=False, edgecolor=frame,
                             linewidth=linewidth, clip_on=False, zorder=12))


def draw_dots(axis, pixels, species, box, factor, frame):
    row, column, height, width = box
    x, y = pixels[:, 0] - column, pixels[:, 1] - row
    inside = (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)
    for symbol, color in DOT_COLORS.items():
        chosen = inside & (species == symbol)
        axis.scatter(x[chosen], y[chosen], s=(1.15 * factor) ** 2, facecolors=color, edgecolors=color,
                     linewidths=0.15 * factor, zorder=5)
    axis.set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5), aspect="equal")
    finish(axis, frame)


def draw_particle(axis, atoms, species, normal, position):
    """The published particle as balls, with the atoms of one slice highlighted."""
    elevation, azimuth = np.deg2rad(22), np.deg2rad(-52)
    view = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    up = np.cross(view, right)

    shown = slice(None, None, max(1, len(atoms) // 12000))
    centred = atoms[shown] - atoms.mean(axis=0)
    x, y, depth = centred @ right, centred @ up, centred @ view
    in_slice = np.abs(atoms[shown][:, normal] - position) <= 1.0
    nearness = (depth - depth.min()) / np.ptp(depth)
    base = np.array([to_rgb(RENDER_COLORS[s]) for s in species[shown]])
    for highlighted in (False, True):
        i = np.flatnonzero(in_slice == highlighted)
        i = i[np.argsort(depth[i])]          # far to near
        shade = nearness[i, None]
        axis.scatter(
            x[i], y[i], s=(5 + 7 * nearness[i]) * (1.08 if highlighted else 0.92), alpha=0.98, rasterized=True,
            c=np.clip(base[i] * (0.48 + 0.20 * shade) if highlighted else 0.52 + base[i] * (0.34 + 0.10 * shade), 0, 1),
            edgecolors="#202020" if highlighted else "#A0A0A0", linewidths=0.30 if highlighted else 0.16,
            zorder=3 if highlighted else 2)

    width, height = np.ptp(x), np.ptp(y)
    corner = np.array([x.min() - 0.08 * width, y.min() - 0.08 * height])
    for k, (color, label) in enumerate((("#D73027", "[100]"), ("#1A9850", "[010]"), ("#4575B4", "[001]"))):
        arrow = np.array([right[k], up[k]])
        arrow *= 0.12 * min(width, height) / np.linalg.norm(arrow)
        axis.annotate("", xy=corner + arrow, xytext=corner, zorder=5, arrowprops=dict(
            arrowstyle="-|>", color=color, linewidth=0.9, shrinkA=0, shrinkB=0, mutation_scale=6))
        axis.text(*(corner + 1.55 * arrow), label, fontsize=8, ha="center", va="center", zorder=6)
    axis.set(xlim=(x.min() - 0.22 * width, x.max() + 0.22 * width),
             ylim=(y.min() - 0.22 * height, y.max() + 0.22 * height), aspect="equal")
    axis.set_axis_off()


def draw_letter(axis, letter, y=0.975):
    axis.text(0.025, y, letter, transform=axis.transAxes, ha="left", va="top", fontsize=18, fontweight="bold", zorder=20)


# ---------------------------------------------------------------- the figure


def build_figure(c: Comparison):
    # Sizes in inches. Each method is one tile pair (zoom image over its dots) high.
    tile, label_w, render_w = 1.15, 0.42, 2.705
    panel, gap, column_gap, method_gap, row_gap = 2 * tile, 0.06, 0.05, 0.26, 0.42
    title_h, colorbar_h, colorbar_gap, below = 0.34, 0.11, 0.08, 0.62
    row_h = 2 * panel + method_gap
    widths = (label_w + render_w, 2 * tile + panel + 2 * gap, panel)
    panels_h = 2 * row_h + row_gap + title_h
    fig_w, fig_h = sum(widths) + 2 * column_gap, panels_h + below

    log_fft = lambda v: np.log10(np.abs(np.fft.fftshift(np.fft.fftn(v.astype(float)))) + 1e-8)  # noqa: E731
    methods = (("Gaussian Splatoms", c.volume, log_fft(c.volume), c.atoms, c.species),
               ("GENFIRE", c.genfire, log_fft(c.genfire), c.published_atoms, c.published_species))

    figure = plt.figure(figsize=(fig_w, fig_h))
    outer = figure.add_gridspec(2, 3, width_ratios=widths, left=0, right=1, bottom=(0.07 * panels_h + below) / fig_h,
                                top=1 - title_h / fig_h, wspace=column_gap / (sum(widths) / 3), hspace=row_gap / row_h)
    letters = iter("abcdef")
    axes = {}                                # the axes of every (plane, method), to place titles and keys
    for row, plane in enumerate(PLANES):
        index = atomic_plane(c, plane["axis"])
        left = outer[row, 0].subgridspec(1, 2, width_ratios=(label_w, render_w), wspace=0)
        render = figure.add_subplot(left[0, 1])
        draw_particle(render, c.published_atoms, c.published_species, plane["axis"],
                      c.origin[plane["axis"]] + PIXEL_SIZE * index)
        label = figure.add_subplot(left[0, 0])
        label.set_axis_off()
        draw_letter(label, next(letters), y=1 - 0.025 * panel / row_h)
        label.text(0.62, 0.5, plane["label"], transform=label.transAxes, rotation=90, ha="center", va="center",
                   fontsize=16, fontweight="bold")

        middle = outer[row, 1].subgridspec(2, 3, width_ratios=(tile, panel, tile),
                                           wspace=gap / ((2 * tile + panel) / 3), hspace=method_gap / panel)
        right = outer[row, 2].subgridspec(2, 1, hspace=method_gap / panel)
        boxes = zoom_boxes(slice_image(c.genfire, plane, index), plane)
        slice_letter, fft_letter = next(letters), next(letters)
        for m, (name, volume, fft, atoms, species) in enumerate(methods):
            image = slice_image(volume, plane, index)
            brightest = np.percentile(image, 99.7)
            pixels, near = atoms_near_slice(c, atoms, plane, index)
            ax = axes[row, m] = {"slice": figure.add_subplot(middle[m, 1])}
            draw_image(ax["slice"], image, 0, brightest)
            for zoom, column in (("surface", 0), ("core", 2)):
                y, x, h, w = box = boxes[zoom]
                color = ZOOM_COLORS[zoom]
                tiles = middle[m, column].subgridspec(2, 1, hspace=0)
                ax[zoom], ax[zoom + " dots"] = figure.add_subplot(tiles[0]), figure.add_subplot(tiles[1])
                draw_image(ax[zoom], image[y:y + h, x:x + w], 0, brightest, frame=color, linewidth=2.6)
                draw_dots(ax[zoom + " dots"], pixels, species[near], box, ZOOM_FACTOR[zoom], color)
                ax["slice"].add_patch(Rectangle((x - 0.5, y - 0.5), w, h, fill=False, edgecolor=color,
                                                linewidth=1.6, zorder=10))
            ax["fft"] = figure.add_subplot(right[m])
            central = [np.take(fft, n // 2, axis=k).ravel() for k, n in enumerate(fft.shape)]
            draw_image(ax["fft"], slice_image(fft, plane, fft.shape[plane["axis"]] // 2),
                       *np.percentile(np.concatenate(central), [1, 99]))
            if m == 0:
                draw_letter(ax["slice"], slice_letter)
                draw_letter(ax["fft"], fft_letter)
            top, bottom = ax["surface"].get_position(), ax["surface dots"].get_position()
            figure.text(top.x0 - 0.004, (bottom.y0 + top.y1) / 2, name, ha="right", va="center", rotation=90,
                        fontsize=10.5, zorder=20,
                        path_effects=[patheffects.withStroke(linewidth=1.6, foreground="black")])
        if row == 0:
            render_box = left[0, 1].get_position(figure)

    # 10 Å scale bar.
    first = axes[0, 0]["slice"]
    h, w = slice_image(c.genfire, PLANES[0], 0).shape
    first.plot([0.92 * w - 10 / PIXEL_SIZE, 0.92 * w], [0.92 * h] * 2, color="white", linewidth=1.8, solid_capstyle="butt")
    first.text(0.92, 0.08, "10 Å", transform=first.transAxes, ha="right", va="bottom", fontsize=6.5)

    # Column titles.
    centre = lambda box: (box.x0 + box.x1) / 2  # noqa: E731
    surface, core = axes[0, 0]["surface"].get_position(), axes[0, 0]["core"].get_position()
    for x, title in ((centre(render_box), "3D Slice Render"), (centre(surface), "Surface"),
                     ((surface.x1 + core.x0) / 2, "Reconstruction Slice"), (centre(core), "Core"),
                     (centre(outer[0, 2].get_position(figure)), "Fourier Transform Slice")):
        figure.text(x, outer[0, 0].get_position(figure).y1 + 0.006, title, ha="center", va="bottom", fontsize=12)

    # Colorbars and Fe/Pt keys below the last row.
    for key, title in (("slice", "Normalized intensity"), ("fft", "Normalized log |FFT|")):
        box = axes[1, 1][key].get_position()
        bar_axis = figure.add_axes([box.x0, box.y0 - (colorbar_gap + colorbar_h) / fig_h, box.width, colorbar_h / fig_h])
        bar = figure.colorbar(ScalarMappable(cmap=CMAP), cax=bar_axis, orientation="horizontal", ticks=(0, 0.5, 1))
        bar_axis.tick_params(colors="white", labelsize=7, length=2.5)
        bar.outline.set_edgecolor("white")
        bar.set_label(title, fontsize=9, labelpad=2)
    dots = [Line2D([], [], marker="o", linestyle="none", markersize=6.5, color=color, markeredgewidth=0.6, label=symbol)
            for symbol, color in DOT_COLORS.items()]
    for key in ("surface dots", "core dots"):
        box = axes[1, 1][key].get_position()
        figure.legend(handles=dots, loc="center", ncol=2, frameon=False, fontsize=9, borderpad=0, handletextpad=0.3,
                      columnspacing=0.9, bbox_to_anchor=(centre(box), box.y0 - (colorbar_gap + colorbar_h) / fig_h))
    return figure

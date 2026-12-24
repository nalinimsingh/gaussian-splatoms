"""The sweeps at a glance.

Figures: summary_inr and summary_genfire (one baseline, two levels per sweep, with accuracy curves),
summary_reconstructions (all methods, one hard level per sweep) and summary_accuracy (all curves).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from .panels import ATOM_COLORS, COLORS, LARGE_FONT, MARKERS, METHODS, colors, draw_atoms, draw_image, draw_zoom, save
from .scoring import in_slab
from .sweeps import SWEEPS

# Sweep: (title, x label, is the x axis logarithmic, does it run from high to low)
AXES = {"missing_wedge": ("Missing Wedge", "Tilt range ±θ (°)", False, True),
        "angular_step": ("Angular Step", "Angular step (°)", False, False),
        "noise": ("Electron Dose", r"Electron Dose (e$^{-}$/Å$^{2}$)", True, True)}
# An easy and a hard level of every sweep.
LEVELS = {"missing_wedge": {"range_70": "±70°", "range_50": "±50°"},
          "angular_step": {"range_70": r"$\Delta 2^\circ$", "step_8": r"$\Delta 8^\circ$"},
          "noise": {"range_70": r"$7\times10^{5}$ e$^{-}$/Å$^{2}$", "fluence_7e3": r"$7\times10^{3}$ e$^{-}$/Å$^{2}$"}}
INTENSITY, FFT = "Normalized intensity", "Normalized log |FFT|"
INK = "#1C1C1C"                                   # of the accuracy figure, which is white
ACCURACY_COLORS = {"gs": "#42BFB9", "inr": "#D18C91", "genfire": "#5C88B8"}


def make(truth, results) -> None:
    with plt.rc_context(LARGE_FONT):
        for baseline in ("inr", "genfire"):
            save(draw_summary(truth, results, baseline), f"summary_{baseline}", dpi=110)
        save(draw_reconstructions(truth, results), "summary_reconstructions", dpi=110)
    with plt.rc_context({**LARGE_FONT, **colors("white", INK), "axes.linewidth": 0.8}):
        save(draw_accuracy(results), "summary_accuracy", dpi=110)


class Page:
    """A figure laid out by hand, in inches from the lower left corner."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.figure = plt.figure(figsize=(width, height))

    def panel(self, x, y, width, height):
        return self.figure.add_axes([x / self.width, y / self.height, width / self.width, height / self.height])

    def text(self, x, y, text, **style):
        return self.figure.text(x / self.width, y / self.height, text, **{"ha": "center", "va": "bottom", **style})

    def side_text(self, x, y, text, **style):
        return self.text(x, y, text, rotation=90, va="center", **style)

    def letter(self, x, y, letter):
        self.text(x, y, letter, ha="left", fontsize=16, fontweight="bold")

    def colorbar(self, x, y, width, label, fontsize=8, ends_inside=False):
        """A horizontal color bar below an image whose lower edge is at ``y``."""
        bar = self.figure.colorbar(ScalarMappable(cmap="inferno"), cax=self.panel(x, y - 0.20, width, 0.12),
                                   orientation="horizontal", ticks=(0, 0.5, 1))
        bar.ax.set_xticklabels(["0", "0.5", "1"])
        bar.ax.tick_params(labelsize=fontsize, length=2.5, width=0.6, pad=1)
        if ends_inside:
            bar.ax.get_xticklabels()[0].set_ha("left")
            bar.ax.get_xticklabels()[-1].set_ha("right")
        bar.outline.set(edgecolor="white", linewidth=0.6)
        bar.set_label(label, fontsize=fontsize, labelpad=3)
        return bar.ax


def level_size(text) -> int:
    return 11 if "times" in text else 13


# ---------------------------------------------------------------- one baseline, two levels per sweep


def draw_summary(truth, results, baseline):
    image, gap, plot = 1.45, 0.06, 2.3
    pair, row_height, row_gap, bottom, left = 2 * image + gap, 2 * image + gap, 0.42, 0.78, 0.36
    x_level = left + 0.5
    x_method = {"gs": x_level + 0.34, baseline: x_level + 0.34 + pair + 0.36}
    x_plot = x_method[baseline] + pair + 0.95
    width = x_plot + plot + 0.77
    header, header_gap = (width - left - 0.77 - 3 * 0.08) / 4, 0.08
    y_header = bottom + 3 * row_height + 2 * row_gap + 0.32 + 0.38
    page = Page(width, y_header + header + 0.28 + 0.55)

    # The truth, four ways.
    page.letter(left - 0.18, y_header + header + 0.06, "a")
    panels = [page.panel(left + i * (header + header_gap), y_header, header, header) for i in range(4)]
    for i, name in enumerate(("3D Render", "Slice", "Atom Trace", "FFT")):
        page.text(left + i * (header + header_gap) + header / 2, y_header + header + 0.06, f"Ground Truth\n({name})",
                  fontsize=15)
    draw_particle(panels[0], truth, 2.2)
    draw_image(panels[1], truth.slice, truth.width)
    draw_scale_bar(panels[1], truth.width, 20, "2 nm")
    draw_zoom(panels[1], truth.slice, truth.width)
    draw_atoms(panels[2], truth, size=12)
    element_legend(panels[2], loc="lower right", borderaxespad=0.15)
    draw_image(panels[3], truth.fft, truth.width)

    for i, (sweep, (title, *_)) in enumerate(AXES.items()):
        y = bottom + (2 - i) * (row_height + row_gap)
        page.side_text(left + 0.25, y + row_height / 2, title, fontsize=22, fontweight="bold")
        page.letter(left - 0.14, y + row_height + 0.06, "bcd"[i])
        for method, x in x_method.items():
            if i == 0:
                page.text(x + pair / 2, y + row_height + 0.28, METHODS[method], fontsize=15)
                page.text(x + image / 2, y + row_height + 0.04, "Reconstruction", fontsize=13)
                page.text(x + 1.5 * image + gap, y + row_height + 0.04, "FFT", fontsize=13)
            for row, run in enumerate(LEVELS[sweep]):
                y_row = y + (1 - row) * (image + gap)
                draw_pair(page, x, y_row, image, gap, truth, results[method, run])
        for row, level in enumerate(LEVELS[sweep].values()):
            page.side_text(x_level + 0.17, y + (1 - row) * (image + gap) + image / 2, level, fontsize=level_size(level))

        half, y_plot = (plot - 0.16) / 2, y + (row_height - plot) / 2
        false = page.panel(x_plot, y_plot, plot, half)
        found = page.panel(x_plot, y_plot + half + 0.16, plot, half)
        style = {method: dict(color=COLORS[method], ms=6, lw=1.8) for method in METHODS}
        draw_curves(found, results, sweep, "tpr", "TPR (%)", (48, 102), style, x_label=False)
        draw_curves(false, results, sweep, "fpr", "FPR (%)", (-1.5, 76), style)
        page.figure.align_ylabels([found, false])
        if i == 0:
            legend = found.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=10,
                                  handlelength=1.6, handletextpad=0.4, borderaxespad=0.0,
                                  labelcolor=[COLORS[method] for method in METHODS],
                                  title="Atom Localization Accuracy", title_fontproperties=dict(size=15, weight="bold"))
            legend._legend_box.align = "center"
    for x in x_method.values():
        page.colorbar(x, bottom, image, INTENSITY)
        page.colorbar(x + image + gap, bottom, image, FFT)
    return page.figure


def draw_pair(page, x, y, image, gap, truth, shown):
    """A slice with its zoom, and its Fourier transform. Returns the slice's axes."""
    slice_ax, fft_ax = page.panel(x, y, image, image), page.panel(x + image + gap, y, image, image)
    draw_image(slice_ax, shown.slice, truth.width)
    draw_zoom(slice_ax, shown.slice, truth.width)
    draw_image(fft_ax, shown.fft, truth.width)
    return slice_ax


# ---------------------------------------------------------------- all methods, one hard level per sweep


def draw_reconstructions(truth, results):
    image, gap, method_gap, row_gap, bottom, left = 1.45, 0.06, 0.32, 0.42, 0.22, 0.36
    pair, x_images, x_title, x_level = 2 * image + gap, left + 0.82, left + 0.21, left + 0.62
    x_method = {method: x_images + i * (pair + method_gap) for i, method in enumerate(("genfire", "inr", "gs"))}
    images_width = 3 * pair + 2 * method_gap
    header, header_gap = (images_width - 3 * 0.16) / 4, 0.16
    y_header = bottom + 4 * image + 3 * row_gap + 1.20
    page = Page(x_images + images_width + 0.28, y_header + header + 0.78)

    # Ground truth visualizations
    page.letter(left - 0.02, y_header + header + 0.28, "a")
    label = page.side_text(x_title, y_header + header / 2, "Ground Truth", fontsize=13, fontweight="bold")
    x_header = [x_images + i * (header + header_gap) for i in range(4)]
    render, atoms, slice_ax, fft = (page.panel(x, y_header, header, header) for x in x_header)
    for x, title in zip(x_header, ("Render", "Atom Trace", "Slice", "FFT")):
        page.text(x + header / 2, y_header + header + 0.06, title, fontsize=15)
    draw_particle(render, truth, 1.6 * (header / image) ** 2)
    draw_atoms(atoms, truth, size=12 * (header / image) ** 2)
    atoms.spines[:].set_visible(False)
    element_legend(atoms, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, borderaxespad=0, handlelength=0.7,
                   columnspacing=0.8)
    draw_image(slice_ax, truth.slice, truth.width)
    draw_zoom(slice_ax, truth.slice, truth.width)
    draw_image(fft, truth.fft, truth.width)
    bars = [page.colorbar(x, y_header, header, text, fontsize=12, ends_inside=True)
            for x, text in zip(x_header[2:], (INTENSITY, FFT))]
    center_vertically(page.figure, [[render], [atoms, atoms.get_legend()], [label]], [slice_ax, fft, *bars])

    rows = {"range_70": ("Standard", r"$\pm70^\circ$,  $\Delta 2^\circ$,  $7\times10^{5}$ e$^{-}$/Å$^{2}$")}
    for sweep, levels in LEVELS.items():
        run, level = list(levels.items())[1]
        rows[run] = AXES[sweep][0], level
    for i, (run, (title, level)) in enumerate(rows.items()):
        y = bottom + (3 - i) * (image + row_gap)
        page.letter(left - 0.02, y + image + 0.06, "bcde"[i])
        page.side_text(x_title, y + image / 2, title, fontsize=13, fontweight="bold")
        page.side_text(x_level, y + image / 2, level, fontsize=level_size(level))
        for method, x in x_method.items():
            slice_ax = draw_pair(page, x, y, image, gap, truth, results[method, run])
            if i == 0:
                page.text(x + pair / 2, y + image + 0.34, METHODS[method], fontsize=15)
                page.text(x + image / 2, y + image + 0.08, "Reconstruction", fontsize=13)
                page.text(x + 1.5 * image + gap, y + image + 0.08, "FFT", fontsize=13)
                if method == "genfire":
                    draw_scale_bar(slice_ax, truth.width, 10, "1 nm", margin=6.8)
    return page.figure


def extent(figure, artists):
    """Lowest and highest pixel of some artists, once drawn."""
    boxes = [artist.get_window_extent(figure.canvas.get_renderer()) for artist in artists]
    return min(box.y0 for box in boxes), max(box.y1 for box in boxes)


def center_vertically(figure, groups, reference) -> None:
    """Move the first artist of every group so that the group is centered on the reference panels and their labels."""
    figure.canvas.draw()
    labels = [text for ax in reference for text in (ax.xaxis.label, *ax.get_xticklabels()) if text.get_text()]
    target = sum(extent(figure, reference + labels)) / 2
    for group in groups:
        shift = (target - sum(extent(figure, group)) / 2) / figure.bbox.height
        if isinstance(group[0], plt.Axes):
            box = group[0].get_position()
            group[0].set_position([box.x0, box.y0 + shift, box.width, box.height])
        else:
            group[0].set_y(group[0].get_position()[1] + shift)


# ---------------------------------------------------------------- accuracy of all methods


def draw_accuracy(results):
    rows = (("tpr", "TPR (%)", (60, 102), (60, 80, 100)), ("fpr", "FPR (%)", (0, 40), (0, 10, 20, 30, 40)),
            ("rmsd", "RMSD (Å)", (0, 0.45), (0.0, 0.2, 0.4)))
    width, height, column_gap, row_gap, left, bottom = 2.6, 1.9, 0.48, 0.24, 0.78, 0.58
    page = Page(left + 3 * width + 2 * column_gap + 0.28, bottom + 3 * height + 2 * row_gap + 0.78)
    page.text(page.width / 2, page.height - 0.10, "Atom Localization Accuracy", va="top", fontsize=15, fontweight="bold")
    # Gaussian Splatoms is larger, and on top.
    style = {method: dict(color=ACCURACY_COLORS[method], markeredgecolor="white",
                          **(dict(ms=7.2, lw=2.0, markeredgewidth=0.9, zorder=4) if method == "gs" else
                             dict(ms=5.2, lw=1.5, markeredgewidth=0.6))) for method in METHODS}

    panels = {}
    for column, sweep in enumerate(AXES):
        x = left + column * (width + column_gap)
        page.text(x + width / 2, page.height - 0.74, AXES[sweep][0], fontsize=15)
        for row, (score, label, limits, ticks) in enumerate(rows):
            ax = panels[row, column] = page.panel(x, bottom + (2 - row) * (height + row_gap), width, height)
            draw_curves(ax, results, sweep, score, label if column == 0 else "", limits, style, x_label=row == 2)
            ax.set_yticks(ticks)
            ax.tick_params(pad=2)
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, color="#E8E8E8", linewidth=0.5, zorder=0)
            if score == "tpr":
                draw_axis_break(ax)
    panels[0, 0].legend(loc="lower left", frameon=False, fontsize=9, handlelength=1.7, handletextpad=0.4, labelspacing=0.28,
                        borderaxespad=0.35, labelcolor=[ACCURACY_COLORS[method] for method in METHODS])
    align_labels(page.figure, [panels[row, 0] for row in range(3)], [panels[2, column] for column in range(3)])
    return page.figure


def draw_axis_break(ax) -> None:
    """Two slashes below a y axis that does not start at 0."""
    for top in (-0.006, -0.038):
        ax.plot([-0.011, 0.011], [top - 0.020, top], transform=ax.transAxes, clip_on=False, solid_capstyle="butt",
                color=INK, lw=1.05, zorder=6)


def align_labels(figure, left_panels, bottom_panels) -> None:
    """Put the y labels on one vertical line and the x labels on one horizontal line, close to the ticks."""
    figure.canvas.draw()
    box = lambda artist: artist.get_window_extent(figure.canvas.get_renderer())  # noqa: E731
    left = min(box(text).x0 for ax in left_panels for text in ax.get_yticklabels() if text.get_text()) - 6
    for ax in left_panels:
        ax.yaxis.set_label_coords(-0.10, 0.5)
        ax.yaxis.set_label_coords(-0.10 + (left - box(ax.yaxis.label).x1) / box(ax).width, 0.5)
    top = min(box(text).y0 for ax in bottom_panels for text in ax.get_xticklabels() if text.get_text()) - 3
    for ax in bottom_panels:
        ax.xaxis.label.set_va("top")
        ax.xaxis.set_label_coords(0.5, (top - box(ax).y0) / box(ax).height)


# ---------------------------------------------------------------- panels


def draw_curves(ax, results, sweep, score, y_label, limits, style, x_label=True) -> None:
    """One score of every method along a sweep."""
    _, label, logarithmic, reverse = AXES[sweep]
    levels = [level for level, _ in SWEEPS[sweep].values()]
    for method, name in METHODS.items():
        values = [results[method, run].scores()[score] * (1 if score == "rmsd" else 100) for run in SWEEPS[sweep]]
        ax.plot(levels, values, f"-{MARKERS[method]}", label=name, **{"zorder": 3, **style[method]})
    ax.set_ylabel(y_label, labelpad=4)
    ax.set_ylim(limits)
    if logarithmic:
        ax.set_xscale("log")
        ax.invert_xaxis()
    elif reverse:
        ax.set_xlim(max(levels) + 4, min(levels) - 4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelbottom=x_label)
    if x_label:
        ax.set_xlabel(label, labelpad=6)


def draw_scale_bar(ax, width, length, label, margin=2) -> None:
    left, bottom = -width / 2 + margin, -width / 2 + 3.2
    ax.plot([left, left + length], [bottom, bottom], color="white", lw=1.4, solid_capstyle="butt", zorder=6)
    ax.text(left + length / 2, bottom + 1.4, label, ha="center", va="bottom", fontsize=12, zorder=6,
            path_effects=[patheffects.withStroke(linewidth=2.5, foreground="black")])


def element_legend(ax, **style) -> None:
    dots = [Line2D([], [], marker="o", ls="none", ms=7, mfc=ATOM_COLORS[symbol], mec="none", label=symbol)
            for symbol in ("Fe", "Pt")]
    ax.legend(handles=dots, frameon=False, handletextpad=0.35, fontsize=13,
              labelcolor=[ATOM_COLORS["Fe"], ATOM_COLORS["Pt"]], **style)


def draw_particle(ax, truth, size) -> None:
    """The particle as lit balls, seen from above, with the atoms of the central slice brighter."""
    elevation, azimuth = np.deg2rad(34), np.deg2rad(-48)
    view = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    centered = truth.positions - truth.positions.mean(axis=0)
    x, y, depth = centered @ right, centered @ np.cross(view, right), centered @ view

    light = np.array([0.40, 0.55, 0.73])
    light = (centered @ light / np.linalg.norm(light) / np.linalg.norm(centered, axis=1).clip(1e-9)).clip(0, 1)
    nearness = (depth - depth.min()) / np.ptp(depth)
    sizes = size * (3.5 + 17 * (0.3 * nearness + 0.7 * light))
    shade, base = 0.16 + 0.84 * light, np.array([to_rgb(ATOM_COLORS[symbol]) for symbol in truth.species])
    near = in_slab(truth.positions)
    for highlighted in (False, True):
        i = np.flatnonzero(near == highlighted)
        i = i[np.argsort(depth[i])]                   # far to near
        low, high = (0.38, 0.62) if highlighted else (0.18, 0.72)
        ax.scatter(x[i], y[i], s=sizes[i] * (1.12 if highlighted else 0.90),
                   c=np.clip(base[i] * (low + high * shade[i])[:, None] + 0.32 * light[i, None] ** 9, 0, 1),
                   alpha=0.99 if highlighted else 0.50 + 0.48 * shade[i], edgecolors="#1A1A1A" if highlighted else "#101010",
                   linewidths=0.22 if highlighted else 0.12, rasterized=True, zorder=3 if highlighted else 2)
    margin = 0.08 * max(np.ptp(x), np.ptp(y))
    ax.set(xlim=(x.min() - margin, x.max() + margin), ylim=(y.min() - margin, y.max() + margin), aspect="equal")
    ax.set_axis_off()

"""Figure priors: the reconstruction with each physical prior removed, and the Gaussians it then learns."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import gaussian_splatoms
from get_data import PIXEL_SIZE
from reconstruct import RUNS

from .panels import ATOM_COLORS, atom_legend, draw_atoms, draw_image, draw_scale_bar, draw_zoom, label_row, save, \
    save_numbers
from .scoring import MATCH_DISTANCE, MIN_AMPLITUDE, Reconstruction, align, draw

TITLES = {"priors": "All Priors", "priors_no_min_distance": "No Minimum Distance",
          "priors_no_max_size": "No Size Constraints", "priors_anisotropic": "Anisotropic"}
# Find unphysical Gaussians to show.
ZOOMS = {"priors_no_max_size": dict(center=(-23.0, 0.7), half=3.0), "priors_anisotropic": dict(center=(-18.0, -2.2))}
# Histogram rows.
HISTOGRAMS = {"Amplitude": ("priors", "priors_no_min_distance"),
              "Scale (Å)": ("priors", "priors_no_min_distance", "priors_no_max_size"),
              "Long Axis/Short Axis": ("priors", "priors_anisotropic")}


def make(truth) -> None:
    results, histograms, scores = {}, {}, {}
    for run in TITLES:
        gaussians = load_gaussians(run, truth)
        results[run] = Reconstruction(gaussians["positions"], draw_ellipsoids(gaussians, truth.size), truth)
        histograms[run] = values_by_element(gaussians, truth)
        scores[run] = {**results[run].scores(), "gaussians": len(gaussians["positions"])}
    save(draw_figure(truth, results, histograms), "priors")
    save_numbers(scores, "priors_scores")


def load_gaussians(run, truth) -> dict:
    """Positions, amplitudes, widths along three axes (Å) and those axes, in the frame of the truth."""
    parameters = gaussian_splatoms.atoms.load_parameters(RUNS / run)
    unit = gaussian_splatoms.dataset.field_of_view(RUNS / run)
    inside = np.all(np.abs(parameters["means"]) < 0.5, axis=1)
    means, amplitudes, log_widths, quaternions = (
        parameters[name][inside] for name in ("means", "opacities", "scales", "quats"))
    amplitudes, bright = amplitudes[:, 0], amplitudes[:, 0] > MIN_AMPLITUDE

    axes, signs, shift = align(means[bright] * unit, truth.positions)[1]
    # Without a minimum distance several faint Gaussians share an atom, so keep them all.
    keep = np.full(len(bright), True) if run == "priors_no_min_distance" else bright
    turn = np.eye(3)[list(axes)] * np.array(signs)[:, None]
    return {"positions": means[keep] @ turn.T * unit + shift, "amplitudes": amplitudes[keep],
            "widths": np.broadcast_to(np.exp(log_widths[keep]) * unit, (keep.sum(), 3)),
            "axes": turn @ Rotation.from_quat(quaternions[keep][:, [1, 2, 3, 0]]).as_matrix()}


def draw_ellipsoids(gaussians, size) -> np.ndarray:
    """Like scoring.draw, for Gaussians that are not round."""
    positions, amplitudes, widths, axes = gaussians.values()
    if np.ptp(widths, axis=1).max() == 0:
        return draw(positions, amplitudes, widths[:, 0], size)
    volume = np.zeros((size,) * 3, np.float32)
    precisions = (axes / (widths[:, None, :] / PIXEL_SIZE) ** 2) @ axes.transpose(0, 2, 1)
    radii = np.maximum(1, np.ceil(3 * widths.max(axis=1) / PIXEL_SIZE))
    for center, amplitude, precision, radius in zip(positions / PIXEL_SIZE + size / 2, amplitudes, precisions, radii):
        low = np.maximum(np.floor(center - radius).astype(int), 0)
        high = np.minimum(np.ceil(center + radius).astype(int) + 1, size)
        if np.any(low >= high):
            continue
        offsets = np.stack(np.meshgrid(*(np.arange(low[k], high[k]) - center[k] for k in range(3)), indexing="ij"), axis=-1)
        distances = np.einsum("...i,ij,...j", offsets, precision, offsets)
        volume[low[0]:high[0], low[1]:high[1], low[2]:high[2]] += amplitude * np.exp(-0.5 * distances)
    return volume


def values_by_element(gaussians, truth) -> dict:
    """{histogram: {element: values}} of the Gaussians that match a true atom."""
    distances, nearest = cKDTree(truth.positions).query(gaussians["positions"])
    elements = np.where(distances <= MATCH_DISTANCE, truth.species[nearest], "")
    widths = gaussians["widths"]
    values = (gaussians["amplitudes"], widths.mean(axis=1), widths.max(axis=1) / widths.min(axis=1))
    return {name: {element: v[elements == element] for element in ("Fe", "Pt")} for name, v in zip(HISTOGRAMS, values)}


# ---------------------------------------------------------------- the figure


def draw_figure(truth, results, histograms):
    figure = plt.figure(figsize=(1.62 * 5 + 1.15, 8.6))
    upper, lower = figure.add_gridspec(2, 1, height_ratios=[3.35, 1.7], hspace=0.16, left=0.12, right=0.995, top=0.97,
                                       bottom=0.045)
    grid = upper.subgridspec(5, 5, height_ratios=[1, 1, 1, 0.42, 0.20], hspace=0.08, wspace=0.012)
    for column, (run, title) in enumerate({"truth": "Ground Truth", **TITLES}.items()):
        shown = results.get(run, truth)
        slice_ax, fft_ax, atoms_ax = (figure.add_subplot(grid[row, column]) for row in range(3))
        draw_image(slice_ax, shown.slice, truth.width)
        draw_zoom(slice_ax, shown.slice, truth.width, **ZOOMS.get(run, {}))
        draw_image(fft_ax, shown.fft, truth.width, cmap="magma")
        slice_ax.set_title(title, fontsize=10, pad=2)
        if run == "truth":
            draw_atoms(atoms_ax, truth)
            draw_scale_bar(slice_ax, truth.width, fontsize=8)
            for ax, label in ((slice_ax, "Reconstruction"), (fft_ax, "Fourier transform"), (atoms_ax, "Atom trace")):
                label_row(ax, label, fontsize=11)
            continue
        draw_atoms(atoms_ax, truth, shown.slab_atoms, crosses=dict(s=7.0, linewidths=0.45, zorder=4))
        caption, atoms = figure.add_subplot(grid[3, column]), shown.atoms
        caption.set_axis_off()
        caption.text(0.5, 1.0, f"RMSE {shown.error:.3f}  ·  TPR {100 * atoms.tpr:.1f}%\n"
                               f"FPR {100 * atoms.fpr:.1f}%  ·  RMSD {atoms.rmsd:.2f} Å",
                     transform=caption.transAxes, fontsize=8.5, ha="center", va="top", linespacing=1.15)
    legend = figure.add_subplot(grid[4, :])
    legend.set_axis_off()
    legend.legend(handles=atom_legend(size=5), loc="center", ncol=5, frameon=False, fontsize=9.5)
    draw_histograms(figure, lower.subgridspec(3, 5, hspace=0.95, wspace=0.025), histograms)
    return figure


def draw_histograms(figure, grid, histograms) -> None:
    side = figure.add_subplot(grid[:, 0])
    side.set(xticks=[], yticks=[])
    side.spines[:].set_visible(False)
    label_row(side, "Gaussian Characteristic Histograms", fontsize=11)

    for row, (name, shown_runs) in enumerate(HISTOGRAMS.items()):
        first = None
        values = {run: histograms[run][name] for run in shown_runs}
        # Amplitudes have a long tail, so stop at their 99th percentile.
        highest = max(np.percentile(np.concatenate(list(v.values())), 99 if name == "Amplitude" else 100)
                      for v in values.values())
        edges = np.linspace(0, highest, 201)
        for column, run in enumerate(TITLES, start=1):
            ax = figure.add_subplot(grid[row, column], sharex=first, sharey=first)
            first = first or ax
            if run not in shown_runs:
                ax.set_axis_off()
                if row == 0 and column == 4:
                    patches = [Patch(facecolor=ATOM_COLORS[element], alpha=0.55, label=element)
                               for element in ("Fe", "Pt")]
                    ax.legend(handles=patches, loc="upper right", frameon=False, fontsize=9, borderaxespad=0.2,
                              handlelength=1.3, labelspacing=0.3)
                continue
            for element, v in values[run].items():
                ax.hist(v, bins=edges, histtype="stepfilled", color=ATOM_COLORS[element], alpha=0.55, linewidth=0.4)
            ax.set_yscale("linear" if name == "Amplitude" else "log")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8.5, length=2.5, pad=1, labelbottom=True, labelleft=run == shown_runs[0])
            ax.set_xlabel(name, fontsize=9, labelpad=2)
            if run == shown_runs[0]:
                ax.set_ylabel("Gaussians", fontsize=9)
        format_axes(first, name, edges)


def format_axes(ax, name, edges) -> None:
    last, step = edges[-1], edges[1]
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    if name == "Amplitude":
        ax.set_xlim(0, last)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        ax.set_ylim(0, ax.get_ylim()[1])
        return
    ax.set_ylim(0.1, ax.get_ylim()[1])                # below 1, so that single Gaussians are visible
    ax.set_yticks(10.0 ** np.arange(0, np.floor(np.log10(ax.get_ylim()[1])) + 1))
    if name == "Scale (Å)":
        ax.set_xlim(0, 1.06 * last)
        ticks = MaxNLocator(nbins=4).tick_values(0, 1.06 * last)
        ax.set_xticks([tick for tick in ticks if 0 <= tick <= 0.86 * 1.06 * last])
    else:
        ax.set_xlim(0, last + step)

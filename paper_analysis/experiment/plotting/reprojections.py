"""Reprojection figure: measured images against images computed from each reconstruction.

Our volume is projected with the poses it was fitted with, GENFIRE with all the published angles:
the main tilts and the small second angle that FePt_final_Angles.mat lists for 16 views.
"""

from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from scipy import ndimage

import gaussian_splatoms
from gaussian_splatoms.dataset import read_transforms, view_pose
from get_data import PIXEL_SIZE, load_published_angles, load_tilt_series

from .scoring import CRYSTAL_ROTATION, SIZE, load_genfire

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12, "pdf.fonttype": 42, "figure.facecolor": "black", "axes.facecolor": "black",
    "text.color": "white", "axes.labelcolor": "white", "axes.edgecolor": "white",
    "xtick.color": "white", "ytick.color": "white",
}
OURS, GENFIRE = "#188A4C", "#8FE8B0"
DIFFERENCE = LinearSegmentedColormap.from_list("difference", ["#3B73B9", "#0A0A0A", "#E31A1C"])
# CRYSTAL_ROTATION was found in a frame turned by 0.14 degrees from that of the tilt series.
FRAME_ROTATION = np.array([[9.9999718986373254e-01, 2.2628789798029990e-03, 7.0685455404127242e-04],
                           [-2.2617352001203556e-03, 9.9999613855137415e-01, -1.6147557788159634e-03],
                           [-7.1050582146831389e-04, 1.6131525233052922e-03, 9.9999844645900027e-01]])


def make(run, out) -> None:
    measured, tilts = load_tilt_series()
    measured = measured.transpose(0, 2, 1).astype(float)         # as published, with the tilt axis along the columns
    measured = (measured - measured.min()) / (measured.max() - measured.min())

    # Pixel shifts: the array conventions of the two volumes, plus our learned in-plane shifts.
    poses = np.array([frame["transform_matrix"] for frame in read_transforms(run)["frames"]])[:, :3]
    in_plane = SIZE * np.einsum("nji,nj->ni", poses[:, :, :3], poses[:, :, 3])
    our_shifts = np.column_stack((-0.5 - in_plane[:, 0], 0.5 + in_plane[:, 1]))
    published = FRAME_ROTATION @ np.array([view_pose(angles)[:3, :3] for angles in load_published_angles()])

    ours = project(draw_atoms(gaussian_splatoms.load_atoms(run)), poses[:, :, :3], our_shifts)
    genfire = project(genfire_in_our_frame(), published, np.tile([0.0, 1.0], (len(tilts), 1)))
    ours, our_error = match_intensity(ours, measured)
    genfire, genfire_error = match_intensity(genfire, measured)

    np.savetxt(out / "reprojection_errors.txt", np.column_stack((tilts, our_error, genfire_error)),
               fmt="%+9.3f %.6f %.6f", header="tilt_deg  ours  genfire   (sum |error| / sum measured)")
    with plt.rc_context(STYLE):
        figure = build_figure(tilts, measured, ours, genfire, our_error, genfire_error)
        figure.savefig(out / "reprojections.pdf", dpi=600, bbox_inches="tight")
        figure.savefig(out / "reprojections.png", dpi=200, bbox_inches="tight")
    print(f"  mean image error: ours {our_error.mean():.4f}, GENFIRE {genfire_error.mean():.4f}")


# ---------------------------------------------------------------- projecting


def draw_atoms(atoms) -> np.ndarray:
    sigmas = atoms.sigmas / PIXEL_SIZE
    return gaussian_splatoms.draw_gaussians(atoms.positions / PIXEL_SIZE + SIZE / 2, sigmas, atoms.amplitudes, SIZE,
                                         radii=np.maximum(1, np.ceil(5 * sigmas)))


def genfire_in_our_frame() -> np.ndarray:
    """The GENFIRE volume rotated from the crystal axes back to the frame of the tilt series."""
    centre = np.full(3, SIZE // 2)
    return ndimage.affine_transform(load_genfire(), CRYSTAL_ROTATION,
                                    offset=(SIZE - 1 - centre) - CRYSTAL_ROTATION @ centre, order=1)


def project(volume: np.ndarray, rotations: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Sum the volume along the viewing direction of every camera, then shift by (row, column) pixels."""
    centre = np.full(3, SIZE / 2)

    def one_view(view):
        rotation, shift = view
        turned = ndimage.affine_transform(volume, rotation, offset=centre - rotation @ centre, order=1)
        image = np.fliplr(turned.sum(axis=2))
        return np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(image), shift)).real

    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(one_view, zip(rotations, shifts))))


def match_intensity(images: np.ndarray, measured: np.ndarray):
    """Fit a brightness scale and offset per view. Returns the images and their error.

    Error: sum |image - measured| / sum measured.
    """
    matched = np.empty_like(measured)
    for i, (image, target) in enumerate(zip(images, measured)):
        slope, offset = np.polyfit(image.ravel(), target.ravel(), 1)
        matched[i] = slope * image + offset
    return matched, np.abs(matched - measured).sum(axis=(1, 2)) / measured.sum(axis=(1, 2))


# ---------------------------------------------------------------- the figure


def colorbar(figure, axis, cmap, low, high, label):
    box, height = axis.get_position(), figure.get_size_inches()[1]
    bar_axis = figure.add_axes([box.x0, box.y0 - 0.14 / height, box.width, 0.09 / height])
    ticks = (low, (low + high) / 2, high)
    bar = figure.colorbar(ScalarMappable(Normalize(low, high), cmap), cax=bar_axis, orientation="horizontal", ticks=ticks)
    bar_axis.set_xticklabels([f"{t:.2f}".rstrip("0").rstrip(".") for t in ticks])
    bar_axis.tick_params(labelsize=10.5, length=2.5)
    bar.set_label(label, fontsize=11, labelpad=3)


def build_figure(tilts, measured, ours, genfire, our_error, genfire_error):
    views = (tilts.argmin(), np.abs(tilts).argmin(), tilts.argmax())
    limit = 1.5 * max(np.percentile(np.abs(images[v] - measured[v]), 99.5) for v in views for images in (ours, genfire))

    # Sizes in inches.
    panel, gap, row_gap, left, right, title, between, plot, bottom = 1.55, 0.09, 0.10, 0.50, 0.08, 0.34, 0.62, 1.45, 0.42
    fig_w = left + 5 * panel + 4 * gap + right
    fig_h = title + 3 * panel + 2 * row_gap + between + plot + bottom
    figure = plt.figure(figsize=(fig_w, fig_h))
    sides = dict(left=left / fig_w, right=1 - right / fig_w)
    axes = figure.add_gridspec(3, 5, **sides, top=1 - title / fig_h, bottom=(bottom + plot + between) / fig_h,
                               wspace=gap / panel, hspace=row_gap / panel).subplots()

    titles = ("Measured", "Gaussian Splatoms", "Difference", "GENFIRE", "Difference")
    for axis, name in zip(axes[0], titles):
        axis.set_title(name, pad=5, fontsize=12)
    for row, v in zip(axes, views):
        images = (measured[v], ours[v], ours[v] - measured[v], genfire[v], genfire[v] - measured[v])
        for axis, image, name in zip(row, images, titles):
            style = (dict(cmap=DIFFERENCE, vmin=-limit, vmax=limit) if name == "Difference" else
                     dict(cmap="inferno", vmin=0, vmax=1))
            axis.imshow(image, origin="lower", interpolation="nearest", **style)
            axis.set(xticks=[], yticks=[])
            axis.spines[:].set_visible(False)
            axis.add_patch(Rectangle((0.012, 0.012), 0.976, 0.976, transform=axis.transAxes, fill=False,
                                     edgecolor="white", linewidth=2, clip_on=False, zorder=12))
        box = row[0].get_position()
        figure.text(box.x0 - 0.28 / fig_w, (box.y0 + box.y1) / 2, "0.0°" if abs(tilts[v]) < 0.05 else f"{tilts[v]:+.1f}°",
                    rotation=90, ha="center", va="center", fontsize=14)

    bar = 20 / PIXEL_SIZE                       # 2 nm
    axes[0, 0].plot([0.94 * SIZE - bar, 0.94 * SIZE], [0.08 * SIZE] * 2, color="white", lw=1.4, solid_capstyle="butt")
    axes[0, 0].text(0.94 * SIZE - bar / 2, 0.115 * SIZE, "2 nm", ha="center", va="bottom", fontsize=7)
    colorbar(figure, axes[2, 0], "inferno", 0, 1, "Normalized intensity")
    colorbar(figure, axes[2, 2], DIFFERENCE, -limit, limit, "Intensity difference")

    curve = figure.add_subplot(figure.add_gridspec(1, 1, **sides, top=(bottom + plot) / fig_h, bottom=bottom / fig_h)[0])
    order = np.argsort(tilts)
    curve.plot(tilts[order], our_error[order], "-o", color=OURS, ms=3.4, lw=1.3, label="Gaussian Splatoms")
    curve.plot(tilts[order], genfire_error[order], "-s", color=GENFIRE, ms=3.4, lw=1.3, label="GENFIRE")
    curve.set(xlabel="Tilt angle (°)", ylabel="MAE / Total Intensity", xlim=(-70, 70))
    curve.set_ylim(bottom=0)
    curve.tick_params(length=3, labelsize=11)
    curve.spines[["top", "right"]].set_visible(False)
    curve.legend(frameon=False, loc="upper right", ncol=2, fontsize=11)
    return figure

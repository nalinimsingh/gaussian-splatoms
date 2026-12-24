"""Read the atoms of a finished fit, and draw them as a volume."""

from pathlib import Path
from typing import NamedTuple

import numpy as np

from .dataset import field_of_view


class Atoms(NamedTuple):
    positions: np.ndarray       # (atoms, 3), Å, from the centre of the volume
    sigmas: np.ndarray          # Gaussian widths, Å
    amplitudes: np.ndarray      # peak brightness in the images; larger for heavier elements


def load_atoms(run) -> Atoms:
    """The atoms of a fit."""
    parameters, unit = load_parameters(run), field_of_view(run)
    return Atoms(parameters["means"] * unit, np.exp(parameters["scales"]).mean(axis=1) * unit, parameters["opacities"][:, 0])


def load_parameters(run) -> dict:
    """Everything a fit has learned about its Gaussians, in the units of the training code."""
    prefix = "_model.gauss_params."
    parameters = {name[len(prefix):]: value.double().numpy()
                  for name, value in load_checkpoint(run).items() if name.startswith(prefix)}
    if "scale" in parameters:           # round Gaussians have one log-width, others have three
        parameters["scales"] = parameters.pop("scale")
    return parameters


def load_checkpoint(run) -> dict:
    import torch

    checkpoint = max((Path(run) / "nerfstudio_models").glob("step-*.ckpt"))
    return torch.load(checkpoint, map_location="cpu", weights_only=False)["pipeline"]


def draw_volume(atoms, size, pixel_size) -> np.ndarray:
    """Atoms as a volume [x, y, z] of ``size``³ voxels, whose projections match the images."""
    sigmas = np.maximum(atoms.sigmas / pixel_size, 0.35)            # at least about a third of a voxel wide
    heights = atoms.amplitudes / (np.sqrt(2 * np.pi) * sigmas)
    return draw_gaussians(atoms.positions / pixel_size + size / 2, sigmas, heights, size)


def draw_gaussians(centers, sigmas, heights, size, radii=None) -> np.ndarray:
    """Sum of 3D Gaussians on a ``size``³ grid. All lengths are in voxels.

    Each Gaussian is cut off at its radius (by default 3.5 sigma, rounded up).
    """
    if radii is None:
        radii = np.ceil(3.5 * np.asarray(sigmas))
    volume = np.zeros((size,) * 3, dtype=np.float32)
    for center, sigma, height, radius in zip(centers, sigmas, heights, radii):
        low = np.maximum(0, np.floor(center - radius).astype(int))
        high = np.minimum(size, np.ceil(center + radius).astype(int) + 1)
        if np.any(low >= high):
            continue
        x, y, z = (np.exp(-0.5 * ((np.arange(low[k], high[k]) - center[k]) / sigma) ** 2) for k in range(3))
        volume[low[0]:high[0], low[1]:high[1], low[2]:high[2]] += height * x[:, None, None] * y[:, None] * z
    return volume

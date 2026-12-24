"""Compare reconstructions with the simulated structure.

Every reconstruction is moved into the frame of the true atoms: Å from the particle's centre,
with the tilt axis along x and the beam at 0 degrees along z. Volumes are indexed [x, y, z].
"""

from copy import copy
from itertools import permutations, product

import ase.io
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import gaussian_splatoms
from get_data import BLUR, HERE, PIXEL_SIZE, STRUCTURES
from reconstruct import RUNS

BASELINES = HERE / "baselines"           # INR and GENFIRE reconstructions, see README.md
MATCH_DISTANCE = 0.75                    # Å: an atom is found if a reconstructed one is this close
MIN_AMPLITUDE = 5.0                      # fainter Gaussians are not atoms
SLAB = 0.5                               # Å: atoms this close to the central slice are drawn
ATOMIC_NUMBER = {"Fe": 26, "Pt": 78, "Au": 79}


# ---------------------------------------------------------------- truth and reconstructions


class Truth:
    """The simulated structure, and its volume as an ideal reconstruction would show it."""

    def __init__(self, structure="FePt_NP"):
        particle = ase.io.read(STRUCTURES / f"{structure}.xyz")
        cell = np.diag(particle.cell)
        self.positions = particle.positions - cell / 2
        self.species = np.array(particle.get_chemical_symbols())
        self.size = round(cell[0] / PIXEL_SIZE)               # voxels
        self.width = self.size * PIXEL_SIZE                   # Å
        numbers = np.array([ATOMIC_NUMBER[symbol] for symbol in self.species])
        volume = draw(self.positions, numbers, np.full(len(numbers), 0.45), self.size)
        self.volume = ndimage.gaussian_filter(volume, sigma=BLUR)
        self.slice, self.fft = slice_images(self.volume)


class Reconstruction:
    """Atoms and volume of one reconstruction, scored against the truth."""

    def __init__(self, positions, volume, truth):
        self.positions = positions
        self.slice, self.fft = slice_images(volume)
        self.error = volume_error(volume, truth.volume)
        self.atoms = Match(truth.positions, positions)
        self.slab_atoms = self.atoms.near_slice()

    def scores(self) -> dict:
        return {"rmse": self.error, "tpr": self.atoms.tpr, "fpr": self.atoms.fpr, "rmsd": self.atoms.rmsd}


class Match:
    """Which true atoms were found. Every atom is in at most one pair of a true and a reconstructed atom."""

    def __init__(self, true, reconstructed):
        pairs, distances = pair_up(true, reconstructed)
        found, used = np.zeros(len(true), bool), np.zeros(len(reconstructed), bool)
        found[pairs[:, 0]] = used[pairs[:, 1]] = True
        self.found, self.missed, self.false = true[found], true[~found], reconstructed[~used]
        self.tpr = found.mean()                                   # share of the true atoms that are found
        self.fpr = (~used).mean()                                 # share of reconstructed atoms without a match
        self.rmsd = np.sqrt(np.mean(distances ** 2))              # Å

    def near_slice(self):
        """The same matches, showing only the atoms near the central slice."""
        part = copy(self)
        part.found, part.missed, part.false = (atoms[in_slab(atoms)] for atoms in (self.found, self.missed, self.false))
        return part


def pair_up(true, reconstructed):
    """One-to-one pairs of atoms within MATCH_DISTANCE, closest first: (true, reconstructed) indices, and distances."""
    close = cKDTree(true).sparse_distance_matrix(cKDTree(reconstructed), MATCH_DISTANCE, output_type="coo_matrix")
    free_true, free_reconstructed = np.ones(len(true), bool), np.ones(len(reconstructed), bool)
    pairs, distances = [], []
    for k in np.argsort(close.data):
        i, j = close.row[k], close.col[k]
        if free_true[i] and free_reconstructed[j]:
            free_true[i] = free_reconstructed[j] = False
            pairs.append((i, j))
            distances.append(close.data[k])
    return np.array(pairs, int).reshape(-1, 2), np.array(distances)


def load_ours(name, truth) -> Reconstruction:
    atoms = load_bright_atoms(name)
    positions = align(atoms.positions, truth.positions)[0]
    return Reconstruction(positions, draw(positions, atoms.amplitudes, atoms.sigmas, truth.size), truth)


def load_bright_atoms(name) -> gaussian_splatoms.Atoms:
    atoms = gaussian_splatoms.load_atoms(RUNS / name)
    inside = np.all(np.abs(atoms.positions) < gaussian_splatoms.dataset.field_of_view(RUNS / name) / 2, axis=1)
    keep = inside & (atoms.amplitudes > MIN_AMPLITUDE)
    return gaussian_splatoms.Atoms(*(values[keep] for values in atoms))


def load_baseline(method, name, truth, refine=False) -> Reconstruction:
    """An "inr" or "genfire" volume. Its atoms are found by peak tracing.

    ``refine`` also corrects a small rotation, which misaligned series can end up with.
    """
    path = BASELINES / method / "volumes" / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: see the section on INR and GENFIRE in README.md")
    volume = np.load(path)
    positions, turn = align(trace(volume, method, name), truth.positions, beam_first=True)
    volume = turn_volume(volume, *turn)
    if refine:
        volume = refine_alignment(volume, truth.volume)
        positions = trace(volume, method, f"{name}_refined")
    return Reconstruction(positions, volume, truth)


def trace(volume, method, name) -> np.ndarray:
    """Atom positions in a volume. Tracing is slow, so the result is kept."""
    path = BASELINES / method / "atoms" / f"{name}.npy"
    if not path.exists():
        from .trace_volume import find_atoms

        path.parent.mkdir(exist_ok=True)
        np.save(path, find_atoms(volume, min_distance=2.0 / PIXEL_SIZE))
    return (np.load(path) - np.array(volume.shape) / 2) * PIXEL_SIZE


# ---------------------------------------------------------------- alignment


def align(positions, true, beam_first=False):
    """Swap and flip axes, and shift, so that the positions fall on the true atoms.

    ``beam_first`` is for volumes indexed [z, y, x]. Returns the new positions and (axes, signs, shift).
    """
    tree, best = cKDTree(true), (np.inf, None, None)
    for axes in permutations(range(3)):
        if beam_first and axes[1] != 2:
            continue
        for signs in product((1.0, -1.0), repeat=3):
            turned, shift, radius = positions[:, axes] * signs, np.zeros(3), 8.0
            for _ in range(5):
                distance, nearest = tree.query(turned + shift)
                close = distance < radius
                if close.any():
                    shift = shift + (true[nearest[close]] - (turned[close] + shift)).mean(axis=0)
                radius = max(2.0, radius / 2)
            distance = np.median(tree.query(turned + shift)[0])
            if distance < best[0]:
                best = distance, turned + shift, (axes, signs, shift)
    return best[1:]


def turn_volume(volume, axes, signs, shift) -> np.ndarray:
    volume = np.transpose(volume, axes)
    volume = np.flip(volume, [axis for axis in range(3) if signs[axis] < 0])
    return ndimage.shift(volume, shift / PIXEL_SIZE, order=1)


def refine_alignment(volume, target) -> np.ndarray:
    """Rotate by up to 10 degrees and shift by up to 5 Å, to correlate best with the target volume."""
    coarse = 4                                    # voxels averaged for the search

    def reduce(v):
        v = ndimage.zoom(np.asarray(v, np.float32), 1 / coarse, order=1)
        return normalize(v, 50, 99.8).astype(np.float32)

    def move(v, rotation_vector, shift):
        rotation, center = Rotation.from_rotvec(rotation_vector).as_matrix(), np.array(v.shape) / 2
        return ndimage.affine_transform(np.asarray(v, np.float32), rotation.T,
                                        offset=center - rotation.T @ (center + shift), order=1)

    small, small_target = reduce(volume), reduce(target)
    loss = lambda x: -np.corrcoef(move(small, x[:3], x[3:]).ravel(), small_target.ravel())[0, 1]  # noqa: E731
    angle, shift = np.radians(10), 5 / PIXEL_SIZE / coarse
    x = minimize(loss, np.zeros(6), method="L-BFGS-B", bounds=[(-angle, angle)] * 3 + [(-shift, shift)] * 3).x
    return move(volume, x[:3], x[3:] * coarse)


# ---------------------------------------------------------------- volumes


def draw(positions, amplitudes, sigmas, size) -> np.ndarray:
    """Atoms, in Å, as a volume."""
    sigmas = np.asarray(sigmas) / PIXEL_SIZE
    return gaussian_splatoms.draw_gaussians(positions / PIXEL_SIZE + size / 2, sigmas, amplitudes, size, radii=3 * sigmas)


def slice_images(volume):
    """The central xz slice, which shows the missing wedge, and its Fourier transform."""
    image = volume[:, volume.shape[1] // 2]
    fft = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(np.asarray(image, float)))))
    return normalize(image, 0.5, 99.8), normalize(fft, 2, 99.8)


def normalize(image, low, high) -> np.ndarray:
    """Scale so that the given percentiles become 0 and 1."""
    low, high = np.percentile(image, [low, high])
    return np.clip((image - low) / (high - low), 0, 1)


def volume_error(volume, true) -> float:
    """RMS difference after the best brightness scaling, as a share of the brightest true voxels."""
    volume, true = volume.clip(0).ravel().astype(float), true.clip(0).ravel().astype(float)
    scale = volume @ true / (volume @ volume)
    return float(np.sqrt(np.mean((true - scale * volume) ** 2)) / np.percentile(true, 99.8))


def in_slab(positions) -> np.ndarray:
    return np.abs(positions[:, 1]) <= SLAB

"""Compare our reconstruction with the published one (GENFIRE volume and traced atoms).

Our atoms are in Å from the centre of the images. They are moved to the frame of the published
atoms, whose x, y and z are the cubic axes of the crystal. Volumes are indexed [x, y, z].
"""

from dataclasses import dataclass

import ase.io
import numpy as np
import scipy.io
from scipy import ndimage
from scipy.spatial import cKDTree

import gaussian_splatoms
from get_data import DATA, PIXEL_SIZE

SIZE = 256                 # pixels per image side
MATCH_DISTANCE = 1.25      # Å: a found atom matches a published atom this close
MIN_SIGMA = 0.25           # Å: narrower Gaussians are not atoms
MIN_AMPLITUDE = 4.0        # fainter Gaussians are not atoms
PT_AMPLITUDE = 15.5        # Pt for Gaussians above this amplitude, Fe below
INTERIOR_DEPTH = 3.0       # Å below the particle surface for interior scoring

# Orientation of the crystal: turns our frame into that of the published atoms.
# Coarse manual alignment for evaluating results (later fine-tuned via optimization).
CRYSTAL_ROTATION = np.array([[0.0776637850237576, 0.03997511207808004, 0.9961778590744369],
                             [0.23376015284654267, -0.9720721371960838, 0.0207834315790099],
                             [0.9691875605046445, 0.23125256863737426, -0.08483938980021076]])


@dataclass
class Comparison:
    """A reconstruction next to the published one, in the crystal frame."""

    atoms: np.ndarray               # our atoms, Å
    species: np.ndarray             # "Fe" or "Pt"
    published_atoms: np.ndarray
    published_species: np.ndarray
    volume: np.ndarray              # our atoms drawn on GENFIRE's grid
    genfire: np.ndarray
    origin: np.ndarray              # position of voxel 0, Å
    scores: dict


def load_genfire() -> np.ndarray:
    return scipy.io.loadmat(DATA / "FePt_reconstruction_volume.mat")["ESTvol"].astype(np.float32)


# ---------------------------------------------------------------- alignment and matching


def match(atoms: np.ndarray, published: np.ndarray) -> np.ndarray:
    """One-to-one matching, closest pairs first: the published index of each atom, or -1."""
    distance, nearest = cKDTree(atoms).query(published)
    matched = np.full(len(atoms), -1)
    for i in np.argsort(distance):
        if distance[i] > MATCH_DISTANCE:
            break
        if matched[nearest[i]] < 0:
            matched[nearest[i]] = i
    return matched


def align(positions: np.ndarray, published: np.ndarray):
    """Affine map ``A @ position + b`` onto the published atoms.

    Starts from the known orientation, then alternates matching and least squares until nothing changes.
    """
    A, b = CRYSTAL_ROTATION, np.full(3, SIZE * PIXEL_SIZE / 2 + 4.0)
    for _ in range(20):
        matched = match(positions @ A.T + b, published)
        found = matched >= 0
        x = np.column_stack((positions[found], np.ones(found.sum())))
        solution = np.linalg.lstsq(x, published[matched[found]], rcond=None)[0]
        change = max(np.abs(solution[:3].T - A).max() / np.abs(A).max(), np.abs(solution[3] - b).max())
        A, b = solution[:3].T, solution[3]
        if change < 1e-8:
            break
    return A, b


# ---------------------------------------------------------------- volumes


def grid_origin(volume: np.ndarray, atoms: np.ndarray) -> np.ndarray:
    """Position of voxel 0 that puts the peaks of ``volume`` on ``atoms`` (nominally 4 Å)."""
    origin = np.full(3, 4.0)
    for _ in range(20):
        voxels = (atoms - origin) / PIXEL_SIZE
        inside = np.flatnonzero(np.all((voxels > 3) & (voxels < np.array(volume.shape) - 4), axis=1))
        offsets = []
        for point in voxels[np.random.default_rng(0).choice(inside, 4000, replace=False)]:
            corner = np.round(point).astype(int) - 2
            cube = volume[tuple(slice(c, c + 5) for c in corner)].astype(float)
            if cube.max() > 0:       # centroid of the voxels above half maximum
                offsets.append(ndimage.center_of_mass(cube * (cube >= cube.max() / 2)) + corner - point)
        offset = np.mean(offsets, axis=0) * PIXEL_SIZE
        origin = origin - offset
        if np.abs(offset).max() < 1e-3:
            break
    return origin


def particle_mask(volume: np.ndarray) -> np.ndarray:
    """Solid support of the particle."""
    mask = ndimage.binary_closing(volume > 0.01 * volume.max(), iterations=2)
    return ndimage.binary_dilation(ndimage.binary_fill_holes(mask))


def to_crystal_grid(volume: np.ndarray, A, b, origin, shape) -> np.ndarray:
    """Resample a volume from our frame onto the grid of the GENFIRE volume."""
    inverse = np.linalg.inv(A)
    return ndimage.affine_transform(volume, inverse, offset=inverse @ (origin - b) / PIXEL_SIZE + SIZE / 2,
                                    output_shape=shape, order=1)


# ---------------------------------------------------------------- everything together


def compare(run) -> Comparison:
    ours = gaussian_splatoms.load_atoms(run)
    crystal = ase.io.read(DATA / "FePt_FullParticleModel_FinalModel.xyz")
    published, published_species = crystal.positions, np.array(crystal.get_chemical_symbols())
    genfire = load_genfire()
    origin = grid_origin(genfire, published)
    A, b = align(ours.positions, published)
    atoms = ours.positions @ A.T + b

    # Keep Gaussians that are bright and wide enough to be atoms, and match them.
    scale = np.abs(np.linalg.det(A)) ** (1 / 3)
    kept = np.flatnonzero((ours.sigmas * scale >= MIN_SIGMA) & (ours.amplitudes >= MIN_AMPLITUDE))
    matched = match(atoms[kept], published)

    # Drop unmatched atoms outside the particle.
    mask = particle_mask(genfire)
    voxel = lambda x: ((x - origin) / PIXEL_SIZE).T  # noqa: E731
    in_mask = ndimage.map_coordinates(mask.astype(np.float32), voxel(atoms[kept]), order=0) > 0.5
    good = in_mask | (matched >= 0)
    kept, matched = kept[good], matched[good]
    atoms, species = atoms[kept], np.where(ours.amplitudes[kept] >= PT_AMPLITUDE, "Pt", "Fe")

    # Scores: TPR = published atoms found; FPR = our atoms with no published match.
    depth_map = ndimage.distance_transform_edt(mask) * PIXEL_SIZE
    is_interior = lambda x: ndimage.map_coordinates(depth_map, voxel(x), order=1) >= INTERIOR_DEPTH  # noqa: E731
    found = np.isin(np.arange(len(published)), matched)
    true = matched >= 0
    interior, interior_published = is_interior(atoms), is_interior(published)
    distance = np.linalg.norm(atoms[true] - published[matched[true]], axis=1)
    scores = {
        "atoms": len(atoms), "published_atoms": len(published), "matched": int(true.sum()),
        "TPR": found.mean(), "FPR": 1 - true.mean(),
        "TPR_interior": found[interior_published].mean(), "FPR_interior": 1 - true[interior].mean(),
        "TPR_Fe": found[published_species == "Fe"].mean(), "TPR_Pt": found[published_species == "Pt"].mean(),
        "species_agreement": (species[true] == published_species[matched[true]]).mean(),
        "RMSD_angstrom": np.sqrt((distance**2).mean()),
    }

    # Draw our atoms on GENFIRE's grid.
    volume = gaussian_splatoms.draw_volume(gaussian_splatoms.Atoms(*(values[kept] for values in ours)), SIZE, PIXEL_SIZE)
    volume = to_crystal_grid(volume, A, b, origin, genfire.shape)
    return Comparison(atoms, species, published, published_species, volume, genfire, origin,
                      {k: v if isinstance(v, int) else float(v) for k, v in scores.items()})

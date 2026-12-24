"""Simulate the tilt series of the paper, if they are not in data/ already.

    python get_data.py

For every series, data/<name>/ gets projections.npy, angles.npy and, if the views were
misaligned on purpose, pose_errors.npz. The particles are in structures/.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
STRUCTURES = HERE / "structures"

PIXEL_SIZE = 0.25                # Å
BLUR = 2.0                       # pixels, the size of the electron probe
ROTATION_ERROR = 0.5             # degrees, standard deviation about each axis
SHIFT_ERROR = 2.0                # pixels, standard deviation along each axis


class Series(NamedTuple):
    seed: int                    # of the noise and the pose errors
    max_tilt: float = 70         # degrees
    step: float = 2              # degrees
    fluence: float = 7e5         # electrons per Å²
    pose_errors: bool = False    # rotate and shift every view a little
    structure: str = "FePt_NP"

    @property
    def angles(self) -> np.ndarray:
        return np.arange(-self.max_tilt, self.max_tilt + 1e-6, self.step)


# Each series changes one thing about the default, range_70.
SERIES = {
    "range_70": Series(seed=20263899),
    "range_90": Series(seed=20263913, max_tilt=90),
    "range_50": Series(seed=20263885, max_tilt=50),
    "range_30": Series(seed=20263871, max_tilt=30),
    "step_4": Series(seed=20262890, step=4),
    "step_8": Series(seed=20262914, step=8),
    "step_16": Series(seed=20263250, step=16),
    "fluence_7e4": Series(seed=20266766, fluence=7e4),
    "fluence_7e3": Series(seed=20266755, fluence=7e3),
    "fluence_7e2": Series(seed=20266744, fluence=7e2),
    "misaligned": Series(seed=20280953, pose_errors=True),
    "misaligned_corrected": Series(seed=20270655, pose_errors=True),
    "priors": Series(seed=20269745, max_tilt=50, step=4, fluence=7e4),
    "gold": Series(seed=20261005, structure="Au_NP"),
}
# Initial noiseless tilt series
NOISELESS_ANGLES = {"FePt_NP": np.arange(-90.0, 91.0), "Au_NP": np.arange(-70.0, 71.0, 2.0)}


def simulate(structure, angles, pose_errors=None) -> np.ndarray:
    """Noiseless images of a structure tilted about x, optionally with (rotations, shifts) added per view."""
    import ase.io
    from abtem.potentials import Potential
    from scipy.ndimage import gaussian_filter, shift
    from scipy.spatial.transform import Rotation
    from tqdm import tqdm

    particle = ase.io.read(STRUCTURES / f"{structure}.xyz")
    images = []
    for i, angle in enumerate(tqdm(angles, desc=f"simulating {structure}")):
        atoms = particle.copy()
        atoms.rotate(angle, "x", center="COU")
        if pose_errors is not None:
            center = atoms.get_center_of_mass()
            rotation = Rotation.from_euler("xyz", pose_errors[0][i], degrees=True).as_matrix()
            atoms.positions = (atoms.positions - center) @ rotation.T + center
        potential = Potential(atoms, sampling=PIXEL_SIZE, slice_thickness=PIXEL_SIZE).project().array
        image = gaussian_filter(np.rot90(potential).clip(0), sigma=BLUR)
        if pose_errors is not None:
            image = shift(image, pose_errors[1][i][::-1], order=1)
        images.append(image)
    return np.array(images, dtype=np.float64)


def add_noise(clean, fluence, seed, reference) -> np.ndarray:
    """Poisson noise: a pixel as bright as ``reference`` gets ``fluence`` electrons per Å² on average."""
    electrons = fluence * PIXEL_SIZE**2
    counts = np.random.default_rng(seed).poisson(electrons * clean / reference)
    return (256.0 * counts / counts.max()).astype(np.float32)


def noiseless(structure) -> np.ndarray:
    path = DATA / f"noiseless_{structure}.npy"
    if not path.exists():
        np.save(path, simulate(structure, NOISELESS_ANGLES[structure]))
    return np.load(path)


def make_series(name) -> None:
    series, folder = SERIES[name], DATA / name
    clean = noiseless(series.structure)
    reference = np.percentile(clean, 99)
    folder.mkdir(exist_ok=True)
    if series.pose_errors:
        random = np.random.default_rng(series.seed)
        draws = [(random.normal(0, ROTATION_ERROR, 3), random.normal(0, SHIFT_ERROR, 2)) for _ in series.angles]
        rotations, shifts = (np.array(errors) for errors in zip(*draws))
        np.savez(folder / "pose_errors.npz", rotations=rotations, shifts=shifts)      # degrees, pixels
        clean = simulate(series.structure, series.angles, (rotations, shifts))
        images = add_noise(clean, series.fluence, series.seed + 17, reference)
    else:
        views = np.searchsorted(NOISELESS_ANGLES[series.structure], series.angles - 1e-6)
        images = add_noise(clean, series.fluence, series.seed, reference)[views]
    np.save(folder / "angles.npy", series.angles)
    np.save(folder / "projections.npy", images)
    print(f"{name}: {len(images)} images", flush=True)


def simulate_missing() -> None:
    DATA.mkdir(exist_ok=True)
    for name in SERIES:
        if not (DATA / name / "projections.npy").exists():
            make_series(name)


if __name__ == "__main__":
    simulate_missing()

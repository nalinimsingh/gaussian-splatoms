"""Reconstruct every simulated tilt series (one GPU).

    python reconstruct.py [NAME ...] [--out runs]

Finished runs are kept. The poses are taken as given, except in the run misaligned_corrected.
"""

import argparse
from pathlib import Path

import numpy as np

import gaussian_splatoms
from get_data import DATA, PIXEL_SIZE, SERIES, simulate_missing

RUNS = Path(__file__).resolve().parent / "runs"

# The simulated series use simpler settings than the package: 10,000 steps, a lower brightness cutoff,
# and no adding of atoms in gaps or removal of atoms outside the silhouette. The names are
# nerfstudio's; lengths are fractions of the image width (0.01 is 0.7 Å).
SETTINGS = {
    "warmup_length": 500,
    "random_add_count": 0,
    "support_cull": False,
    "cull_alpha_thresh": 1.0,               # drop fainter atoms
    "cull_alpha_schedule_steps": 0,
    "cluster_threshold": 0.015,             # merge atoms closer than this
    "cluster_threshold_start": 0.015,
    "densify_size_thresh": 0.013,           # split atoms wider than this
    "camera_optimizer_start_at": 0,
}
POSE_SCHEDULE = {"warmup_steps": 1000, "max_steps": 30000}

NO_LIMIT = 10.0                             # far wider than the image
SPECIAL_SETTINGS = {
    "priors_no_min_distance": {"cluster_gaussians": False},
    "priors_no_max_size": {"densify_size_thresh": NO_LIMIT, "cull_scale_thresh": NO_LIMIT},
    "priors_anisotropic": {"force_isotropic": False},
    "gold": {"cluster_threshold": 0.02, "densify_size_thresh": 0.018},         # Au bonds are longer
}
# Every series is reconstructed once, except that "priors" is repeated without each of the priors.
RUN_NAMES = [*SERIES, *(name for name in SPECIAL_SETTINGS if name not in SERIES)]


def reconstruct(name, out) -> None:
    series = "priors" if name.startswith("priors") else name
    projections, angles = np.load(DATA / series / "projections.npy"), np.load(DATA / series / "angles.npy")
    # The paper's runs have z along the beam at 90 degrees, hence the - 90.
    dataset = gaussian_splatoms.write_dataset(out / name / "dataset", projections, angles - 90, PIXEL_SIZE, rescale=False)
    gaussian_splatoms.fit(dataset, out / name, steps=10000,
                       learn="both" if name == "misaligned_corrected" else "atoms",
                       model_settings={**SETTINGS, **SPECIAL_SETTINGS.get(name, {})}, pose_schedule=POSE_SCHEDULE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", default=RUN_NAMES, help="runs to make; all by default")
    parser.add_argument("--out", type=Path, default=RUNS, help="folder for the results")
    args = parser.parse_args()

    simulate_missing()
    for name in args.names:
        reconstruct(name, args.out)

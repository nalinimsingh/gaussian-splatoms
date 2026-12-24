"""Align the experimental tilt series and reconstruct its atoms (about 70 min on one GPU).

    python reconstruct.py [--out runs]

Finished steps are kept, so running this again continues an interrupted reconstruction.
Only the images and the main tilt angles are used, never the published atoms.
"""

import argparse
from pathlib import Path

import gaussian_splatoms
from get_data import PIXEL_SIZE, download, load_tilt_series

RUNS = Path(__file__).resolve().parent / "runs"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RUNS, help="folder for the results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    download()
    images, angles = load_tilt_series()
    gaussian_splatoms.reconstruct(images, angles, args.out, pixel_size=PIXEL_SIZE, align=True, seed=args.seed)

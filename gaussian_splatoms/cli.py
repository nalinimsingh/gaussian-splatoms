"""The ``gaussian-splatoms`` command."""

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(prog="gaussian-splatoms", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("reconstruct", help="reconstruct atoms from images and tilt angles",
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    command.add_argument("projections", type=Path, help=".npy file, shape (views, rows, columns), tilt axis along the rows")
    command.add_argument("angles", type=Path, help=".npy or text file, in degrees; one tilt angle per image, "
                                                   "or a row of three: tilt, pitch, yaw")
    command.add_argument("--pixel-size", type=float, required=True, help="Å per pixel")
    command.add_argument("--out", type=Path, required=True, help="folder for the results")
    command.add_argument("--align", action="store_true", help="also correct the rotation and shift of every image")
    command.add_argument("--min-distance", type=float, default=1.8, help="Å; atoms closer than this are merged")
    command.add_argument("--volume", action="store_true", help="also write the atoms as a volume, volume.npy")
    command.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    from . import draw_volume, load_atoms, reconstruct

    projections = np.load(args.projections)
    angles = np.load(args.angles) if args.angles.suffix == ".npy" else np.loadtxt(args.angles)
    try:
        result = reconstruct(projections, angles, args.out, pixel_size=args.pixel_size,
                             align=args.align, min_distance=args.min_distance, seed=args.seed)
    except (ValueError, FileExistsError, RuntimeError) as error:
        raise SystemExit(f"error: {error}") from None
    print(f"\natoms: {result / 'atoms.csv'}\nposes: {result / 'transforms.json'}")
    if args.volume:
        np.save(result / "volume.npy", draw_volume(load_atoms(result), projections.shape[1], args.pixel_size))
        print(f"volume: {result / 'volume.npy'}")

"""The whole reconstruction, from images and tilt angles to atoms."""

from pathlib import Path

from .dataset import write_dataset
from .fit import fit


def reconstruct(projections, angles, out, *, pixel_size, align=False, min_distance=1.8, seed=42) -> Path:
    """Reconstruct the atoms of a tilt series, and return the folder with the result.

    projections     images, shape (views, rows, columns), with the tilt axis along the rows
    angles          tilt angles in degrees, one per image; or (tilt, pitch, yaw), shape (views, 3)
    out             folder for all results; running again continues where it stopped
    pixel_size      Å
    align           also learn a small rotation and shift for every image
    min_distance    Å; atoms closer than this are merged, so choose a bit less than the bond length
    """
    out = Path(out)
    if align and (out / "final").exists() and not (out / "1_coarse").exists():
        raise FileExistsError(f"{out} holds a reconstruction without align: choose a new folder, or delete it")

    nominal = write_dataset(out / "nominal", projections, angles, pixel_size)
    options = dict(min_distance=min_distance, seed=seed)
    if not align:
        return fit(nominal, out / "final", learn="atoms", **options)

    # 1. Coarse joint optimization
    coarse = fit(nominal, out / "1_coarse", learn="both", **options)

    # 2. Alternate optimization of atoms and poses
    atoms = fit(coarse, out / "2a_atoms", learn="atoms", start=coarse, **options)
    poses = fit(coarse, out / "2b_poses", learn="poses", start=atoms, **options)
    atoms = fit(poses, out / "2c_atoms", learn="atoms", start=atoms, **options)

    # 3. Jointly finetune poses and atoms
    fine = fit(nominal, out / "3_finetune", learn="both", start=atoms, keep_count=True, steps=30000, **options)

    # 4. Final: only learn atoms on frozen, previously learned poses
    return fit(fine, out / "final", learn="atoms", **options)

"""One fit: learn the atoms, the poses of the images, or both."""

import json
import os
import subprocess
import sys
from pathlib import Path


def fit(dataset, out, *, learn="atoms", start=None, keep_count=False, steps=15000, min_distance=1.8, seed=42,
        model_settings=None, pose_schedule=None) -> Path:
    """Fit atoms to a tilt series on one GPU, and return ``out``.

    dataset         folder made by write_dataset, or an earlier fit, whose poses are then used
    out             folder for the result; a finished fit is not repeated
    learn           "atoms", "poses" or "both"
    start           an earlier fit whose atoms are the starting point; None starts from random atoms
    keep_count      move and resize atoms, but never add, merge or remove any
    min_distance    Å; atoms closer than this are merged
    model_settings  changes to the settings in train.py, by their nerfstudio (SplatfactoModelConfig) names
    pose_schedule   changes to the learning rate schedule of the poses

    ``out`` then holds:

    atoms.csv            position, width and amplitude of every atom
    transforms.json      the poses, so that ``out`` can be the ``dataset`` of another fit
    summary.json         number of atoms, and mean absolute error of every image
    settings.json        the arguments of this function
    nerfstudio_models/   the full model
    """
    out = Path(out).resolve()
    relative = lambda folder: os.path.relpath(Path(folder).resolve(), out)  # noqa: E731
    settings = dict(dataset=relative(dataset), learn=learn, start=start and relative(start), keep_count=keep_count,
                    steps=steps, min_distance=min_distance, seed=seed,
                    model_settings=model_settings or {}, pose_schedule=pose_schedule or {})

    if (out / "summary.json").exists():
        if json.loads((out / "settings.json").read_text()) != settings:
            raise FileExistsError(f"{out} holds a fit with other settings: choose a new folder, or delete it")
        print(f"{out.name}: already done")
        return out

    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=1))
    print(f"{out.name}: fitting {learn}, {steps} steps (progress in {out / 'log.txt'})", flush=True)
    with open(out / "log.txt", "w") as log:
        process = subprocess.run([sys.executable, "-m", "gaussian_splatoms.train", str(out)],
                                 stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        last_lines = (out / "log.txt").read_text(errors="replace").splitlines()[-15:]
        raise RuntimeError("\n".join([f"the fit failed, see {out / 'log.txt'}. It ends with:", *last_lines]))
    summary = json.loads((out / "summary.json").read_text())
    print(f"{out.name}: {summary['n_atoms']} atoms, mean image error {summary['mean_error']:.3f}", flush=True)
    return out

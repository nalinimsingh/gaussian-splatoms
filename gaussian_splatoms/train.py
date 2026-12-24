"""The training behind fit(), which runs it as ``python -m gaussian_splatoms.train FOLDER``.

Lengths in the training code are fractions of the image width; the settings below are in Å
and converted here.
"""

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from nerfstudio.configs.method_configs import method_configs
from nerfstudio.engine.callbacks import TrainingCallbackAttributes
from nerfstudio.scripts.train import _set_random_seed

from .atoms import load_atoms, load_checkpoint
from .dataset import field_of_view, read_transforms

NEVER = 10**9

# Found on the experimental FePt nanoparticle, in Å.
MAX_SIGMA = 1.23136            # wider Gaussians are split
GAP = (1.4208, 2.8416)         # atoms are added at points this far from their nearest atom


def make_config(out: Path, dataset: Path, settings: dict):
    learn, steps = settings["learn"], settings["steps"]
    unit = field_of_view(dataset)
    config = copy.deepcopy(method_configs["splatfacto"])
    model = config.pipeline.model

    # Start from 100,000 random atoms, sized by the distance to their neighbours.
    model.random_init, model.seed_scales, model.seed_opacities = True, False, False

    # Every 1000 steps: split wide atoms, add atoms in gaps, merge atoms that are too close,
    # and drop atoms that are faint or lie outside the particle's silhouette in any image.
    model.warmup_length = 1000
    model.densify_size_thresh = MAX_SIGMA / unit
    model.random_add_count, model.random_add_stop_at = 20000, 10000
    model.random_add_min_distance, model.random_add_max_distance = (distance / unit for distance in GAP)
    model.cluster_threshold = model.cluster_threshold_start = settings["min_distance"] / unit
    model.cull_alpha_thresh_start, model.cull_alpha_thresh = 0.0, 3.0
    model.cull_alpha_schedule_steps = 10000
    model.support_cull = True
    if settings["keep_count"] or learn == "poses":
        model.warmup_length = NEVER
        model.random_add_count = 0

    if learn == "poses":
        for name, group in config.optimizers.items():
            if name != "camera_opt":
                group["optimizer"].lr, group["scheduler"] = 0.0, None

    if learn != "atoms":
        model.camera_optimizer.mode = "SO3xR3"        # one rotation and one shift per image
        # Random atoms need to learn coarse structure before optimizing poses.
        model.camera_optimizer_start_at = 1000 if settings["start"] is None else 0
        schedule = config.optimizers["camera_opt"]["scheduler"]       # from 1e-4 down to 5e-7
        schedule.warmup_steps, schedule.max_steps = 100, steps
        change(schedule, settings["pose_schedule"])
    change(model, settings["model_settings"])

    config.data = config.pipeline.datamanager.data = config.pipeline.datamanager.dataparser.data = dataset
    # nerfstudio writes to <output_dir>/<experiment>/<method>/<timestamp>; make that ``out``.
    config.output_dir, config.experiment_name, config.method_name, config.timestamp = out.parent, out.name, ".", "."
    config.max_num_iterations = steps
    config.steps_per_save = NEVER                     # only at the end
    config.vis = "tensorboard"
    config.machine.seed = settings["seed"]
    return config


def change(config, changes: dict) -> None:
    for name, value in changes.items():
        if not hasattr(config, name):
            raise AttributeError(f"{type(config).__name__} has no setting {name!r}")
        setattr(config, name, value)


def start_from(trainer, run: Path) -> None:
    """Replace the random atoms by those of an earlier fit, with fresh optimizers."""
    checkpoint, model = load_checkpoint(run), trainer.pipeline.model
    for name in list(model.gauss_params):
        model.gauss_params[name] = torch.nn.Parameter(checkpoint[f"_model.gauss_params.{name}"].to(model.device))
    trainer.optimizers = trainer.setup_optimizers()
    trainer.callbacks = trainer.pipeline.get_training_callbacks(TrainingCallbackAttributes(
        optimizers=trainer.optimizers, grad_scaler=trainer.grad_scaler, pipeline=trainer.pipeline, trainer=trainer))


@torch.no_grad()
def write_result(trainer, out: Path, dataset: Path) -> None:
    """Write the poses, the atoms, and the error of every image."""
    model, data = trainer.pipeline.model, trainer.pipeline.datamanager
    model.train()                                     # learned poses are only applied in training mode
    cameras = data.train_dataset.cameras.to(model.device)
    transforms = read_transforms(dataset)
    errors = []
    for i, frame in enumerate(transforms["frames"]):
        camera = cameras[i:i + 1]
        camera.metadata = {"cam_idx": i}
        pose = np.eye(4)
        pose[:3] = model.camera_optimizer.apply_to_camera(camera)[0].cpu().numpy()
        frame["transform_matrix"] = pose.tolist()
        frame["file_path"] = os.path.relpath(dataset / frame["file_path"], out)
        measured = data.cached_train[i]["image"].to(model.device)
        errors.append(float((model.get_outputs(camera)["rgb"] - measured).abs().mean()))
    (out / "transforms.json").write_text(json.dumps(transforms, indent=4))

    atoms = load_atoms(out)
    np.savetxt(out / "atoms.csv", np.column_stack(atoms), delimiter=",", fmt="%.4f", comments="",
               header="x_angstrom,y_angstrom,z_angstrom,sigma_angstrom,amplitude")
    summary = {"n_atoms": len(atoms.positions), "mean_error": float(np.mean(errors)), "error_per_image": errors}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def main(out: Path) -> None:
    settings = json.loads((out / "settings.json").read_text())
    dataset = (out / settings["dataset"]).resolve()
    config = make_config(out, dataset, settings)
    config.save_config()
    _set_random_seed(config.machine.seed)
    trainer = config.setup(local_rank=0, world_size=1)
    trainer.setup()
    if settings["start"] is not None:
        start_from(trainer, (out / settings["start"]).resolve())
    trainer.train()
    write_result(trainer, out, dataset)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

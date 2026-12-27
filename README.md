# Gaussian Splatoms 🫟

Gaussian Splatoms solves for a 3D atomic structure from a series of electron
tomography projections acquired at a range of tilt angles.

Conventional approaches first solve for a volume and then postprocess to
identify atoms. Gaussian Splatoms instead directly solves for the atoms. This
improves robustness to missing measurements and noise.

Read more in our [paper](https://arxiv.org/abs/2611.23444).

![Gaussian Splatoms reconstructs the atoms of an FePt nanoparticle from experimental tilt images, and compares the result with a conventional reconstruction](assets/gaussian_splatoms_movie_z_16x9.gif)

## Installation

Requires Linux and an NVIDIA GPU.

```bash
git clone --recursive https://github.com/nalinimsingh/gaussian-splatoms
cd gaussian-splatoms
conda env create -f environment.yml
conda activate gaussian-splatoms
pip install --no-build-isolation -e ./gsplat
pip install -e ./nerfstudio -e .
```

`gsplat/` and `nerfstudio/` are our own versions of these libraries, which
implement a parallel-beam tomography model and incorporate atomic priors. If
you've previously installed the base implementations of these libraries, those
will not work.

## Reconstruct your data

```bash
gaussian-splatoms reconstruct projections.npy angles.npy \
    --pixel-size 0.37 --align --out results
```

| input | |
|---|---|
| `projections.npy` | images (views, rows, columns) with the tilt axis along the rows |
| `angles.npy` | tilt angles in degrees (views); or, if refined angles are available, three per image about xyz (views, 3) |
| `--pixel-size` | in Å |
| `--align` | additionally optimize a small rotation and shift for each tilt angle |
| `--min-distance` | in Å; atoms closer than this are merged (default 1.8) |
| `--volume` | also saves the atoms as a volume |
| `--out` | output directory |

Note: Angles follow the right-hand rule about x (left to right in the images), y (up)
and z (out of the image, towards the viewer), and describe the rotation of the
detector, not the particle. A positive tilt thus moves the side of the
particle facing the viewer up in the image.

The result is saved in `results/final/`:

- `atoms.csv`: position, width (in Å) and amplitude of every atom. Heavier
  elements have larger amplitudes
- `transforms.json`: the (optionally optimized) pose of every image.
- `summary.json`: the number of atoms and the remaining error of every image.

The optimization can also be run from Python:

```python
import gaussian_splatoms

result = gaussian_splatoms.reconstruct(
    projections, angles, "results", pixel_size=0.37, align=True)
atoms = gaussian_splatoms.load_atoms(result)
```

The default settings were found on FePt nanoparticles with images of 0.37 Å per
pixel. For very different data, see `model_settings` in
[`fit.py`](gaussian_splatoms/fit.py).

## Try the example

[`example/example.ipynb`](example/example.ipynb) shows a workflow to simulate
tilt measurements, fit atoms, and visualize results.

## Citation

If you find these ideas or code useful, please cite our most recent preprint or
ICCP paper:

```bibtex
@article{singh2026gaussian,
  title={Gaussian Splatoms: Direct Atomic Structure Identification in Electron Tomography},
  author={Singh, Nalini and Chien, Tiffany and Lim, Cedric and McCray, Arthur RC and Ophus, Colin and Waller, Laura},
  journal={arXiv preprint arXiv:2611.23444},
  year={2026}
}

@inproceedings{singh2025gaussian,
  title={A Gaussian Parameterization for Direct Atomic Structure Identification in Electron Tomography},
  author={Singh, Nalini M and Chien, Tiffany and McCray, Arthur RC and Ophus, Colin and Waller, Laura},
  booktitle={2025 IEEE International Conference on Computational Photography (ICCP)},
  pages={1--10},
  year={2025},
  organization={IEEE}
}
```

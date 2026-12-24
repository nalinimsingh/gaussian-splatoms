# Paper Figures

This directory contains code to reproduce the paper figures. For both simulation and experimental data,
there are three scripts:

- `python get_data.py`: simulates and/or downloads the tiltseries to `data/`
- `python reconstruct.py`: reconstructs the atomic structure in `runs/`, optionally aligning projections
- `python make_figures.py`: draws figures in `figures/` and computes relevant metrics

## Simulation

`SERIES` in `get_data.py` lists the different sets of tilt series, which vary up to one variable from
tilts of ±70° in 2° steps at a dose of 7×10⁵ electrons per Å².
The simulated particles are in `structures/`.

`make_figures.py` can also make a single figure:

| `python make_figures.py ...` | figures |
|---|---|
| `summary` | summary describing all parameter sweeps, only with `--baselines` |
| `sweeps` | missing wedge, angular step, and noise experiments at each level |
| `misalignment` | reconstruction with and without joint tilt angle optimization |
| `amplitudes` | summary of Fe/Pt amplitude histograms |
| `priors` | ablation study without physical priors |
| `gold` | Au particle reconstruction with similar hyperparameters |

### INR and GENFIRE Baselines

By default, the figures show results from Gaussian Splatoms only, without the baselines,
whose source code is not public.

```bash
python make_figures.py --baselines        # writes to figures/with_baselines/
```

generates the figures including baseline results from the same `projections.npy` and `angles.npy`,
assuming the baseline reconstructions are saved in `simulation/baselines/` as:

    baselines/inr/volumes/<series>.npy        baselines/genfire/volumes/<series>.npy

Atoms in these volumes are traced with [quantem](https://github.com/cophus/quantem/tree/atom_3d).
Please contact us if you would like to see the baseline reconstructions.

## Experiment

The data are from [Yang et al., Nature 2017](https://doi.org/10.1038/nature21042). Only the images and
the main tilt angles are used for the reconstruction.

In `make_figures.py`, we compare to the published atomic structure for scoring.

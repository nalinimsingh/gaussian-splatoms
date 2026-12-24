"""Find atoms in a volume with quantem (https://github.com/cophus/quantem, branch atom_3d).

quantem needs a newer Python than nerfstudio. Only its atom tracing is used here, so that one
file is loaded on its own, with small stand-ins for the parts of quantem it imports.
Install it with

    pip install --no-deps --ignore-requires-python "git+https://github.com/cophus/quantem.git@atom_3d"
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np


def find_atoms(volume, min_distance) -> np.ndarray:
    """Atom positions in voxels, at least ``min_distance`` voxels apart."""
    dataset = Dataset3d(np.asarray(volume, np.float32))
    atoms = load_quantem().Atoms.from_dataset(dataset, sigma_init=2.0, background=True, background_degree=4, device="cpu")
    atoms.find_initial(threshold_fraction=0.99, min_distance=min_distance, progress=False)
    atoms.refine(num_iterations=100, min_distance=min_distance, progress=False)
    return atoms._positions.detach().cpu().numpy().astype(np.float32)


class Dataset3d:
    def __init__(self, array):
        self.array, self.tensor, self.name = array, None, "volume"
        self.sampling, self.origin = np.ones(3), np.zeros(3)
        self.units, self.signal_units = ["pixels"] * 3, "arb. units"


class Vector:
    def __init__(self):
        self.data = np.zeros((0, 5), np.float32)

    @classmethod
    def from_shape(cls, shape=(), fields=None, units=None, name=""):
        vector = cls()
        vector.fields, vector.units, vector.name = fields, units, name
        return vector

    def __setitem__(self, key, value):
        self.data = np.asarray(value)

    def numpy(self):
        return self.data


class AutoSerialize:
    def __init__(self, *args, **kwargs):
        pass


def load_quantem():
    """quantem/tomography/atom_trace.py as a module."""
    name = "quantem.tomography.atom_trace"
    if name in sys.modules:
        return sys.modules[name]
    folder = Path(importlib.util.find_spec("quantem").submodule_search_locations[0])
    for package in ("quantem", "quantem.core", "quantem.core.io", "quantem.tomography"):
        sys.modules[package] = types.ModuleType(package)
        sys.modules[package].__path__ = []
    for module, contents in (("quantem.core.datastructures", {"Dataset3d": Dataset3d, "Vector": Vector}),
                             ("quantem.core.io.serialize", {"AutoSerialize": AutoSerialize})):
        sys.modules[module] = types.ModuleType(module)
        vars(sys.modules[module]).update(contents)
    sys.modules["quantem.core"].config = load_file("quantem.core.config", folder / "core" / "config.py")
    return load_file(name, folder / "tomography" / "atom_trace.py")


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    sys.modules[name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

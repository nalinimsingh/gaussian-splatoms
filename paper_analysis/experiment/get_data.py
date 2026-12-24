"""Download the published FePt tilt series, if it is not in data/ already (about 95 MB).

    python get_data.py

The data are from Yang et al., Nature 542, 75 (2017), https://doi.org/10.1038/nature21042,
and are hosted at http://www.physics.ucla.edu/research/imaging/FePt/index.html.
"""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.io

DATA = Path(__file__).resolve().parent / "data"
URL = "http://www.physics.ucla.edu/research/imaging/FePt/Data/"
PIXEL_SIZE = 0.37         # Å, of the images and of the published volume

# File: (where to download it, SHA-256 checksum)
FILES = {
    "FePt_Denoised_Projections.mat": (
        "FePt_Denoised_Projections.mat", "061c3f14f501ad5e0a0c6730c623b093141b8606497cd3f327403247c41c2de5"),
    "FePt_final_Angles.mat": (
        "FePt_final_Angles.mat", "0c36de6ccccb61fa12ad6d0b771dd1db3416f4ebd7cd1ab56c55ef4188d47309"),
    "FePt_reconstruction_volume.mat": (
        "FePt_reconstruction_volume.mat", "5f249ff453defe5cda7d9fb9af1d059439e06c51918e7020eae9e47a1191c140"),
    "FePt_FullParticleModel_FinalModel.xyz": (
        "Final_Model.zip", "5c7a6e462f15cfdb66db88059b6202a9f2b55fc93d0dc4129fc33d8945578dd1"),
}


def download() -> None:
    DATA.mkdir(exist_ok=True)
    for name, (source, checksum) in FILES.items():
        if (DATA / name).exists():
            continue
        print(f"downloading {name}", flush=True)
        with urllib.request.urlopen(URL + source, timeout=60) as response:
            content = response.read()
        if source.endswith(".zip"):
            content = zipfile.ZipFile(io.BytesIO(content)).read(name)
        if hashlib.sha256(content).hexdigest() != checksum:
            raise RuntimeError(f"{URL + source} is not the file this code was written for")
        partial = DATA / f"{name}.partial"       # so that an interrupted download is not mistaken for the file
        partial.write_bytes(content)
        partial.replace(DATA / name)


def load_tilt_series():
    """The measured images (views, rows, columns), with the tilt axis along the rows, and their tilt angles."""
    images = scipy.io.loadmat(DATA / "FePt_Denoised_Projections.mat")["Mproj"]
    return images.transpose(2, 1, 0), load_angles()


def load_angles() -> np.ndarray:
    """The main tilt angles, in degrees. A small refined angle, listed for 16 views, is left out."""
    return load_published_angles()[:, 0]


def load_published_angles() -> np.ndarray:
    """All the published angles, in degrees: (tilt, pitch, yaw) of every view. The yaw is always 0.

    The file does not name its angles. Reading the second as a pitch, with this sign, is what
    brings the projections of the published volume closest to the images.
    """
    return scipy.io.loadmat(DATA / "FePt_final_Angles.mat")["new_angles"].T


if __name__ == "__main__":
    download()
    images, angles = load_tilt_series()
    print(f"{len(images)} images of {images.shape[1]} x {images.shape[2]} pixels, "
          f"tilted from {angles.min():.1f} to {angles.max():.1f} degrees")

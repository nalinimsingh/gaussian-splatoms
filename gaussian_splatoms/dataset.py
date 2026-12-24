"""Write a tilt series in the format the training code reads.

The coordinate system: x is the tilt axis (left to right in the images), and z points
along the beam at 0 degrees, out of the image; y points up. The origin is the centre of the images.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BRIGHTEST = 256.0      # the training settings assume images of about this maximum


def write_dataset(folder, projections, angles, pixel_size, rescale=True) -> Path:
    """Write ``projections`` (views, rows, columns) and their ``angles`` (degrees) to ``folder``.

    ``angles`` has one tilt angle per image, or three: (tilt, pitch, yaw), see ``view_pose``.
    ``pixel_size`` is in Å. The images are scaled to a maximum of 256, unless ``rescale`` is off.
    The folder gets one .npy file per image, and transforms.json with the pose of every image.
    """
    folder, projections, angles = Path(folder), np.asarray(projections), np.asarray(angles, dtype=float)
    check(projections, angles)
    scale = BRIGHTEST / projections.max() if rescale else 1.0
    images = (scale * projections).astype(np.float32)
    if (folder / "transforms.json").exists() and not holds(folder, images, angles, pixel_size):
        raise FileExistsError(f"{folder} holds another tilt series or pixel size: "
                              "choose a new folder for the results, or delete it")

    (folder / "images").mkdir(parents=True, exist_ok=True)
    frames = []
    for i, (image, angle) in enumerate(zip(images, angles)):
        name = f"images/frame_{i:05d}.npy"
        np.save(folder / name, image)
        frames.append({"file_path": name, "transform_matrix": view_pose(angle).tolist()})

    size = images.shape[1]
    transforms = {"camera_model": "ORTHOPHOTO", "w": size, "h": size, "fl_x": size, "fl_y": size,
                  "cx": size / 2, "cy": size / 2, "pixel_size": float(pixel_size), "frames": frames}
    (folder / "transforms.json").write_text(json.dumps(transforms, indent=4))
    return folder


def holds(folder, images, angles, pixel_size) -> bool:
    """Is this the tilt series that was written to ``folder`` before?"""
    transforms = read_transforms(folder)
    frames = transforms["frames"]
    return np.isclose(transforms["pixel_size"], pixel_size) and len(frames) == len(images) and all(
        np.allclose(frame["transform_matrix"], view_pose(angle))
        and np.array_equal(np.load(folder / frame["file_path"]), image)
        for frame, image, angle in zip(frames, images, angles))


def view_pose(angles) -> np.ndarray:
    """Camera-to-world matrix of a view, from its tilt angle or its (tilt, pitch, yaw), in degrees.

    The camera's rotation is Rx(tilt) @ Ry(pitch) @ Rz(yaw): tilt is about the tilt axis, pitch about
    the vertical axis of the image, and yaw turns the image in its own plane.
    """
    tilt, pitch, yaw = angles if np.ndim(angles) else (angles, 0, 0)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("XYZ", (tilt, pitch, yaw), degrees=True).as_matrix()
    pose[:3, 3] = pose[:3, 2]          # the camera sits at distance 1 and looks at the origin
    return pose


def check(projections, angles) -> None:
    if projections.ndim != 3:
        raise ValueError(f"projections must have shape (views, rows, columns), not {projections.shape}")
    if angles.shape not in ((len(projections),), (len(projections), 3)):
        raise ValueError("expected one angle or a row of three angles per image, but projections have shape "
                         f"{projections.shape} (views, rows, columns) and angles {angles.shape}")
    if projections.shape[1] != projections.shape[2]:
        raise ValueError(f"images must be square, not {projections.shape[1:]}: crop them or pad them with zeros")
    if not (np.isfinite(projections).all() and np.isfinite(angles).all()):
        raise ValueError("projections and angles must not contain NaN or infinity")
    if projections.max() <= 0:
        raise ValueError("projections must be positive where there is material, and about 0 in the background")


def read_transforms(folder) -> dict:
    return json.loads((Path(folder) / "transforms.json").read_text())


def field_of_view(folder) -> float:
    """Width of the images in Å. The training code uses this as its unit of length."""
    transforms = read_transforms(folder)
    return transforms["pixel_size"] * transforms["w"]

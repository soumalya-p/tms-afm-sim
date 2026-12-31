"""Simulate what an AFM would record for one molecule, and measure it the way a real particle is measured.

Lengths are in nanometres throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

FEATURES = ["height_nm", "area_nm2", "eq_diam_nm", "feret_min_nm", "feret_max_nm", "aspect", "volume_nm3", "n_lobes"]


@dataclass(frozen=True)
class Imaging:
    """Imaging conditions and particle filter. Every value must be given, so none is used by accident."""

    pixel_nm: float
    tip_radius_nm: float
    tip_half_angle_deg: float
    noise_nm: float
    drying_factor: float
    drying_mode: str  # "atoms" squeezes atom centres only; "surface" squeezes the finished surface
    grid_nm: float
    threshold_nm: float
    min_area_nm2: float
    min_height_nm: float

    @classmethod
    def from_dict(cls, d: dict) -> Imaging:
        known = {f.name for f in fields(cls)}
        if set(d) != known:
            raise ValueError(f"imaging settings: missing {sorted(known - set(d))}, unknown {sorted(set(d) - known)}")
        if d["drying_mode"] not in ("atoms", "surface"):
            raise ValueError("drying_mode must be 'atoms' or 'surface'")
        return cls(**d)


def top_surface(xyz: np.ndarray, radii: np.ndarray, grid: float, pad: float) -> np.ndarray:
    """Height map of hard spheres resting on a flat surface at zero."""
    xyz = xyz.copy()
    xyz[:, 2] -= (xyz[:, 2] - radii).min()
    lo = xyz[:, :2].min(0) - pad
    nx, ny = ((xyz[:, :2].max(0) + pad - lo) / grid).astype(int) + 1
    H = np.zeros((ny, nx))
    gx, gy = np.arange(nx) * grid + lo[0], np.arange(ny) * grid + lo[1]
    ix, iy = ((xyz[:, 0] - lo[0]) / grid).astype(int), ((xyz[:, 1] - lo[1]) / grid).astype(int)
    reach = int(np.ceil(radii.max() / grid))
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            jx, jy = np.clip(ix + dx, 0, nx - 1), np.clip(iy + dy, 0, ny - 1)
            d2 = (gx[jx] - xyz[:, 0]) ** 2 + (gy[jy] - xyz[:, 1]) ** 2
            ok = d2 < radii**2
            np.maximum.at(H, (jy[ok], jx[ok]), xyz[ok, 2] + np.sqrt(radii[ok] ** 2 - d2[ok]))
    return H


def tip_shape(radius: float, half_angle_deg: float, height: float, grid: float) -> np.ndarray:
    """Tip surface above its apex: a sphere that runs smoothly into a cone, up to `height`."""
    th = np.deg2rad(half_angle_deg)
    r_join = radius * np.cos(th)
    z_join = radius - np.sqrt(radius**2 - r_join**2)
    m = int(np.ceil((r_join + (height - z_join) * np.tan(th)) / grid))
    y, x = np.mgrid[-m : m + 1, -m : m + 1] * grid
    r = np.hypot(x, y)
    sphere = radius - np.sqrt(np.clip(radius**2 - r**2, 0, None))
    return np.where(r <= r_join, sphere, z_join + (r - r_join) / np.tan(th))


def scan(xyz: np.ndarray, radii: np.ndarray, im: Imaging) -> np.ndarray:
    """Noise-free image of one oriented molecule on the fine grid (grey-scale dilation, Villarrubia 1997)."""
    pad = im.tip_radius_nm + 10
    if im.drying_mode == "atoms":
        H = top_surface(xyz * [1, 1, im.drying_factor], radii, im.grid_nm, pad)
    else:
        H = top_surface(xyz, radii, im.grid_nm, pad) * im.drying_factor
    tip = tip_shape(im.tip_radius_nm, im.tip_half_angle_deg, H.max() + 1, im.grid_nm)
    return ndimage.grey_dilation(H, structure=-tip, size=tip.shape, mode="constant", cval=0.0)


def to_pixels(fine: np.ndarray, im: Imaging, half_width_nm: float = 60.0) -> np.ndarray:
    """Resample a fine image to the real pixel size, centred on the particle."""
    cy, cx = ndimage.center_of_mass(fine > 0.05 * fine.max())
    half = int(np.ceil(half_width_nm / im.pixel_nm))
    offsets = (np.arange(2 * half) - half) * im.pixel_nm / im.grid_nm
    return ndimage.map_coordinates(fine, np.meshgrid(cy + offsets, cx + offsets, indexing="ij"), order=1, cval=0.0)


def feret(mask: np.ndarray, pixel: float) -> tuple[float, float]:
    """Smallest and largest caliper width of a mask, in 2 degree steps."""
    y, x = np.nonzero(mask)
    points = np.c_[x, y] * pixel
    angles = np.deg2rad(np.arange(0, 180, 2))
    p = points @ np.array([np.cos(angles), np.sin(angles)])
    widths = np.ptp(p, axis=0) + pixel
    return float(widths.min()), float(widths.max())


def count_lobes(image: np.ndarray, mask: np.ndarray, pixel: float) -> int:
    smooth = ndimage.gaussian_filter(np.where(mask, image, 0), 1.0)
    size = max(3, int(round(6 / pixel)) | 1)
    peaks = (smooth == ndimage.maximum_filter(smooth, size=size)) & (smooth > 0.5 * smooth.max()) & mask
    return int(peaks.sum())


def measure(image: np.ndarray, im: Imaging) -> tuple[dict, np.ndarray] | None:
    """Find the largest particle and measure it; None if nothing passes the filter."""
    labels, n = ndimage.label(image > im.threshold_nm)
    if n == 0:
        return None
    mask = labels == 1 + np.argmax(ndimage.sum(labels > 0, labels, range(1, n + 1)))
    area = float(mask.sum()) * im.pixel_nm**2
    height = float(image[mask].max())
    if area < im.min_area_nm2 or height < im.min_height_nm:
        return None
    fmin, fmax = feret(mask, im.pixel_nm)
    return {
        "height_nm": round(height, 3),
        "area_nm2": round(area, 1),
        "eq_diam_nm": round(2 * np.sqrt(area / np.pi), 2),
        "feret_min_nm": round(fmin, 2),
        "feret_max_nm": round(fmax, 2),
        "aspect": round(fmax / fmin, 3),
        "volume_nm3": round(float(image[mask].sum()) * im.pixel_nm**2, 1),
        "n_lobes": count_lobes(image, mask, im.pixel_nm),
    }, mask


def random_views(xyz: np.ndarray, radii: np.ndarray, im: Imaging, n: int, rng: np.random.Generator):
    """Yield `n` noisy images of a molecule that landed in random orientations."""
    for R in Rotation.random(n, random_state=int(rng.integers(1 << 31))):
        image = to_pixels(scan(R.apply(xyz), radii, im), im)
        yield image + rng.normal(0, im.noise_nm, image.shape)

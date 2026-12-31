"""Physics checks with known answers, and consistency of the measurements."""

import numpy as np
import pytest
from scipy import ndimage

from afmsim.imaging import Imaging, feret, measure, scan, tip_shape, to_pixels, top_surface

SETTINGS = {
    "pixel_nm": 1.0,
    "tip_radius_nm": 8.0,
    "tip_half_angle_deg": 15.0,
    "noise_nm": 0.0,
    "drying_factor": 1.0,
    "drying_mode": "atoms",
    "grid_nm": 0.25,
    "threshold_nm": 1.2,
    "min_area_nm2": 100.0,
    "min_height_nm": 1.5,
}


def settings(**changes):
    return Imaging.from_dict({**SETTINGS, **changes})


@pytest.mark.parametrize(("ball", "tip"), [(2.0, 2.0), (3.0, 8.0), (5.0, 12.0)])
def test_ball_under_round_tip_matches_formula(ball, tip):
    """A ball of radius a under a tip of radius R looks 2a tall and as wide as a ball of radius a + R."""
    grid = 0.25
    image = scan(np.zeros((1, 3)), np.array([ball]), settings(tip_radius_nm=tip, grid_nm=grid))
    width = (image > ball).sum(1).max() * grid
    expected = 2 * np.sqrt((ball + tip) ** 2 - tip**2)
    assert image.max() == pytest.approx(2 * ball, abs=1e-9)
    assert abs(width - expected) <= 2 * grid


def test_tip_joins_smoothly():
    tip = tip_shape(8, 15, 20, 0.05)
    row = tip[tip.shape[0] // 2]
    slope = np.diff(row) / 0.05
    assert tip.min() == 0
    assert np.abs(slope).max() == pytest.approx(1 / np.tan(np.deg2rad(15)), rel=0.01)
    assert np.all(np.diff(row[len(row) // 2 :]) >= 0)


def test_sharper_tip_gives_narrower_image():
    xyz, radii = np.zeros((1, 3)), np.array([3.0])
    widths = [(scan(xyz, radii, settings(tip_radius_nm=r)) > 1.2).sum() for r in (2, 8, 12)]
    assert widths == sorted(widths)


def test_drying_modes_differ_as_documented():
    """'surface' scales the height exactly; 'atoms' leaves the atom radii at full size."""
    xyz = np.array([[0, 0, 0], [0, 0, 5.0]])
    radii = np.array([0.17, 0.17])
    full = top_surface(xyz, radii, 0.05, 1).max()
    exact = scan(xyz, radii, settings(drying_factor=0.2, drying_mode="surface", grid_nm=0.05, tip_radius_nm=1)).max()
    atoms = scan(xyz, radii, settings(drying_factor=0.2, drying_mode="atoms", grid_nm=0.05, tip_radius_nm=1)).max()
    assert exact == pytest.approx(0.2 * full, rel=0.02)
    assert atoms == pytest.approx(0.2 * 5 + 0.34, rel=0.02)


def test_measure_known_disc():
    y, x = np.mgrid[-30:31, -30:31]
    image = np.where(np.hypot(x, y) <= 10, 3.0, 0.0)
    found, mask = measure(image, settings())
    assert found["height_nm"] == 3.0
    assert found["eq_diam_nm"] == pytest.approx(20, rel=0.03)
    assert found["aspect"] == pytest.approx(1, abs=0.1)
    assert found["volume_nm3"] == pytest.approx(3 * mask.sum())


def test_measure_ignores_small_and_low_particles():
    image = np.zeros((60, 60))
    assert measure(image, settings()) is None
    image[10:13, 10:13] = 3.0
    assert measure(image, settings()) is None
    image[20:40, 20:40] = 1.3
    assert measure(image, settings()) is None


def test_feret_of_rectangle():
    mask = np.zeros((40, 40), bool)
    mask[10:15, 5:25] = True
    low, high = feret(mask, 1.0)
    assert low == pytest.approx(5, abs=0.5)
    assert high == pytest.approx(np.hypot(19, 4) + 1, abs=0.5)


def test_pixel_image_keeps_volume():
    fine = scan(np.zeros((1, 3)), np.array([4.0]), settings())
    coarse = to_pixels(fine, settings())
    assert coarse.sum() == pytest.approx(fine.sum() * 0.25**2, rel=0.02)
    cy, cx = ndimage.center_of_mass(coarse)
    assert abs(cy - coarse.shape[0] // 2) < 0.1 and abs(cx - coarse.shape[1] // 2) < 0.1


def test_settings_must_be_complete():
    with pytest.raises(ValueError, match="missing"):
        Imaging.from_dict({"pixel_nm": 1.0})
    with pytest.raises(ValueError, match="unknown"):
        Imaging.from_dict({**SETTINGS, "zscale": 1})

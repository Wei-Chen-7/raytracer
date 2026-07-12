"""Camera ray generation tests."""

import numpy as np

from raytracer.camera import Camera


def test_center_ray_points_at_look_target():
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=90.0)
    origins, dirs = cam.rays(width=3, height=3, samples=1)
    assert dirs.shape == (1, 3, 3, 3)
    # Odd image size: the middle pixel's center ray is exactly the forward axis.
    np.testing.assert_allclose(dirs[0, 1, 1], [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(origins[0, 1, 1], [0, 0, 0])


def test_all_directions_are_unit_length():
    cam = Camera(position=(1, 2, 3), look_at=(-4, 0, 5), fov=45.0)
    _, dirs = cam.rays(width=8, height=6, samples=2)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-12)


def test_image_plane_orientation():
    # Looking down -z with +y up: the top-left pixel should point up and to
    # the left, the bottom-right pixel down and to the right.
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=90.0)
    _, dirs = cam.rays(width=5, height=5, samples=1)
    top_left = dirs[0, 0, 0]
    bottom_right = dirs[0, -1, -1]
    assert top_left[0] < 0 and top_left[1] > 0
    assert bottom_right[0] > 0 and bottom_right[1] < 0
    # Symmetry of the mirrored corners.
    np.testing.assert_allclose(top_left, -bottom_right * [1, 1, -1], atol=1e-12)


def test_jittered_samples_stay_inside_pixels():
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=90.0)
    rng = np.random.default_rng(7)
    _, d1 = cam.rays(width=4, height=4, samples=4, rng=rng)
    # Jittered rays differ between samples but only within a pixel's extent.
    assert not np.allclose(d1[0], d1[1])
    spread = np.abs(d1.max(axis=0) - d1.min(axis=0))
    assert spread.max() < 2.0 / 4  # less than one pixel of the [-1,1] plane


def test_same_seed_reproduces_rays():
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=60.0)
    _, d1 = cam.rays(4, 4, samples=3, rng=np.random.default_rng(42))
    _, d2 = cam.rays(4, 4, samples=3, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(d1, d2)

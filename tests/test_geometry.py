"""Hand-computed intersection tests for spheres and planes."""

import numpy as np
import pytest

from raytracer.geometry import BLOCK_SIZE, Plane, Sphere
from raytracer.materials import Material
from raytracer.render import nearest_hit
from raytracer.scene import Scene


def single_ray(origin, direction):
    """Package one ray as the (1, 3) batches the intersect API expects."""
    o = np.asarray([origin], dtype=np.float64)
    d = np.asarray([direction], dtype=np.float64)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return o, d


UNIT_SPHERE_AT_MINUS5 = Sphere((0, 0, -5), 1.0, Material())


class TestSphere:
    def test_head_on_hit(self):
        # Ray from origin toward the sphere at z=-5, radius 1: the near
        # surface is at z=-4, so t = 4.
        o, d = single_ray((0, 0, 0), (0, 0, -1))
        assert UNIT_SPHERE_AT_MINUS5.intersect(o, d)[0] == pytest.approx(4.0)

    def test_miss(self):
        o, d = single_ray((0, 0, 0), (0, 1, 0))
        assert UNIT_SPHERE_AT_MINUS5.intersect(o, d)[0] == np.inf

    def test_ray_pointing_away_misses(self):
        # The sphere is behind the ray: both roots are negative.
        o, d = single_ray((0, 0, 0), (0, 0, 1))
        assert UNIT_SPHERE_AT_MINUS5.intersect(o, d)[0] == np.inf

    def test_tangent_hit(self):
        # Ray grazing the top of the sphere: discriminant is exactly zero
        # and the double root is at t = 5.
        o, d = single_ray((0, 1, 0), (0, 0, -1))
        assert UNIT_SPHERE_AT_MINUS5.intersect(o, d)[0] == pytest.approx(5.0)

    def test_ray_starting_inside_hits_far_wall(self):
        # From the center, the surface is one radius away in any direction.
        o, d = single_ray((0, 0, -5), (0, 0, -1))
        assert UNIT_SPHERE_AT_MINUS5.intersect(o, d)[0] == pytest.approx(1.0)

    def test_offset_hit_hand_computed(self):
        # Ray at x=0.6 parallel to z: hits where 0.6^2 + dz^2 = 1, i.e.
        # dz = 0.8, entry point z = -5 + 0.8 = -4.2, so t = 4.2.
        o, d = single_ray((0.6, 0, 0), (0, 0, -1))
        assert UNIT_SPHERE_AT_MINUS5.intersect(o, d)[0] == pytest.approx(4.2)

    def test_batch_of_rays(self):
        o = np.zeros((3, 3))
        d = np.array([[0, 0, -1.0], [0, 1.0, 0], [0, 0, 1.0]])
        t = UNIT_SPHERE_AT_MINUS5.intersect(o, d)
        assert t[0] == pytest.approx(4.0)
        assert t[1] == np.inf
        assert t[2] == np.inf

    def test_large_batch_matches_small_batches(self):
        # Batches above BLOCK_SIZE are split internally; results must be
        # bit-identical to intersecting the pieces separately.
        n = 2 * BLOCK_SIZE + 17
        d = np.random.default_rng(0).normal(size=(n, 3)) + [0, 0, -5]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        o = np.zeros((n, 3))
        t = UNIT_SPHERE_AT_MINUS5.intersect(o, d)
        pieces = [
            UNIT_SPHERE_AT_MINUS5.intersect(o[i : i + 1000], d[i : i + 1000])
            for i in range(0, n, 1000)
        ]
        assert 0 < np.isfinite(t).sum() < n
        np.testing.assert_array_equal(t, np.concatenate(pieces))

    def test_normal_points_outward(self):
        p = np.array([[0.0, 0.0, -4.0]])
        np.testing.assert_allclose(
            UNIT_SPHERE_AT_MINUS5.normal_at(p), [[0.0, 0.0, 1.0]]
        )


class TestPlane:
    GROUND = Plane((0, 0, 0), (0, 1, 0), Material())

    def test_hit_from_above(self):
        # Straight down from y=2: t = 2.
        o, d = single_ray((0, 2, 0), (0, -1, 0))
        assert self.GROUND.intersect(o, d)[0] == pytest.approx(2.0)

    def test_oblique_hit(self):
        # From y=1 at 45 degrees: reaches the plane after sqrt(2).
        o, d = single_ray((0, 1, 0), (1, -1, 0))
        assert self.GROUND.intersect(o, d)[0] == pytest.approx(np.sqrt(2.0))

    def test_parallel_ray_misses(self):
        o, d = single_ray((0, 1, 0), (1, 0, 0))
        assert self.GROUND.intersect(o, d)[0] == np.inf

    def test_plane_behind_ray_misses(self):
        o, d = single_ray((0, 1, 0), (0, 1, 0))
        assert self.GROUND.intersect(o, d)[0] == np.inf

    def test_normal_is_constant(self):
        p = np.array([[3.0, 0.0, -7.0], [-1.0, 0.0, 2.0]])
        np.testing.assert_allclose(
            self.GROUND.normal_at(p), [[0, 1, 0], [0, 1, 0]]
        )


def test_nearest_hit_picks_closest_and_first_on_ties():
    far = Sphere((0, 0, -9), 1.0, Material())
    near = Sphere((0, 0, -5), 1.0, Material())
    twin = Sphere((0, 0, -5), 1.0, Material())
    o = np.zeros((2, 3))
    d = np.array([[0, 0, -1.0], [0, 1.0, 0]])
    t, index = nearest_hit(Scene([far, near, twin]), o, d)
    assert t[0] == pytest.approx(4.0)
    assert index[0] == 1
    assert t[1] == np.inf


class TestCheckerMaterial:
    def test_checker_alternates(self):
        m = Material(color=(1, 1, 1), checker=(0, 0, 0), checker_scale=1.0)
        pts = np.array(
            [
                [0.5, 0.0, 0.5],  # cell (0, 0) -> even -> base color
                [1.5, 0.0, 0.5],  # cell (1, 0) -> odd  -> checker color
                [1.5, 0.0, 1.5],  # cell (1, 1) -> even -> base color
            ]
        )
        colors = m.color_at(pts)
        np.testing.assert_allclose(colors[0], [1, 1, 1])
        np.testing.assert_allclose(colors[1], [0, 0, 0])
        np.testing.assert_allclose(colors[2], [1, 1, 1])

    def test_plain_color_broadcasts(self):
        m = Material(color=(0.2, 0.4, 0.6))
        pts = np.zeros((5, 3))
        colors = m.color_at(pts)
        assert colors.shape == (5, 3)
        np.testing.assert_allclose(colors, np.tile([0.2, 0.4, 0.6], (5, 1)))

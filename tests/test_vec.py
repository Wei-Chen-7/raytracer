"""Hand-computed checks for the vector utilities."""

import numpy as np
import pytest

from raytracer.vec import dot, length, normalize, reflect, refract, schlick, vec3

SQRT2 = np.sqrt(2.0)


def test_vec3_builds_float64():
    v = vec3(1, 2, 3)
    assert v.dtype == np.float64
    assert v.shape == (3,)
    np.testing.assert_array_equal(v, [1.0, 2.0, 3.0])


def test_dot_hand_computed():
    # (1,2,3) . (4,-5,6) = 4 - 10 + 18 = 12
    assert dot(vec3(1, 2, 3), vec3(4, -5, 6)) == pytest.approx(12.0)


def test_dot_broadcasts_over_batches():
    a = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    b = np.array([[1.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    out = dot(a, b)
    assert out.shape == (2, 1)
    np.testing.assert_allclose(out[:, 0], [1.0, 6.0])


def test_normalize_hand_computed():
    # |(3,4,0)| = 5
    np.testing.assert_allclose(normalize(vec3(3, 4, 0)), [0.6, 0.8, 0.0])


def test_normalize_batch_gives_unit_lengths():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(100, 3))
    np.testing.assert_allclose(length(normalize(v))[:, 0], 1.0, atol=1e-12)


def test_normalize_zero_vector_does_not_nan():
    out = normalize(np.zeros(3))
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out, np.zeros(3))


def test_reflect_45_degrees_off_ground():
    # A ray sliding down at 45 degrees onto the ground plane (normal +y)
    # bounces up at 45 degrees: (1,-1,0)/sqrt2 -> (1,1,0)/sqrt2.
    d = vec3(1, -1, 0) / SQRT2
    n = vec3(0, 1, 0)
    np.testing.assert_allclose(reflect(d, n), [1 / SQRT2, 1 / SQRT2, 0.0])


def test_reflect_normal_incidence_reverses():
    d = vec3(0, 0, -1)
    n = vec3(0, 0, 1)
    np.testing.assert_allclose(reflect(d, n), [0.0, 0.0, 1.0])


def test_reflect_preserves_unit_length_in_batch():
    rng = np.random.default_rng(1)
    d = normalize(rng.normal(size=(50, 3)))
    n = normalize(rng.normal(size=(50, 3)))
    np.testing.assert_allclose(length(reflect(d, n))[:, 0], 1.0, atol=1e-12)


def test_refract_normal_incidence_goes_straight_through():
    d = vec3(0, 0, -1)
    n = vec3(0, 0, 1)
    t, tir = refract(d, n, 1.0 / 1.5)
    assert not tir
    np.testing.assert_allclose(t, [0.0, 0.0, -1.0], atol=1e-12)


def test_refract_matches_snells_law_at_45_degrees():
    # Air (n=1) into glass (n=1.5) at 45 degrees incidence:
    # sin(theta_t) = sin(45) / 1.5, so theta_t ~ 28.126 degrees.
    d = vec3(1, -1, 0) / SQRT2
    n = vec3(0, 1, 0)
    t, tir = refract(d, n, 1.0 / 1.5)
    assert not tir
    sin_t = (1.0 / SQRT2) / 1.5
    expected = [sin_t, -np.sqrt(1.0 - sin_t**2), 0.0]
    np.testing.assert_allclose(t, expected, atol=1e-12)


def test_refract_total_internal_reflection():
    # Glass (n=1.5) into air at 45 degrees: critical angle is ~41.8 degrees,
    # so 45 degrees is beyond it and the ray cannot be transmitted.
    d = vec3(1, -1, 0) / SQRT2
    n = vec3(0, 1, 0)
    _, tir = refract(d, n, 1.5)
    assert tir


def test_refract_eta_one_is_identity():
    rng = np.random.default_rng(2)
    d = normalize(rng.normal(size=(20, 3)))
    # Normals opposing each direction.
    n = -d
    t, tir = refract(d, n, 1.0)
    assert not tir.any()
    np.testing.assert_allclose(t, d, atol=1e-12)


def test_schlick_at_normal_incidence_is_r0():
    # ((1 - 1.5) / (1 + 1.5))^2 = 0.04
    assert schlick(1.0, 1.0, 1.5) == pytest.approx(0.04)


def test_schlick_at_grazing_incidence_is_one():
    assert schlick(0.0, 1.0, 1.5) == pytest.approx(1.0)

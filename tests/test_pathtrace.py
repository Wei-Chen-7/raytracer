"""Statistical validation of the Monte Carlo path tracer.

These tests check the estimator against analytic results rather than
pixel-perfect images, since the output is stochastic.
"""

import numpy as np
import pytest

from raytracer import Camera, Material, Plane, Scene, Sphere, render_path


def test_furnace_sphere_returns_albedo_times_sky():
    # "Furnace test": a diffuse sphere alone under a uniform white sky.
    # A convex diffuse surface bounces every path straight back into the
    # sky, so each pixel covering the sphere must equal albedo * sky
    # radiance = 0.6 exactly.
    scene = Scene(
        objects=[Sphere((0, 0, -3), 1.0, Material(color=(0.6, 0.6, 0.6)))],
        background=(1.0, 1.0, 1.0),
    )
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=40)
    img = render_path(
        scene, cam, width=9, height=9, samples=16,
        max_bounces=3, rng=np.random.default_rng(1),
    )
    np.testing.assert_allclose(img[4, 4], [0.6, 0.6, 0.6], atol=1e-9)


def test_direct_light_matches_analytic_irradiance():
    # A spherical light (radius r, height h) directly above a diffuse
    # floor: the reflected radiance below it is
    #   albedo * L_e * (r / h)^2
    # (irradiance of a Lambertian cap is L_e * pi * sin^2(theta_max)).
    # With r=0.5, h=2, albedo=0.5, L_e=10: 0.5 * 10 * 0.0625 = 0.3125.
    floor = Plane((0, 0, 0), (0, 1, 0), Material(color=(0.5, 0.5, 0.5)))
    light = Sphere((0, 2, 0), 0.5, Material(emission=(10.0, 10.0, 10.0)))
    scene = Scene(objects=[floor, light], background=(0, 0, 0))
    cam = Camera(position=(0.8, 1.0, 0.8), look_at=(0, 0, 0), fov=30)
    img = render_path(
        scene, cam, width=5, height=5, samples=300,
        max_bounces=2, rng=np.random.default_rng(2),
    )
    assert img[2, 2, 0] == pytest.approx(0.3125, rel=0.05)


def test_soft_shadow_penumbra_is_between_lit_and_umbra():
    # A sphere between an area light and the floor produces a penumbra:
    # partially occluded points must land strictly between fully lit and
    # fully shadowed values.
    floor = Plane((0, 0, 0), (0, 1, 0), Material(color=(0.7, 0.7, 0.7)))
    blocker = Sphere((0, 1.0, 0), 0.4, Material(color=(0.5, 0.5, 0.5)))
    light = Sphere((0, 4, 0), 1.0, Material(emission=(8.0, 8.0, 8.0)))
    scene = Scene(objects=[floor, blocker, light], background=(0, 0, 0))
    cam = Camera(position=(0, 2.5, 4.0), look_at=(0, 0, 0), fov=45)
    img = render_path(
        scene, cam, width=41, height=31, samples=48,
        max_bounces=1, rng=np.random.default_rng(3),
    )
    # Sample brightness along the floor row that crosses the shadow center.
    row = img[15, :, 0]
    umbra = row[20]     # directly under the blocker
    penumbra = row[24]  # at the shadow's edge
    lit = row[12]       # outside the shadow
    assert umbra < 0.3 * lit
    assert umbra < penumbra < lit


def test_output_shape_and_finiteness():
    scene = Scene(
        objects=[
            Plane((0, 0, 0), (0, 1, 0), Material(color=(0.6, 0.6, 0.6))),
            Sphere((0, 0.8, -2), 0.8, Material(color=(0.8, 0.3, 0.3))),
            Sphere((1.2, 0.4, -1.5), 0.4, Material(reflectivity=0.9)),
            Sphere((-1.2, 0.5, -1.8), 0.5, Material(transparency=0.95)),
            Sphere((0, 5, 0), 1.5, Material(emission=(5, 5, 5))),
        ],
        background=(0.1, 0.1, 0.15),
    )
    cam = Camera(position=(0, 1.2, 2), look_at=(0, 0.5, -2), fov=50)
    img = render_path(
        scene, cam, width=24, height=16, samples=8,
        max_bounces=4, rng=np.random.default_rng(4),
    )
    assert img.shape == (16, 24, 3)
    assert np.all(np.isfinite(img))
    assert img.min() >= 0.0


def test_empty_scene_returns_background():
    scene = Scene(background=(0.2, 0.4, 0.6))
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=40)
    img = render_path(scene, cam, width=3, height=2, samples=2)
    np.testing.assert_allclose(img, np.tile([0.2, 0.4, 0.6], (2, 3, 1)))


def test_scalar_emission_means_gray_light():
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=20)
    images = [
        render_path(
            Scene(objects=[
                Sphere((0, 0, -3), 1.0, Material(emission=e)),
                Sphere((1, 0, -3), 0.5, Material()),
            ]),
            cam, width=4, height=4, samples=2,
        )
        for e in (2.0, (2.0, 2.0, 2.0))
    ]
    np.testing.assert_array_equal(images[0], images[1])


def test_progress_callback_reports_each_pass():
    scene = Scene(
        objects=[Sphere((0, 0, -3), 1.0, Material())], background=(0.5, 0.5, 0.5)
    )
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=40)
    passes = []
    render_path(
        scene, cam, width=4, height=4, samples=3,
        rng=np.random.default_rng(0),
        callback=lambda s, img: passes.append((s, img.shape)),
    )
    assert passes == [(0, (4, 4, 3)), (1, (4, 4, 3)), (2, (4, 4, 3))]

"""End-to-end tests for the Whitted renderer on tiny known scenes."""

import numpy as np
import pytest

from raytracer import Camera, Material, Plane, PointLight, Scene, Sphere, render, save_png
from raytracer.render import trace


def test_center_pixel_matches_hand_computed_shading():
    # Sphere dead ahead, light at the camera: at the center pixel the
    # normal, light, view, and halfway vectors all line up, so
    #   color = base * (ambient + diffuse) + specular
    #         = (0.8, 0.2, 0.1) * 0.8 + 0.2 = (0.84, 0.36, 0.28)
    mat = Material(
        color=(0.8, 0.2, 0.1), ambient=0.1, diffuse=0.7, specular=0.2, shininess=32
    )
    scene = Scene(
        objects=[Sphere((0, 0, -3), 1.0, mat)],
        lights=[PointLight(position=(0, 0, 0))],
        background=(0, 0, 0),
    )
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, -1), fov=60)
    img = render(scene, cam, width=31, height=31, samples=1, max_depth=1)
    np.testing.assert_allclose(img[15, 15], [0.84, 0.36, 0.28], atol=1e-9)


def test_render_shape_range_and_no_nans():
    scene = _mini_scene()
    cam = Camera(position=(0, 1.2, 2.5), look_at=(0, 0.6, -3), fov=55)
    img = render(scene, cam, width=40, height=30, samples=2, max_depth=3)
    assert img.shape == (30, 40, 3)
    assert np.all(np.isfinite(img))
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_render_is_deterministic_for_fixed_seed():
    scene = _mini_scene()
    cam = Camera(position=(0, 1.2, 2.5), look_at=(0, 0.6, -3), fov=55)
    img1 = render(scene, cam, 16, 12, samples=3, rng=np.random.default_rng(5))
    img2 = render(scene, cam, 16, 12, samples=3, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(img1, img2)


def test_point_in_shadow_is_darker_than_lit_point():
    # A sphere hangs above the origin; the light is straight overhead, so
    # the plane under the sphere sees only ambient light while a point off
    # to the side is fully lit.
    floor = Material(color=(1, 1, 1), ambient=0.1, diffuse=0.9, specular=0.0)
    scene = Scene(
        objects=[
            Plane((0, 0, 0), (0, 1, 0), floor),
            Sphere((0, 2, 0), 0.5, Material()),
        ],
        lights=[PointLight(position=(0, 10, 0))],
        background=(0, 0, 0),
    )
    origins = np.array([[2.0, 1.0, 0.0], [2.0, 1.0, 0.0]])
    to_shadowed = np.array([0, 0, 0.0]) - origins[0]
    to_lit = np.array([4, 0, 0.0]) - origins[1]
    dirs = np.stack([to_shadowed, to_lit])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    shadowed, lit = trace(scene, origins, dirs, depth=0)
    assert shadowed[0] == pytest.approx(0.1, abs=1e-6)  # ambient only
    assert lit[0] > 0.5
    assert shadowed[0] < 0.25 * lit[0]


def test_mirror_shows_reflected_sphere_color():
    # A perfect mirror floor under a self-lit red sphere: a ray bounced off
    # the mirror toward the sphere must come back with the sphere's color.
    mirror = Material(
        color=(1, 1, 1), ambient=0, diffuse=0, specular=0, reflectivity=1.0
    )
    red = Material(color=(0.8, 0.1, 0.1), ambient=1.0, diffuse=0, specular=0)
    scene = Scene(
        objects=[
            Plane((0, 0, 0), (0, 1, 0), mirror),
            Sphere((0, 2, -3), 1.0, red),
        ],
        lights=[],
        background=(0, 0, 0),
    )
    origins = np.array([[0.0, 2.0, 0.0]])
    dirs = np.array([[0.0, -0.8, -0.6]])  # aimed at the mirror at (0,0,-1.5)
    color = trace(scene, origins, dirs, depth=2)[0]
    np.testing.assert_allclose(color, [0.8, 0.1, 0.1], atol=1e-9)


def test_reflection_stops_at_max_depth():
    mirror = Material(ambient=0, diffuse=0, specular=0, reflectivity=1.0)
    scene = Scene(
        objects=[Plane((0, 0, 0), (0, 1, 0), mirror)],
        lights=[],
        background=(0.3, 0.3, 0.3),
    )
    origins = np.array([[0.0, 1.0, 0.0]])
    dirs = np.array([[0.0, -1.0, 0.0]])
    # With no bounces left the mirror can only return its (black) local shading.
    color = trace(scene, origins, dirs, depth=0)[0]
    np.testing.assert_allclose(color, [0, 0, 0], atol=1e-12)
    # With a bounce, the ray reflects up into the gray sky.
    color = trace(scene, origins, dirs, depth=1)[0]
    np.testing.assert_allclose(color, [0.3, 0.3, 0.3], atol=1e-9)


def test_glass_sphere_at_normal_incidence_passes_background_through():
    # Straight through the middle of a glass sphere both refractions are at
    # normal incidence, so the ray exits undeviated and the Fresnel split
    # sums back to (almost) the full background color.
    glass = Material(
        color=(1, 1, 1), ambient=0, diffuse=0, specular=0,
        transparency=1.0, refractive_index=1.5,
    )
    bg = np.array([0.2, 0.4, 0.6])
    scene = Scene(objects=[Sphere((0, 0, -3), 1.0, glass)], lights=[], background=bg)
    origins = np.array([[0.0, 0.0, 0.0]])
    dirs = np.array([[0.0, 0.0, -1.0]])
    color = trace(scene, origins, dirs, depth=4)[0]
    np.testing.assert_allclose(color, bg, atol=0.01)


def test_save_png_writes_file(tmp_path):
    img = np.zeros((8, 12, 3))
    img[..., 0] = 1.0
    path = tmp_path / "figs" / "out.png"
    save_png(img, str(path))
    from PIL import Image

    with Image.open(path) as saved:
        assert saved.size == (12, 8)
        assert saved.getpixel((0, 0)) == (255, 0, 0)


def _mini_scene() -> Scene:
    """A small scene exercising matte, mirror, and glass at once."""
    return Scene(
        objects=[
            Plane((0, 0, 0), (0, 1, 0), Material(color=(0.9, 0.9, 0.9), checker=(0.2, 0.2, 0.2))),
            Sphere((-0.8, 0.6, -3), 0.6, Material(color=(0.9, 0.2, 0.2))),
            Sphere((0.8, 0.6, -3.5), 0.6, Material(color=(0.9, 0.9, 0.9), reflectivity=0.8)),
            Sphere((0, 0.5, -2.2), 0.5, Material(transparency=0.9, diffuse=0.1)),
        ],
        lights=[PointLight(position=(4, 6, 2), intensity=0.9)],
        background=(0.5, 0.7, 0.9),
        horizon=(0.9, 0.9, 0.95),
    )

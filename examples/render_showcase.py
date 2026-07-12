"""Render the showcase scene: colored spheres on a checkerboard floor.

Run from the repository root:

    python examples/render_showcase.py

Writes figures/render.png. Takes a few seconds on a laptop.
"""

import os
import time

from raytracer import Camera, Material, Plane, PointLight, Scene, Sphere, render, save_png

FIGURES = os.path.join(os.path.dirname(__file__), "..", "figures")


def build_scene() -> Scene:
    floor = Plane(
        (0, 0, 0),
        (0, 1, 0),
        Material(
            color=(0.93, 0.91, 0.85),
            checker=(0.25, 0.28, 0.32),
            checker_scale=1.1,
            ambient=0.04,
            diffuse=0.95,
            specular=0.1,
            shininess=16,
            reflectivity=0.08,
        ),
    )
    red = Sphere(
        (-2.1, 1.0, -6.0),
        1.0,
        Material(color=(0.85, 0.22, 0.18), diffuse=0.85, specular=0.35, shininess=48),
    )
    mirror = Sphere(
        (0.6, 1.0, -7.2),
        1.0,
        Material(
            color=(0.95, 0.96, 0.97),
            ambient=0.02,
            diffuse=0.08,
            specular=0.6,
            shininess=256,
            reflectivity=0.85,
        ),
    )
    blue = Sphere(
        (2.6, 0.7, -5.2),
        0.7,
        Material(color=(0.2, 0.35, 0.85), diffuse=0.85, specular=0.4, shininess=64),
    )
    gold = Sphere(
        (-0.6, 0.4, -4.4),
        0.4,
        Material(
            color=(0.95, 0.72, 0.3),
            diffuse=0.5,
            specular=0.5,
            shininess=96,
            reflectivity=0.35,
        ),
    )
    return Scene(
        objects=[floor, red, mirror, blue, gold],
        lights=[
            PointLight(position=(4, 7, -1), intensity=1.0),
            PointLight(position=(-7, 4, -2), color=(0.9, 0.95, 1.0), intensity=0.2),
        ],
        background=(0.35, 0.55, 0.85),
        horizon=(0.85, 0.9, 0.98),
    )


def main() -> None:
    scene = build_scene()
    camera = Camera(position=(0, 1.7, 1.0), look_at=(0, 0.8, -6), fov=52)
    start = time.perf_counter()
    image = render(scene, camera, width=900, height=560, samples=4, max_depth=4)
    elapsed = time.perf_counter() - start
    out = os.path.join(FIGURES, "render.png")
    save_png(image, out)
    print(f"Rendered {image.shape[1]}x{image.shape[0]} in {elapsed:.1f}s -> {out}")


if __name__ == "__main__":
    main()

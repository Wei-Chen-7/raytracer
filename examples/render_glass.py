"""Render the glass-and-metal scene: refraction, Fresnel, and reflection.

Run from the repository root:

    python examples/render_glass.py

Writes figures/glass.png.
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
            color=(0.9, 0.88, 0.84),
            checker=(0.32, 0.3, 0.3),
            checker_scale=1.0,
            ambient=0.05,
            diffuse=0.95,
            specular=0.05,
            shininess=8,
        ),
    )
    glass = Sphere(
        (-0.9, 1.0, -4.2),
        1.0,
        Material(
            color=(0.98, 0.99, 0.99),
            ambient=0.0,
            diffuse=0.02,
            specular=0.5,
            shininess=300,
            transparency=0.95,
            refractive_index=1.5,
        ),
    )
    steel = Sphere(
        (1.6, 1.0, -6.0),
        1.0,
        Material(
            color=(0.9, 0.92, 0.95),
            ambient=0.02,
            diffuse=0.1,
            specular=0.5,
            shininess=200,
            reflectivity=0.8,
        ),
    )
    # Colored backdrop spheres, seen refracted through the glass and
    # reflected in the steel.
    orange = Sphere(
        (-2.9, 0.6, -7.0),
        0.6,
        Material(color=(0.95, 0.45, 0.15), diffuse=0.85, specular=0.3, shininess=32),
    )
    teal = Sphere(
        (0.4, 0.45, -7.5),
        0.45,
        Material(color=(0.15, 0.65, 0.6), diffuse=0.85, specular=0.3, shininess=32),
    )
    return Scene(
        objects=[floor, glass, steel, orange, teal],
        lights=[
            PointLight(position=(3, 6, 0), intensity=0.95),
            PointLight(position=(-6, 5, -3), color=(0.95, 0.95, 1.0), intensity=0.25),
        ],
        background=(0.4, 0.6, 0.85),
        horizon=(0.88, 0.92, 0.98),
    )


def main() -> None:
    scene = build_scene()
    camera = Camera(position=(0, 1.4, 0.8), look_at=(0, 0.9, -5), fov=50)
    start = time.perf_counter()
    image = render(scene, camera, width=900, height=560, samples=4, max_depth=6)
    elapsed = time.perf_counter() - start
    out = os.path.join(FIGURES, "glass.png")
    save_png(image, out)
    print(f"Rendered {image.shape[1]}x{image.shape[0]} in {elapsed:.1f}s -> {out}")


if __name__ == "__main__":
    main()

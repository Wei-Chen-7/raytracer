"""Render the path-traced scene: soft shadows and color bleeding.

Run from the repository root:

    python examples/render_pathtraced.py

Writes figures/pathtraced.png.  Progressive: prints a line per 32 passes.

Unlike the Whitted examples this one takes on the order of ten minutes at
full settings (256 paths per pixel, 4 bounces); lower ``samples`` or the
resolution in main() for a quick preview.
"""

import os
import time

import numpy as np

from raytracer import Camera, Material, Plane, Scene, Sphere, render_path, save_png

FIGURES = os.path.join(os.path.dirname(__file__), "..", "figures")


def build_scene() -> Scene:
    floor = Plane((0, 0, 0), (0, 1, 0), Material(color=(0.75, 0.75, 0.75)))
    back = Plane((0, 0, -9), (0, 0, 1), Material(color=(0.75, 0.75, 0.75)))
    red_wall = Plane((-4, 0, 0), (1, 0, 0), Material(color=(0.75, 0.2, 0.2)))
    green_wall = Plane((4, 0, 0), (-1, 0, 0), Material(color=(0.2, 0.75, 0.2)))

    matte = Sphere((-1.5, 1.0, -6.0), 1.0, Material(color=(0.85, 0.85, 0.85)))
    mirror = Sphere(
        (1.6, 0.8, -5.0), 0.8,
        Material(color=(0.95, 0.95, 0.95), reflectivity=0.95),
    )
    glass = Sphere(
        (0.1, 0.55, -4.0), 0.55,
        Material(color=(0.98, 0.98, 0.98), transparency=0.98, refractive_index=1.5),
    )
    lamp = Sphere((0, 6.0, -5.0), 1.6, Material(emission=(14.0, 13.5, 12.5)))

    return Scene(
        objects=[floor, back, red_wall, green_wall, matte, mirror, glass, lamp],
        background=(0.05, 0.06, 0.08),
    )


def main() -> None:
    scene = build_scene()
    camera = Camera(position=(0, 1.8, 1.5), look_at=(0, 0.9, -5), fov=55)
    samples = 256
    start = time.perf_counter()

    def progress(i: int, running: np.ndarray) -> None:
        if (i + 1) % 32 == 0:
            print(f"  pass {i + 1:3d}/{samples}  ({time.perf_counter() - start:.1f}s)")

    image = render_path(
        scene, camera, width=720, height=450, samples=samples,
        max_bounces=4, rng=np.random.default_rng(7), callback=progress,
    )
    elapsed = time.perf_counter() - start
    out = os.path.join(FIGURES, "pathtraced.png")
    save_png(image, out, gamma=2.2)
    print(f"Rendered {image.shape[1]}x{image.shape[0]} @ {samples} spp in {elapsed:.1f}s -> {out}")


if __name__ == "__main__":
    main()

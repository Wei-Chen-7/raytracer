"""A small CPU ray tracer, vectorized with NumPy.

Implements a Whitted-style recursive ray tracer: Lambertian diffuse +
Blinn-Phong specular shading, hard shadows via shadow rays, and recursive
mirror reflection and refraction with a Schlick Fresnel term.
"""

from .camera import Camera
from .geometry import Plane, Sphere
from .image_io import save_png
from .lights import PointLight
from .materials import Material
from .pathtrace import render_path
from .render import render, trace
from .scene import Scene

__version__ = "0.1.0"

__all__ = [
    "Camera",
    "Material",
    "Plane",
    "PointLight",
    "Scene",
    "Sphere",
    "render",
    "render_path",
    "save_png",
    "trace",
]

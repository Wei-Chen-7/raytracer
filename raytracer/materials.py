"""Surface materials.

A single :class:`Material` covers every surface type the renderers know
about; the mix of coefficients decides how it behaves:

* matte:  ``diffuse`` high, everything else low
* metal/mirror: ``reflectivity`` > 0
* glass: ``transparency`` > 0 with a ``refractive_index``
* light source (path tracer only): nonzero ``emission``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Material:
    color: tuple = (1.0, 1.0, 1.0)
    #: Blinn-Phong coefficients.
    ambient: float = 0.05
    diffuse: float = 0.8
    specular: float = 0.3
    shininess: float = 64.0
    #: 0 = matte, 1 = perfect mirror.  Reflected light is tinted by ``color``.
    reflectivity: float = 0.0
    #: 0 = opaque, 1 = clear glass.  Split between reflection and refraction
    #: by the Fresnel term.
    transparency: float = 0.0
    refractive_index: float = 1.5
    #: Radiance emitted by the surface; only the path tracer uses this,
    #: and only spheres act as light sources for other surfaces.
    emission: tuple = (0.0, 0.0, 0.0)
    #: Optional second color for a checkerboard pattern in the x-z plane.
    checker: tuple | None = None
    checker_scale: float = 1.0

    def color_at(self, points: np.ndarray) -> np.ndarray:
        """Surface color at each point, shape ``(N, 3)``."""
        base = np.asarray(self.color, dtype=np.float64)
        if self.checker is None:
            return np.broadcast_to(base, points.shape).copy()
        other = np.asarray(self.checker, dtype=np.float64)
        cell = np.floor(points[..., 0] / self.checker_scale) + np.floor(
            points[..., 2] / self.checker_scale
        )
        odd = (cell % 2).astype(bool)
        return np.where(odd[..., None], other, base)

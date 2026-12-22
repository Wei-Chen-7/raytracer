"""Ray-intersectable primitives.

Each primitive exposes the same two-method interface:

``intersect(origins, dirs)``
    Given ray origins and unit directions of shape ``(N, 3)``, return the
    distance ``t`` to the nearest hit as a ``(N,)`` array, with ``np.inf``
    where the ray misses.  Hits closer than ``HIT_EPS`` are ignored so a
    ray never "hits" the surface it just left.

``normal_at(points)``
    Outward geometric unit normals at surface points, shape ``(N, 3)``.
"""

from __future__ import annotations

import numpy as np

from .materials import Material
from .vec import normalize

# Minimum hit distance: intersections closer than this are treated as the
# ray hitting its own starting surface and discarded.
HIT_EPS = 1e-6

# Large batches are intersected this many rays at a time so the temporaries
# stay in CPU cache.  The math is purely per-ray, so results don't change.
BLOCK_SIZE = 8192


class Sphere:
    """A sphere defined by center and radius."""

    def __init__(self, center, radius: float, material: Material):
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = float(radius)
        self.material = material

    def intersect(self, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        n = len(origins)
        if n <= BLOCK_SIZE or origins.shape != dirs.shape:
            return self._intersect_block(origins, dirs)
        t = np.empty(origins.shape[:-1])
        for start in range(0, n, BLOCK_SIZE):
            block = slice(start, start + BLOCK_SIZE)
            t[block] = self._intersect_block(origins[block], dirs[block])
        return t

    def _intersect_block(self, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        # |o + t d - c|^2 = r^2 with unit d reduces to t^2 + 2 b t + c = 0
        # where b = (o - c) . d and c = |o - c|^2 - r^2.
        oc = origins - self.center
        b = np.sum(oc * dirs, axis=-1)
        c = np.sum(oc * oc, axis=-1) - self.radius * self.radius
        disc = b * b - c
        hit = disc >= 0.0
        sq = np.sqrt(np.where(hit, disc, 0.0))
        t_near = -b - sq
        t_far = -b + sq
        # Prefer the near root; fall back to the far one when the origin is
        # inside the sphere (near root behind the ray).
        t = np.where(t_near > HIT_EPS, t_near, t_far)
        return np.where(hit & (t > HIT_EPS), t, np.inf)

    def normal_at(self, points: np.ndarray) -> np.ndarray:
        return (points - self.center) / self.radius


class Plane:
    """An infinite plane through ``point`` with the given normal."""

    def __init__(self, point, normal, material: Material):
        self.point = np.asarray(point, dtype=np.float64)
        self.normal = normalize(np.asarray(normal, dtype=np.float64))
        self.material = material

    def intersect(self, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        denom = dirs @ self.normal
        # Rays parallel to the plane never hit; give them a NaN that the
        # final isfinite check turns into a miss.
        safe = np.where(np.abs(denom) < 1e-12, np.nan, denom)
        t = ((self.point - origins) @ self.normal) / safe
        return np.where(np.isfinite(t) & (t > HIT_EPS), t, np.inf)

    def normal_at(self, points: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.normal, points.shape)

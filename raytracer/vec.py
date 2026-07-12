"""Vector helpers for arrays of 3D vectors.

Everything in the ray tracer is stored as NumPy arrays whose last axis has
length 3: a single point is shape ``(3,)``, a batch of N directions is
``(N, 3)``.  All helpers broadcast over the leading axes, which is what lets
the renderer process every pixel of an image in a handful of array
operations instead of a Python loop.
"""

from __future__ import annotations

import numpy as np


def vec3(x: float, y: float, z: float) -> np.ndarray:
    """Build a single float64 3-vector."""
    return np.array([x, y, z], dtype=np.float64)


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dot product over the last axis, kept as a size-1 axis for broadcasting."""
    return np.sum(a * b, axis=-1, keepdims=True)


def length(v: np.ndarray) -> np.ndarray:
    """Euclidean length over the last axis, kept as a size-1 axis."""
    return np.linalg.norm(v, axis=-1, keepdims=True)


def normalize(v: np.ndarray) -> np.ndarray:
    """Scale vectors to unit length; zero vectors are returned unchanged."""
    n = length(v)
    return v / np.where(n == 0.0, 1.0, n)


def reflect(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Mirror-reflect incident directions ``d`` about unit normals ``n``.

    Implements ``r = d - 2 (d . n) n``.  If ``d`` is unit length, so is the
    result.
    """
    return d - 2.0 * dot(d, n) * n


def refract(d: np.ndarray, n: np.ndarray, eta) -> tuple[np.ndarray, np.ndarray]:
    """Refract unit directions ``d`` through a surface via Snell's law.

    ``n`` are unit normals pointing *against* ``d`` (toward the incoming
    side) and ``eta`` is the ratio ``n1 / n2`` of refractive indices
    (scalar or per-ray).

    Returns ``(t, tir)``: transmitted unit directions and a boolean mask of
    rays that undergo total internal reflection.  Entries of ``t`` where
    ``tir`` is set are meaningless and must not be used.
    """
    eta = np.asarray(eta, dtype=np.float64)
    if eta.ndim and eta.shape[-1] != 1:
        eta = eta[..., None]
    cos_i = -dot(d, n)
    sin2_t = eta * eta * (1.0 - cos_i * cos_i)
    tir = np.squeeze(sin2_t > 1.0, axis=-1)
    cos_t = np.sqrt(np.clip(1.0 - sin2_t, 0.0, None))
    t = eta * d + (eta * cos_i - cos_t) * n
    return normalize(t), tir


def schlick(cos: np.ndarray, n1, n2) -> np.ndarray:
    """Schlick's approximation to the Fresnel reflectance.

    ``cos`` is the cosine of the angle on the side of the denser medium
    (use the incident angle when entering, the transmitted angle when
    leaving), ``n1``/``n2`` the refractive indices on either side.
    """
    r0 = ((n1 - n2) / (n1 + n2)) ** 2
    return r0 + (1.0 - r0) * (1.0 - cos) ** 5

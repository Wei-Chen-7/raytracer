"""Pinhole camera that generates primary rays for every pixel at once."""

from __future__ import annotations

import numpy as np

from .vec import normalize


class Camera:
    """A pinhole camera.

    ``fov`` is the vertical field of view in degrees; the horizontal extent
    follows from the image aspect ratio.
    """

    def __init__(self, position, look_at, up=(0.0, 1.0, 0.0), fov: float = 60.0):
        self.position = np.asarray(position, dtype=np.float64)
        self.fov = float(fov)
        forward = normalize(np.asarray(look_at, dtype=np.float64) - self.position)
        right = normalize(np.cross(forward, np.asarray(up, dtype=np.float64)))
        self.forward = forward
        self.right = right
        self.up = np.cross(right, forward)

    def rays(
        self,
        width: int,
        height: int,
        samples: int = 1,
        rng: np.random.Generator | None = None,
        jitter: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate primary rays through every pixel.

        Returns ``(origins, dirs)`` of shape ``(samples, height, width, 3)``
        with unit directions.  With ``jitter`` (the default whenever
        ``samples > 1``) each sample is offset uniformly within its pixel
        for anti-aliasing; otherwise rays pass through pixel centers, which
        keeps single-sample renders deterministic for tests.
        """
        if jitter is None:
            jitter = samples > 1
        if jitter and rng is None:
            rng = np.random.default_rng(0)

        half_h = np.tan(np.radians(self.fov) / 2.0)
        half_w = half_h * (width / height)

        px, py = np.meshgrid(
            np.arange(width, dtype=np.float64),
            np.arange(height, dtype=np.float64),
        )
        px = np.broadcast_to(px, (samples, height, width))
        py = np.broadcast_to(py, (samples, height, width))
        if jitter:
            ox = rng.random((samples, height, width))
            oy = rng.random((samples, height, width))
        else:
            ox = oy = 0.5

        # Map pixel coordinates to the image plane: x in [-1, 1] left to
        # right, y in [-1, 1] bottom to top (pixel row 0 is the top).
        x = ((px + ox) / width * 2.0 - 1.0) * half_w
        y = (1.0 - (py + oy) / height * 2.0) * half_h

        dirs = normalize(
            self.forward + x[..., None] * self.right + y[..., None] * self.up
        )
        origins = np.broadcast_to(self.position, dirs.shape)
        return origins, dirs

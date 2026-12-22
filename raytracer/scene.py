"""Scene container: objects, lights, and the background sky."""

from __future__ import annotations

import numpy as np


class Scene:
    """Everything the renderer needs to look up.

    ``background`` is the sky color for rays that miss all geometry.  If
    ``horizon`` is also given, the sky becomes a vertical gradient from
    ``horizon`` (looking straight down) to ``background`` (looking straight
    up), with an even mix of the two at eye level, which is cheap and makes reflections
    much more interesting than a constant color.
    """

    def __init__(self, objects=(), lights=(), background=(0.05, 0.07, 0.10), horizon=None):
        self.objects = list(objects)
        self.lights = list(lights)
        self.background = np.asarray(background, dtype=np.float64)
        self.horizon = None if horizon is None else np.asarray(horizon, dtype=np.float64)

    def background_at(self, dirs: np.ndarray) -> np.ndarray:
        """Sky radiance for unit directions, shape ``(N, 3)``."""
        if self.horizon is None:
            return np.broadcast_to(self.background, dirs.shape).copy()
        # Blend on the direction's elevation: -1 (down) .. +1 (up).
        t = np.clip((dirs[..., 1] + 1.0) * 0.5, 0.0, 1.0)[..., None]
        return (1.0 - t) * self.horizon + t * self.background

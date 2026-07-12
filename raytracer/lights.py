"""Light sources for the Whitted renderer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PointLight:
    """An infinitesimal light: full intensity, hard-edged shadows."""

    position: tuple
    color: tuple = (1.0, 1.0, 1.0)
    intensity: float = 1.0

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.color = np.asarray(self.color, dtype=np.float64)

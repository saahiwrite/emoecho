"""
emoecho.wave.state
~~~~~~~~~~~~~~~~~~
5-dimensional emotion state produced by the superposition engine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..nlp.lexicon import DIMENSIONS


@dataclass
class EmotionState:
    """
    The superposed 5D emotion vector at a single point in time.

    vector : np.ndarray shape (5,)
        [valence, dominance, novelty, social_orientation, temporal_focus]
        Values in [-1, +1].
    t : float
        Simulation time (seconds) when this state was computed.
    active_waves : int
        Number of waves still alive at this tick.
    """

    vector: np.ndarray
    t: float
    active_waves: int

    # ── Convenience accessors ─────────────────────────────────────────────────

    @property
    def valence(self)            -> float: return float(self.vector[0])
    @property
    def dominance(self)          -> float: return float(self.vector[1])
    @property
    def novelty(self)            -> float: return float(self.vector[2])
    @property
    def social_orientation(self) -> float: return float(self.vector[3])
    @property
    def temporal_focus(self)     -> float: return float(self.vector[4])

    # ── Serialisation ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "t": round(self.t, 3),
            "active_waves": self.active_waves,
            "vector": {dim: round(float(v), 4)
                       for dim, v in zip(DIMENSIONS, self.vector)},
        }

    def to_array(self) -> np.ndarray:
        return self.vector.copy()

    # ── Display ───────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        vals = ", ".join(
            f"{d[:3]}={v:+.2f}"
            for d, v in zip(DIMENSIONS, self.vector)
        )
        return f"EmotionState(t={self.t:.1f}s  [{vals}]  waves={self.active_waves})"

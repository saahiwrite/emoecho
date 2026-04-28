"""
emoecho.wave.wave
~~~~~~~~~~~~~~~~~
Damped sinusoidal wave model for a single emotion dimension.

Equation (Mallarapu & Bayat, 2026):
    E_d(t) = A_d · sin(ω_d · t + φ_d) · e^(−δ_d · t)

Parameters
----------
amplitude   A_d   : initial intensity, set from NLP score         ∈ [-1, +1]
frequency   ω_d   : angular frequency (rad/s), dimension-specific ∈ (0, ∞)
phase       φ_d   : onset phase offset (rad)                      ∈ [0, 2π)
decay       δ_d   : decay rate (1/s), dimension-specific          ∈ (0, ∞)
birth_time  t₀    : simulation time at injection (s)

The wave is considered "alive" while |envelope(t)| > DEAD_THRESHOLD.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field

# Waves are pruned once their envelope drops below this value
DEAD_THRESHOLD = 0.01

# Per-dimension defaults  [omega (rad/s), delta (1/s), default_phase]
# Tuned so that each dimension has characteristically different temporal dynamics.
DIMENSION_DEFAULTS: dict[str, dict[str, float]] = {
    "valence": {
        "omega": 0.80,   # ~0.13 Hz  — slow, broad emotional tone
        "delta": 0.15,   # decays over ~7 s
        "phase": 0.00,
    },
    "dominance": {
        "omega": 1.20,   # ~0.19 Hz  — medium, relates to effort/power
        "delta": 0.18,
        "phase": 0.20,
    },
    "novelty": {
        "omega": 2.50,   # ~0.40 Hz  — fast, surprise spikes quickly
        "delta": 0.45,   # decays over ~2 s (surprise fades fast)
        "phase": 0.10,
    },
    "social_orientation": {
        "omega": 0.60,   # ~0.10 Hz  — very slow, relational state is sticky
        "delta": 0.10,
        "phase": 0.00,
    },
    "temporal_focus": {
        "omega": 0.70,   # ~0.11 Hz  — slow, future/past framing persists
        "delta": 0.12,
        "phase": 0.05,
    },
}


@dataclass
class EmotionWave:
    """A single damped sinusoidal wave for one emotion dimension."""

    dimension: str
    amplitude: float          # A_d
    birth_time: float         # t₀ (simulation seconds)
    omega: float = 0.0        # ω_d
    delta: float = 0.0        # δ_d
    phase: float = 0.0        # φ_d
    wave_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def __post_init__(self) -> None:
        if self.omega == 0.0 or self.delta == 0.0:
            defaults = DIMENSION_DEFAULTS.get(self.dimension, {
                "omega": 1.0, "delta": 0.20, "phase": 0.0
            })
            if self.omega == 0.0:
                self.omega = defaults["omega"]
            if self.delta == 0.0:
                self.delta = defaults["delta"]
            if self.phase == 0.0:
                self.phase = defaults.get("phase", 0.0)

    # ── Core evaluation ──────────────────────────────────────────────────────

    def envelope(self, t: float) -> float:
        """Instantaneous envelope: A_d · e^(−δ_d · (t − t₀))"""
        dt = max(t - self.birth_time, 0.0)
        return self.amplitude * math.exp(-self.delta * dt)

    def sample(self, t: float) -> float:
        """Full wave value at absolute time *t*."""
        dt = max(t - self.birth_time, 0.0)
        env = self.amplitude * math.exp(-self.delta * dt)
        return env * math.sin(self.omega * dt + self.phase)

    def is_alive(self, t: float) -> bool:
        return abs(self.envelope(t)) > DEAD_THRESHOLD

    # ── Utilities ────────────────────────────────────────────────────────────

    def to_dict(self, t: float | None = None) -> dict:
        d = {
            "wave_id":   self.wave_id,
            "dimension": self.dimension,
            "amplitude": round(self.amplitude, 4),
            "omega":     round(self.omega, 4),
            "delta":     round(self.delta, 4),
            "phase":     round(self.phase, 4),
            "birth_time": round(self.birth_time, 3),
        }
        if t is not None:
            d["current_value"] = round(self.sample(t), 4)
            d["envelope"]      = round(self.envelope(t), 4)
            d["alive"]         = self.is_alive(t)
        return d

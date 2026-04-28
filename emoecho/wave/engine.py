"""
emoecho.wave.engine
~~~~~~~~~~~~~~~~~~~
Superposition engine — maintains a pool of active EmotionWaves and
computes the 5D state vector at each tick.

Superposition equation:
    E_d^total(t) = Σ_i  A_{d,i} · sin(ω_{d,i}·t + φ_{d,i}) · e^(−δ_{d,i}·t)

The engine:
    • Accepts utterances via inject(text, t)
    • Spawns one EmotionWave per dimension for each utterance
    • At each tick() call, sums all alive waves per dimension
    • Prunes dead waves to keep memory bounded
    • Soft-clamps the output to [-1, +1]

Reference:
    Mallarapu & Bayat (2026) — EmoEcho: Wave-Based Affective Simulation.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from ..nlp.lexicon import DIMENSIONS, N_DIMS
from ..nlp.scorer import score_utterance
from .wave import EmotionWave
from .state import EmotionState

# Maximum wave amplitude after soft-clamp (avoids joint-limit violations)
MAX_AMPLITUDE = 0.95


class WaveEngine:
    """
    Core superposition engine for EmoEcho.

    Parameters
    ----------
    tick_rate : float
        Nominal control rate in Hz (default 30).
    start_time : float | None
        Epoch offset; defaults to time.time() at construction.
    """

    def __init__(self, tick_rate: float = 30.0, start_time: float | None = None) -> None:
        self.tick_rate = tick_rate
        self._start: float = start_time if start_time is not None else time.time()
        # waves keyed by dimension name
        self._waves: dict[str, list[EmotionWave]] = defaultdict(list)
        self._tick_count: int = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def now(self) -> float:
        """Simulation time (seconds since engine start)."""
        return time.time() - self._start

    def inject(self, text: str, t: float | None = None) -> list[EmotionWave]:
        """
        Process *text* through the NLP pipeline and spawn waves.

        Parameters
        ----------
        text : str
            Natural language utterance.
        t : float | None
            Injection time; defaults to now().

        Returns
        -------
        list[EmotionWave]
            One wave per dimension (5 total), regardless of lexicon coverage.
            Dimensions with zero score produce a near-zero amplitude wave that
            decays instantly.
        """
        t = t if t is not None else self.now()
        scores = score_utterance(text)   # shape (5,)
        spawned: list[EmotionWave] = []

        for i, dim in enumerate(DIMENSIONS):
            amplitude = float(np.clip(scores[i], -MAX_AMPLITUDE, MAX_AMPLITUDE))
            wave = EmotionWave(
                dimension=dim,
                amplitude=amplitude,
                birth_time=t,
            )
            self._waves[dim].append(wave)
            spawned.append(wave)

        return spawned

    def tick(self, t: float | None = None) -> EmotionState:
        """
        Compute the superposed 5D state at time *t*.

        Prunes waves whose envelope has fallen below DEAD_THRESHOLD.

        Returns
        -------
        EmotionState
        """
        t = t if t is not None else self.now()
        self._tick_count += 1
        vector = np.zeros(N_DIMS, dtype=float)
        active_count = 0

        for i, dim in enumerate(DIMENSIONS):
            alive: list[EmotionWave] = []
            dim_sum = 0.0
            for wave in self._waves[dim]:
                if wave.is_alive(t):
                    dim_sum += wave.sample(t)
                    alive.append(wave)
                    active_count += 1
            self._waves[dim] = alive
            vector[i] = dim_sum

        vector = np.clip(vector, -1.0, 1.0)
        return EmotionState(vector=vector, t=t, active_waves=active_count)

    def inject_and_tick(self, text: str) -> EmotionState:
        """Convenience: inject text then immediately tick."""
        t = self.now()
        self.inject(text, t=t)
        return self.tick(t=t)

    def reset(self) -> None:
        """Clear all active waves and reset tick counter."""
        self._waves.clear()
        self._tick_count = 0
        self._start = time.time()

    # ── Introspection ─────────────────────────────────────────────────────────

    def wave_count(self) -> int:
        return sum(len(ws) for ws in self._waves.values())

    def active_wave_count(self, t: float | None = None) -> int:
        t = t if t is not None else self.now()
        return sum(
            1 for ws in self._waves.values()
            for w in ws if w.is_alive(t)
        )

    def snapshot(self, t: float | None = None) -> dict:
        t = t if t is not None else self.now()
        return {
            dim: [w.to_dict(t) for w in waves]
            for dim, waves in self._waves.items()
        }

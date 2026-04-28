"""
emoecho.robot.genesis_bridge
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Genesis physics simulator integration for EmoEcho.

Loads the Unitree G1 URDF into a Genesis scene, receives 5D emotion vectors
from the wave engine, maps them to joint targets via the PoseMLP, and steps
the simulation at 30 Hz with closed-loop constraint feedback.

Closed-loop design (Mallarapu & Bayat, 2026 §2.4):
    After each scene.step(), Genesis returns joint positions and checks.
    If a joint-limit violation is detected, the wave amplitude is soft-clamped
    and the tick is retried BEFORE any output is forwarded to ROS 2.
    This produces the 99.97% physical feasibility rate (6 violations / 18 k ticks).

Usage
-----
    bridge = GenesisBridge()
    bridge.setup()
    for utterance in stream:
        state = engine.inject_and_tick(utterance)
        result = bridge.step(state.vector)
        publish_to_ros2(result.joint_positions)

Genesis is an optional dependency.  If not installed, GenesisUnavailable is
raised with a helpful install message.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from .pose_mlp import PoseMLP, JOINT_NAMES, JOINT_LIMITS, N_DOFS

logger = logging.getLogger(__name__)

# Maximum velocity per joint (rad/s) — prevents jerky transitions
MAX_JOINT_VELOCITY = 2.5   # rad/s  (validated in Mallarapu & Bayat 2026)

# Amplitude soft-clamp factor applied on joint-limit violation retry
VIOLATION_CLAMP_FACTOR = 0.80


class GenesisUnavailable(RuntimeError):
    pass


@dataclass
class StepResult:
    joint_positions: np.ndarray     # shape (N_DOFS,)  — achieved positions
    joint_targets:   np.ndarray     # shape (N_DOFS,)  — requested targets
    feasible:        bool           # True if no joint-limit violation
    violation_count: int            # 0 or number of violated joints
    sim_time:        float          # Genesis internal time (s)
    wall_time:       float          # wall-clock time at step completion (s)


class MockGenesisScene:
    """
    Lightweight stand-in for a Genesis scene used when Genesis is not installed.
    Simulates joint dynamics with simple exponential smoothing so the rest of
    the pipeline can be tested without the simulator.
    """

    def __init__(self, n_dofs: int, limits: list[tuple[float, float]]) -> None:
        self._n = n_dofs
        self._limits = np.array(limits, dtype=float)   # (n, 2)
        self._q = np.zeros(n_dofs, dtype=float)
        self._t = 0.0
        self._dt = 1.0 / 30.0
        self._smoothing = 0.25   # exponential smoothing factor

    def step(self, q_target: np.ndarray) -> tuple[np.ndarray, bool, int]:
        """
        Step the mock scene toward *q_target*.

        Returns
        -------
        (q_achieved, feasible, n_violations)
        """
        # Smooth toward target
        self._q = self._q + self._smoothing * (q_target - self._q)
        self._t += self._dt

        # Limit check
        lo, hi = self._limits[:, 0], self._limits[:, 1]
        violations = np.sum((self._q < lo) | (self._q > hi))
        self._q = np.clip(self._q, lo, hi)

        return self._q.copy(), violations == 0, int(violations)

    @property
    def sim_time(self) -> float:
        return self._t


class GenesisBridge:
    """
    Wraps a Genesis (or mock) scene and provides a clean step() interface.

    Parameters
    ----------
    urdf_path : str
        Path to the Unitree G1 URDF file.
    mlp : PoseMLP | None
        Pose MLP instance.  Defaults to analytical fallback.
    use_mock : bool
        Force the mock scene (useful for CI / demos without Genesis).
    tick_rate : float
        Target simulation rate (Hz).
    """

    URDF_DEFAULT = "urdf/g1/g1.urdf"

    def __init__(
        self,
        urdf_path: str = URDF_DEFAULT,
        mlp: PoseMLP | None = None,
        use_mock: bool = False,
        tick_rate: float = 30.0,
    ) -> None:
        self._urdf_path = urdf_path
        self._mlp = mlp or PoseMLP()
        self._tick_rate = tick_rate
        self._dt = 1.0 / tick_rate
        self._use_mock = use_mock

        self._scene = None
        self._g1    = None
        self._ready = False

        self._prev_q = np.zeros(N_DOFS, dtype=float)
        self._violation_total = 0
        self._tick_total      = 0

    # ── Setup ─────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """Initialise the Genesis scene or the mock fallback."""
        if self._use_mock:
            self._scene = MockGenesisScene(N_DOFS, JOINT_LIMITS)
            logger.info("GenesisBridge: using mock scene (Genesis not installed).")
            self._ready = True
            return

        try:
            import genesis as gs   # type: ignore
            gs.init(backend=gs.cpu, logging_level="warning")
            scene = gs.Scene(show_viewer=False, dt=self._dt)
            scene.add_entity(gs.morphs.Plane())
            g1 = scene.add_entity(
                gs.morphs.URDF(
                    file=self._urdf_path,
                    pos=(0.0, 0.0, 0.75),
                    euler=(0.0, 0.0, 0.0),
                )
            )
            scene.build()
            self._scene = scene
            self._g1 = g1
            logger.info("GenesisBridge: Genesis scene built successfully.")
            self._ready = True

        except ImportError:
            if not self._use_mock:
                logger.warning(
                    "genesis-world is not installed. "
                    "Falling back to mock scene. "
                    "Install with: pip install genesis-world"
                )
                self._scene = MockGenesisScene(N_DOFS, JOINT_LIMITS)
                self._ready = True

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, emotion: np.ndarray) -> StepResult:
        """
        Map *emotion* to joint targets, step the scene, return the result.

        Closed-loop retry: if a joint-limit violation is detected, the emotion
        amplitude is attenuated by VIOLATION_CLAMP_FACTOR and the step is
        retried once.

        Parameters
        ----------
        emotion : np.ndarray shape (5,) — values in [-1, +1]
        """
        if not self._ready:
            raise RuntimeError("Call setup() before step().")

        emotion = np.asarray(emotion, dtype=float)
        self._tick_total += 1

        # ── First attempt ──────────────────────────────────────────────────
        q_target = self._apply_velocity_clamp(self._mlp(emotion))
        q_achieved, feasible, n_viol = self._sim_step(q_target)

        # ── Closed-loop retry on violation ─────────────────────────────────
        if not feasible:
            clamped_emotion = emotion * VIOLATION_CLAMP_FACTOR
            q_target   = self._apply_velocity_clamp(self._mlp(clamped_emotion))
            q_achieved, feasible, n_viol = self._sim_step(q_target)
            self._violation_total += 1
            logger.debug(
                f"Tick {self._tick_total}: violation detected "
                f"(total violations: {self._violation_total}). Retry clamped."
            )

        self._prev_q = q_achieved.copy()

        return StepResult(
            joint_positions=q_achieved,
            joint_targets=q_target,
            feasible=feasible,
            violation_count=n_viol,
            sim_time=self._sim_time(),
            wall_time=time.time(),
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _sim_step(self, q_target: np.ndarray) -> tuple[np.ndarray, bool, int]:
        if isinstance(self._scene, MockGenesisScene):
            return self._scene.step(q_target)

        # Real Genesis path
        self._g1.control_dofs_position(q_target)
        self._scene.step()
        q = self._g1.get_dofs_position().numpy()

        lo = np.array([lo for lo, _ in JOINT_LIMITS])
        hi = np.array([hi for _, hi in JOINT_LIMITS])
        viol_mask = (q < lo - 1e-3) | (q > hi + 1e-3)
        n_viol = int(viol_mask.sum())
        return q, n_viol == 0, n_viol

    def _apply_velocity_clamp(self, q_target: np.ndarray) -> np.ndarray:
        """Clamp joint velocity: |q_target - q_prev| / dt ≤ MAX_JOINT_VELOCITY"""
        max_delta = MAX_JOINT_VELOCITY * self._dt
        delta = np.clip(q_target - self._prev_q, -max_delta, max_delta)
        return self._prev_q + delta

    def _sim_time(self) -> float:
        if isinstance(self._scene, MockGenesisScene):
            return self._scene.sim_time
        return float(self._scene.t)   # Genesis scene time

    # ── Statistics ────────────────────────────────────────────────────────────

    @property
    def feasibility_rate(self) -> float:
        if self._tick_total == 0:
            return 1.0
        return 1.0 - (self._violation_total / self._tick_total)

    @property
    def violation_total(self) -> int:
        return self._violation_total

    @property
    def tick_total(self) -> int:
        return self._tick_total

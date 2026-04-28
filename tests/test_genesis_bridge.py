"""
tests/test_genesis_bridge.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Tests for the pose MLP and Genesis bridge (mock scene).

Validates:
    - Analytical pose mapping produces in-limit joint angles
    - Dominance → spine extension relationship
    - Velocity clamping prevents large jumps
    - Physical feasibility rate ≥ 99% over 500 ticks (mock)
    - Bridge step returns correct result shape
"""

from __future__ import annotations

import numpy as np
import pytest

from emoecho.robot.pose_mlp import (
    PoseMLP, JOINT_NAMES, JOINT_LIMITS, N_DOFS, predict,
)
from emoecho.robot.genesis_bridge import GenesisBridge, MAX_JOINT_VELOCITY


# ── PoseMLP ───────────────────────────────────────────────────────────────────

class TestPoseMLP:
    def setup_method(self):
        self.mlp = PoseMLP()   # analytical fallback

    def test_output_shape(self):
        emotion = np.zeros(5)
        q = self.mlp(emotion)
        assert q.shape == (N_DOFS,), f"Expected ({N_DOFS},), got {q.shape}"

    def test_all_outputs_within_limits(self):
        for emotion in [
            np.zeros(5),
            np.ones(5),
            -np.ones(5),
            np.array([1, -1, 1, -1, 1], dtype=float),
            np.array([-1, 1, 0, 0, 0], dtype=float),
        ]:
            q = self.mlp(emotion)
            for i, (lo, hi) in enumerate(JOINT_LIMITS):
                assert lo <= q[i] <= hi, (
                    f"Joint {JOINT_NAMES[i]} = {q[i]:.3f} out of [{lo}, {hi}]"
                    f" for emotion {emotion}"
                )

    def test_high_dominance_extends_spine(self):
        """High dominance should produce positive spine_pitch (erect posture)."""
        high_dom = self.mlp(np.array([0.0,  0.9, 0.0, 0.0, 0.0]))
        low_dom  = self.mlp(np.array([0.0, -0.9, 0.0, 0.0, 0.0]))
        # spine_pitch is index 0
        assert high_dom[0] > low_dom[0], (
            f"High dominance spine ({high_dom[0]:.3f}) should exceed "
            f"low dominance spine ({low_dom[0]:.3f})"
        )

    def test_positive_valence_vs_negative_arm_gesture(self):
        """Positive valence should produce more open arm gesture than negative."""
        pos = self.mlp(np.array([ 0.9, 0.0, 0.0, 0.0, 0.0]))
        neg = self.mlp(np.array([-0.9, 0.0, 0.0, 0.0, 0.0]))
        # High valence → lower (more open) shoulder pitch (index 4 or 7)
        # At minimum we check elbow flexion (index 6): relaxed when positive
        assert pos[6] <= neg[6] + 0.1, (
            f"Positive valence elbow ({pos[6]:.3f}) should be ≤ negative ({neg[6]:.3f})"
        )

    def test_high_novelty_turns_head(self):
        """High novelty should produce larger neck_yaw than zero novelty."""
        high_nov = self.mlp(np.array([0.0, 0.0, 0.9, 0.0, 0.0]))
        zero_nov = self.mlp(np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
        # neck_yaw is index 3
        assert abs(high_nov[3]) > abs(zero_nov[3]), (
            f"High novelty neck_yaw ({high_nov[3]:.3f}) should be larger than "
            f"zero novelty ({zero_nov[3]:.3f})"
        )

    def test_module_level_predict(self):
        q = predict(np.zeros(5))
        assert q.shape == (N_DOFS,)

    def test_wrong_input_shape_raises(self):
        with pytest.raises(AssertionError):
            self.mlp(np.zeros(3))

    def test_joint_names_length(self):
        assert len(JOINT_NAMES) == N_DOFS

    def test_joint_limits_length(self):
        assert len(JOINT_LIMITS) == N_DOFS


# ── GenesisBridge (mock) ──────────────────────────────────────────────────────

class TestGenesisBridgeMock:
    def setup_method(self):
        self.bridge = GenesisBridge(use_mock=True)
        self.bridge.setup()

    def test_step_returns_result(self):
        result = self.bridge.step(np.zeros(5))
        assert result.joint_positions.shape == (N_DOFS,)
        assert isinstance(result.feasible, bool)
        assert result.violation_count >= 0

    def test_step_positions_within_limits(self):
        emotions = [
            np.array([ 0.9,  0.9,  0.5,  0.8,  0.5]),
            np.array([-0.9, -0.9,  0.0, -0.8, -0.5]),
            np.array([ 0.5, -0.5,  0.9,  0.0,  0.0]),
        ]
        for emotion in emotions:
            result = self.bridge.step(emotion)
            for i, (lo, hi) in enumerate(JOINT_LIMITS):
                q = result.joint_positions[i]
                assert lo - 0.01 <= q <= hi + 0.01, (
                    f"Joint {JOINT_NAMES[i]} = {q:.3f} out of [{lo:.2f}, {hi:.2f}] "
                    f"for emotion {emotion}"
                )

    def test_velocity_clamping_prevents_large_jumps(self):
        """Sequential steps should not jump by more than MAX_JOINT_VELOCITY / tick_rate."""
        max_delta = MAX_JOINT_VELOCITY / self.bridge._tick_rate

        prev_q = np.zeros(N_DOFS)
        for _ in range(20):
            emotion = np.random.uniform(-1, 1, size=5)
            result = self.bridge.step(emotion)
            delta = np.abs(result.joint_positions - prev_q)
            assert np.all(delta <= max_delta + 1e-3), (
                f"Joint delta {delta.max():.4f} exceeds max {max_delta:.4f}"
            )
            prev_q = result.joint_positions.copy()

    def test_feasibility_rate_over_500_ticks(self):
        """
        Mock scene feasibility rate should remain ≥ 99% over 500 ticks.
        (Reported 99.97% in Mallarapu 2026 with real Genesis.)
        """
        for _ in range(500):
            emotion = np.random.uniform(-1, 1, size=5)
            self.bridge.step(emotion)

        rate = self.bridge.feasibility_rate
        assert rate >= 0.99, (
            f"Feasibility rate {rate:.4f} is below 0.99 over 500 ticks"
        )

    def test_violation_stats_tracked(self):
        for _ in range(10):
            self.bridge.step(np.zeros(5))
        assert self.bridge.tick_total == 10

    def test_feasibility_rate_initialises_at_one(self):
        bridge = GenesisBridge(use_mock=True)
        bridge.setup()
        assert bridge.feasibility_rate == 1.0

    def test_step_before_setup_raises(self):
        bridge = GenesisBridge(use_mock=True)
        with pytest.raises(RuntimeError, match="setup"):
            bridge.step(np.zeros(5))

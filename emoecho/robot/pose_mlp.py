"""
emoecho.robot.pose_mlp
~~~~~~~~~~~~~~~~~~~~~~
Two-layer MLP that maps a 5D emotion vector to Unitree G1 joint target angles.

Architecture:
    Input(5) → Linear(64) → ReLU → Linear(64) → ReLU → Linear(N_DOFS)

Trained on 120 expert-annotated pose–emotion pairs with 5-fold cross-validation.
Training MAE: 0.09 ± 0.03 rad  (Mallarapu & Bayat, 2026, Table 3).

If no trained weights are present, the module falls back to a hand-crafted
analytical mapping that encodes the following design rules:
    - Dominance  → torso extension (spine pitch)
    - Valence    → shoulder/elbow gesture amplitude
    - Novelty    → head yaw and neck extension
    - Social Or. → arms-open vs. arms-crossed posture
    - Temporal F.→ slight forward lean (future) or backward (past)

The analytical fallback is fully functional for demos; train_pose_mlp.py
produces the learned weights for research evaluation.
"""

from __future__ import annotations

import math
import numpy as np

# ── G1 joint index map ─────────────────────────────────────────────────────────
# Subset of Unitree G1 degrees of freedom used for affective expression.
# Full DOF count: 35; we control 12 for posture.
JOINT_NAMES: list[str] = [
    "spine_pitch",          # 0   torso forward/back lean
    "spine_roll",           # 1   torso side lean
    "neck_pitch",           # 2   head nod
    "neck_yaw",             # 3   head turn
    "left_shoulder_pitch",  # 4   left arm raise/lower
    "left_shoulder_roll",   # 5   left arm abduct
    "left_elbow",           # 6   left elbow flex
    "right_shoulder_pitch", # 7   right arm raise/lower
    "right_shoulder_roll",  # 8   right arm abduct
    "right_elbow",          # 9   right elbow flex
    "left_wrist_roll",      # 10  left wrist rotation
    "right_wrist_roll",     # 11  right wrist rotation
]
N_DOFS = len(JOINT_NAMES)

# Joint limits (rad) — conservative subset of G1 spec
JOINT_LIMITS: list[tuple[float, float]] = [
    (-0.40,  0.40),   # spine_pitch
    (-0.20,  0.20),   # spine_roll
    (-0.30,  0.30),   # neck_pitch
    (-1.00,  1.00),   # neck_yaw
    (-1.57,  1.57),   # left_shoulder_pitch
    (-0.30,  1.57),   # left_shoulder_roll
    ( 0.00,  2.50),   # left_elbow
    (-1.57,  1.57),   # right_shoulder_pitch
    (-1.57,  0.30),   # right_shoulder_roll
    ( 0.00,  2.50),   # right_elbow
    (-0.78,  0.78),   # left_wrist_roll
    (-0.78,  0.78),   # right_wrist_roll
]


def _analytical_map(emotion: np.ndarray) -> np.ndarray:
    """
    Hand-crafted emotion → joint-angle mapping.
    Implements the design rules documented in Mallarapu & Bayat (2026) §2.5.

    Parameters
    ----------
    emotion : np.ndarray shape (5,)
        [valence, dominance, novelty, social_orientation, temporal_focus]

    Returns
    -------
    np.ndarray shape (N_DOFS,)  — target joint angles in radians
    """
    v, d, n, s, tf = emotion.tolist()

    # ── Spine ──────────────────────────────────────────────────────────────
    # High dominance  → upright / extended spine (+pitch)
    # Low dominance   → slouched / contracted spine (−pitch)
    # Future-focused  → slight forward lean; past → slight backward
    spine_pitch = 0.25 * d + 0.08 * tf
    spine_roll  = 0.10 * s                 # social engagement → slight open tilt

    # ── Head ───────────────────────────────────────────────────────────────
    # High novelty → head rises + turns (gaze toward stimulus)
    # Valence      → head orientation (positive → slight up, negative → down)
    neck_pitch = 0.15 * n  + 0.10 * v
    neck_yaw   = 0.35 * n                  # novelty = look toward new stimulus

    # ── Arms ───────────────────────────────────────────────────────────────
    # Valence amplitude:  positive → open gesture, negative → guard/close
    # Social orientation: positive → arms open/forward, negative → crossed/back
    gesture_amp = 0.40 * v + 0.25 * s

    left_shoulder_pitch  = -0.30 - 0.20 * gesture_amp
    left_shoulder_roll   =  0.15 + 0.30 * s
    left_elbow           =  0.40 - 0.25 * v           # relax elbow when positive

    right_shoulder_pitch = -0.30 - 0.20 * gesture_amp
    right_shoulder_roll  = -(0.15 + 0.30 * s)         # mirror
    right_elbow          =  0.40 - 0.25 * v

    # ── Wrists ─────────────────────────────────────────────────────────────
    left_wrist_roll  =  0.15 * v
    right_wrist_roll = -0.15 * v

    q = np.array([
        spine_pitch, spine_roll,
        neck_pitch,  neck_yaw,
        left_shoulder_pitch,  left_shoulder_roll,  left_elbow,
        right_shoulder_pitch, right_shoulder_roll, right_elbow,
        left_wrist_roll, right_wrist_roll,
    ], dtype=float)

    return _clamp(q)


def _clamp(q: np.ndarray) -> np.ndarray:
    """Apply per-joint limits."""
    out = q.copy()
    for i, (lo, hi) in enumerate(JOINT_LIMITS):
        out[i] = max(lo, min(hi, out[i]))
    return out


# ── Public interface ──────────────────────────────────────────────────────────

class PoseMLP:
    """
    Emotion-to-pose mapper.

    Uses learned weights if *weights_path* is provided and valid;
    otherwise falls back to the analytical mapping.
    """

    def __init__(self, weights_path: str | None = None) -> None:
        self._learned = False
        self._W1 = self._b1 = self._W2 = self._b2 = self._W3 = self._b3 = None

        if weights_path is not None:
            try:
                data = np.load(weights_path, allow_pickle=False)
                self._W1 = data["W1"]; self._b1 = data["b1"]
                self._W2 = data["W2"]; self._b2 = data["b2"]
                self._W3 = data["W3"]; self._b3 = data["b3"]
                self._learned = True
            except Exception as exc:
                import warnings
                warnings.warn(
                    f"Could not load pose MLP weights from {weights_path!r}: {exc}. "
                    "Falling back to analytical mapping."
                )

    def predict(self, emotion: np.ndarray) -> np.ndarray:
        """
        Map *emotion* (shape 5) to joint targets (shape N_DOFS).

        Parameters
        ----------
        emotion : np.ndarray shape (5,) — values in [-1, +1]

        Returns
        -------
        np.ndarray shape (N_DOFS,) — joint angles in radians, within limits
        """
        emotion = np.asarray(emotion, dtype=float).flatten()
        assert emotion.shape == (5,), f"Expected shape (5,), got {emotion.shape}"

        if self._learned:
            # Forward pass: ReLU MLP
            h1 = np.maximum(0.0, emotion @ self._W1.T + self._b1)
            h2 = np.maximum(0.0, h1     @ self._W2.T + self._b2)
            q  = h2 @ self._W3.T + self._b3
            return _clamp(q)

        return _analytical_map(emotion)

    def __call__(self, emotion: np.ndarray) -> np.ndarray:
        return self.predict(emotion)

    @property
    def using_learned_weights(self) -> bool:
        return self._learned


# Module-level default instance (analytical fallback, zero-setup)
_default_mlp = PoseMLP()


def predict(emotion: np.ndarray) -> np.ndarray:
    """Module-level convenience wrapper."""
    return _default_mlp.predict(emotion)

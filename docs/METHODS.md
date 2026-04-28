# EmoEcho — Methods & Design Notes

## Wave Equation

Each emotion dimension `d` is modelled as a damped sinusoidal waveform:

```
E_d(t) = A_d · sin(ω_d · t + φ_d) · e^(−δ_d · t)
```

| Parameter | Symbol | Description |
|-----------|--------|-------------|
| Amplitude | A_d | Intensity; set from NLP lexicon score ∈ [-1, +1] |
| Frequency | ω_d | Angular frequency (rad/s); dimension-specific constant |
| Phase | φ_d | Onset offset (rad) |
| Decay | δ_d | Decay rate (1/s); controls persistence |

For multiple concurrent inputs, waveforms combine via **linear superposition**:

```
E_d^total(t) = Σ_i  A_{d,i} · sin(ω_{d,i}·t + φ_{d,i}) · e^(−δ_{d,i}·t)
```

## 5D Emotion Space

| Dimension | Range | Inference signal |
|-----------|-------|-----------------|
| Valence | [-1, +1] | Sentiment lexicon |
| Dominance | [-1, +1] | Power/agency vocabulary |
| Novelty | [0, +1] | Surprise/curiosity markers |
| Social Orientation | [-1, +1] | Relational vocabulary |
| Temporal Focus | [-1, +1] | Tense and temporal markers |

**Arousal is deliberately excluded.** It correlates primarily with physiological signals (heart rate, vocal pitch) that are absent from text input. Including it would introduce a systematically noisy dimension (Buechel & Hahn 2017 report κ ≈ 0.38 for text-derived arousal).

## NLP Processing Pipeline

1. Tokenization and lowercasing
2. Contraction expansion (`can't` → `cannot`)
3. Negation window detection (3-token lookahead; inverts dimension sign)
4. Intensity modifier scaling (`very`/`extremely` × 1.5; `slightly` × 0.6)
5. Per-dimension score aggregation over matched lexicon terms
6. Clamp to [-1, +1]

## Genesis Integration

```python
import genesis as gs

gs.init(backend=gs.cpu)
scene = gs.Scene(show_viewer=False)
scene.add_entity(gs.morphs.Plane())
g1 = scene.add_entity(gs.morphs.URDF(file="urdf/g1/g1.urdf", pos=(0, 0, 0.75)))
scene.build()

def step_genesis(wave: np.ndarray):
    q_target = pose_mlp(wave)
    g1.control_dofs_position(q_target)
    scene.step()
    q = g1.get_dofs_position()
    ok = check_limits(q, g1.dofs_limit)
    return q, ok
```

**Closed-loop constraint feedback:** After each `scene.step()`, joint-limit flags are piped back. On violation, the wave amplitude is soft-clamped by 0.80× and the tick is retried before forwarding to ROS 2. This produces 99.97% physical feasibility over 18,000 ticks.

## Pose MLP

- Architecture: Input(5) → Linear(64) → ReLU → Linear(64) → ReLU → Linear(12)
- Training: 120 expert-annotated pose–emotion pairs, 5-fold cross-validation
- Training MAE: 0.09 ± 0.03 rad
- Analytical fallback available for demos (no weights required)

## Evaluation Results

| Metric | Value |
|--------|-------|
| Mean MAE (5D, 312 utterances) | **0.14** |
| Physical feasibility (Genesis, 18k ticks) | **99.97%** |
| Superposition coherence | **94%** |
| Negation accuracy | **87.8%** |
| End-to-end latency | **< 50 ms** |

### Baseline Comparison

| System | Mean MAE |
|--------|----------|
| **EmoEcho** | **0.14** |
| No-Superposition Ablation | 0.17 |
| BERT Regression (fair) | 0.26 |
| Static VAD | 0.21* |

*VAD over Valence/Dominance only.

## References

- Mallarapu, S. & Bayat, A. (2026). *EmoEcho: Wave-Based Affective Simulation for Humanoid Robots.* Northeastern University MS Project.
- Mohammad, S. & Turney, P. (2013). NRC Emotion Lexicon. *Computational Intelligence*, 29(3).
- Bradley, M. & Lang, P. (1999). ANEW. Technical Report C-1, University of Florida.
- Devlin, J. et al. (2019). BERT. *Proc. NAACL*.
- Buechel, S. & Hahn, U. (2017). EmoBank. *Proc. EACL*.
- Genesis Physics Simulator (2024). genesis-world.github.io.

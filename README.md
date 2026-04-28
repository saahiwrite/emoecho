# EmoEcho 🌊

**Wave-Based Affective Simulation for Humanoid Robots**

EmoEcho models emotion as continuously evolving sinusoidal waveforms across a 5-dimensional space. Natural language input is mapped through an NLP lexicon to per-dimension wave parameters; concurrent inputs combine via linear superposition, producing emergent affective states that drive full-body posture on the Unitree G1 humanoid in the Genesis physics simulator at 30 Hz.

> Saahithi Mallarapu · Northeastern University, Khoury College of Computer Sciences  
> Advisor: Akram Bayat

---

## Architecture

```
Text / Voice Input
        │
        ▼
  NLP Lexicon (647 terms)
  + Negation Detection
        │
        ▼
  Wave Synthesis Engine
  E_d(t) = A_d · sin(ω_d·t + φ_d) · e^(−δ_d·t)
        │
        ▼
  Superposition → 5D Emotion Vector
  [Valence, Dominance, Novelty, Social Orientation, Temporal Focus]
        │
        ▼
  FastAPI REST / WebSocket (30 Hz)
        │
        ▼
  Genesis Physics Simulator
  Unitree G1 · PD Joint Control · ROS 2
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/YOUR_USERNAME/emoecho.git
cd emoecho
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Run the demo (no Genesis required)

```bash
python -m demo.text_demo
```

This runs the full NLP → wave → superposition pipeline and prints live wave states to the terminal.

### 3. Interactive CLI demo

```bash
python -m demo.interactive
```

Type any sentence and watch the 5D wave state update in real time.

### 4. Start the API server

```bash
uvicorn emoecho.api.server:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

### 5. Run with Genesis simulator

```bash
# Requires: pip install genesis-world
python scripts/run_genesis.py --utterance "I'm nervous but curious"
```

### 6. Run full test suite

```bash
pytest tests/ -v
```

---

## Project Structure

```
emoecho/
├── emoecho/
│   ├── nlp/
│   │   ├── lexicon.py          # 647-term 5D lexicon
│   │   ├── processor.py        # Tokenization, negation, intensity scaling
│   │   └── scorer.py           # Utterance → 5D score
│   ├── wave/
│   │   ├── wave.py             # Damped sinusoidal wave model
│   │   ├── engine.py           # Superposition engine (30 Hz tick)
│   │   └── state.py            # 5D emotion state dataclass
│   ├── robot/
│   │   ├── pose_mlp.py         # Emotion→joint MLP
│   │   ├── genesis_bridge.py   # Genesis integration + PD control
│   │   └── ros2_publisher.py   # ROS 2 JointTrajectory publisher
│   └── api/
│       ├── server.py           # FastAPI app
│       └── schemas.py          # Pydantic models
├── tests/
│   ├── test_nlp.py
│   ├── test_wave.py
│   ├── test_superposition.py
│   ├── test_genesis_bridge.py
│   └── test_api.py
├── scripts/
│   ├── run_genesis.py          # Genesis end-to-end runner
│   └── train_pose_mlp.py       # MLP training script
├── demo/
│   ├── text_demo.py            # Non-interactive pipeline demo
│   └── interactive.py          # Live CLI demo
├── data/
│   ├── lexicon.json            # Full 647-term lexicon
│   ├── pose_pairs.json         # 120 pose-emotion training pairs
│   └── validation_set.json     # 312 annotated utterances
├── docs/
│   └── METHODS.md
├── frontend/                   # React voice interface
│   └── src/App.jsx
├── pyproject.toml
└── README.md
```

---

## Evaluation Results

| Metric | Value |
|--------|-------|
| Mean MAE (5D, 312 utterances) | **0.14** |
| Physical feasibility rate (Genesis, 18k ticks) | **99.97%** |
| Superposition coherence | **94%** |
| Negation accuracy | **87.8%** |
| End-to-end latency | **< 50 ms** |
| Simulation rate | **30 Hz** |

### Baseline Comparison (Mean MAE ↓)

| System | Mean MAE |
|--------|----------|
| **EmoEcho** | **0.14** |
| No-Superposition Ablation | 0.17 |
| BERT Regression (fair) | 0.26 |
| Static VAD | 0.21* |

*VAD over Valence/Dominance only.

---

## Citation

```bibtex
@mastersthesis{mallarapu2026emoecho,
  author  = {Mallarapu, Saahithi},
  title   = {EmoEcho: Wave-Based Affective Simulation for Humanoid Robots},
  school  = {Northeastern University},
  year    = {2026},
  advisor = {Bayat, Akram}
}
```

---

## License

MIT

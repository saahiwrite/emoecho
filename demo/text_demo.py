"""
demo/text_demo.py
~~~~~~~~~~~~~~~~~
Non-interactive pipeline demo for EmoEcho.

Runs a fixed sequence of utterances through the full pipeline and prints
a formatted report — useful for CI, screenshots, and proof-of-implementation.

Usage:
    python -m demo.text_demo
"""

from __future__ import annotations

import time

import numpy as np

from emoecho.wave.engine import WaveEngine
from emoecho.robot.genesis_bridge import GenesisBridge
from emoecho.robot.pose_mlp import JOINT_NAMES
from emoecho.nlp.lexicon import DIMENSIONS
from emoecho.nlp.scorer import score_utterance

# ── ANSI ──────────────────────────────────────────────────────────────────────
RESET = "\033[0m"; BOLD = "\033[1m"; DIM = "\033[2m"
RED = "\033[91m"; GREEN = "\033[92m"; YELLOW = "\033[93m"
BLUE = "\033[94m"; CYAN = "\033[96m"; GRAY = "\033[90m"


# ── Demonstration utterances ──────────────────────────────────────────────────
DEMO_SCRIPT = [
    # (utterance, pause_seconds, annotation)
    ("I feel nervous about the presentation tomorrow.",  0.3,
     "Mixed: negative valence, high temporal focus (future), low dominance"),
    ("But I'm also genuinely excited and curious.",      0.3,
     "Superposition: positive valence + high novelty layer on top"),
    ("I know I'm well-prepared. I feel confident.",      0.3,
     "Dominance rises; valence continues to recover"),
    ("Actually, I'm not happy with this outcome at all.", 0.3,
     "Negation test: 'not happy' → negative valence spike"),
    ("I'm relieved it's over. Looking forward to rest.", 0.3,
     "Relief + future temporal focus; social orientation neutral"),
]


def _fmt_val(v: float) -> str:
    s = f"{v:+.3f}"
    if v >  0.10: return GREEN  + s + RESET
    if v < -0.10: return RED    + s + RESET
    return GRAY + s + RESET


def _bar(v: float, w: int = 20) -> str:
    mid = w // 2
    pos = int(((v + 1.0) / 2.0) * w)
    out = []
    for i in range(w):
        if i == mid:
            out.append(GRAY + "│" + RESET)
        elif (v >= 0 and mid <= i < pos) or (v < 0 and pos <= i < mid):
            out.append(GREEN + "█" + RESET if v >= 0 else RED + "█" + RESET)
        else:
            out.append(GRAY + "·" + RESET)
    return "".join(out)


def _print_header():
    print()
    print(f"  {'─'*66}")
    print(f"  {BOLD}EmoEcho{RESET}  Wave-Based Affective Simulation for Humanoid Robots")
    print(f"  {DIM}Mallarapu & Bayat · Northeastern University · 2026{RESET}")
    print(f"  {DIM}Full pipeline demo: NLP → Wave Engine → Genesis (mock){RESET}")
    print(f"  {'─'*66}")
    print()


def _print_utterance_block(i: int, text: str, annotation: str,
                           state, result, t_elapsed: float):
    print(f"  {BOLD}[{i}]{RESET}  \"{CYAN}{text}{RESET}\"")
    print(f"       {DIM}{annotation}{RESET}")
    print()

    # 5D state
    for j, dim in enumerate(DIMENSIONS):
        v = float(state.vector[j])
        label = dim.replace("_", " ").title()
        print(f"       {label:<22}  {_bar(v)}  {_fmt_val(v)}")
    print()

    # Selected joint targets
    print(f"       {DIM}Joint targets (selected){RESET}")
    key_joints = {
        "spine_pitch":          "Torso lean  ",
        "neck_yaw":             "Head turn   ",
        "left_shoulder_pitch":  "L arm raise ",
        "left_elbow":           "L elbow flex",
    }
    for jname, label in key_joints.items():
        idx = JOINT_NAMES.index(jname)
        v = result.joint_positions[idx]
        print(f"         {YELLOW}{label}{RESET}  {_fmt_val(v)} rad")

    print()
    print(f"       {DIM}Active waves: {state.active_waves}  "
          f"Feasible: {result.feasible}  "
          f"t = {state.t:.2f}s  "
          f"latency ≈ {t_elapsed*1000:.1f} ms{RESET}")
    print()
    print(f"  {'─'*66}")
    print()


def _print_summary(bridge: GenesisBridge, engine: WaveEngine):
    print(f"  {BOLD}Summary{RESET}")
    print()
    print(f"    Total ticks        {CYAN}{bridge.tick_total}{RESET}")
    print(f"    Violations         {RED if bridge.violation_total else GREEN}"
          f"{bridge.violation_total}{RESET}")
    print(f"    Feasibility rate   {GREEN}{bridge.feasibility_rate:.4f}{RESET}")
    final = engine.tick()
    print(f"    Final wave count   {CYAN}{final.active_waves}{RESET}")
    print()
    print(f"    {BOLD}Final 5D state{RESET}")
    for j, dim in enumerate(DIMENSIONS):
        label = dim.replace("_", " ").title()
        v = float(final.vector[j])
        print(f"      {label:<22}  {_bar(v)}  {_fmt_val(v)}")
    print()


def main():
    _print_header()

    engine = WaveEngine()
    bridge = GenesisBridge(use_mock=True)
    bridge.setup()

    print(f"  {DIM}Running {len(DEMO_SCRIPT)}-utterance demo script...{RESET}\n")

    for i, (text, pause, annotation) in enumerate(DEMO_SCRIPT, start=1):
        t0 = time.perf_counter()

        t = engine.now()
        engine.inject(text, t=t)
        state = engine.tick(t=t)
        result = bridge.step(state.vector)

        elapsed = time.perf_counter() - t0
        _print_utterance_block(i, text, annotation, state, result, elapsed)
        time.sleep(pause)

    _print_summary(bridge, engine)

    # Quick NLP breakdown for the last utterance
    last_text = DEMO_SCRIPT[-1][0]
    scores = score_utterance(last_text)
    print(f"  {BOLD}NLP score breakdown{RESET}  for \"{last_text}\"")
    print()
    for j, dim in enumerate(DIMENSIONS):
        label = dim.replace("_", " ").title()
        v = float(scores[j])
        print(f"    {label:<22}  {_bar(v)}  {_fmt_val(v)}")
    print()


if __name__ == "__main__":
    main()

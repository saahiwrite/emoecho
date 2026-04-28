"""
demo/interactive.py
~~~~~~~~~~~~~~~~~~~
Live interactive CLI demo for EmoEcho.

Type any sentence and watch the 5D wave state update in real time.
Press Ctrl+C to exit.

Usage:
    python -m demo.interactive
"""

from __future__ import annotations

import sys
import time

import numpy as np

from emoecho.wave.engine import WaveEngine
from emoecho.robot.genesis_bridge import GenesisBridge
from emoecho.robot.pose_mlp import JOINT_NAMES
from emoecho.nlp.lexicon import DIMENSIONS


# ── Terminal colours ──────────────────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
CYAN   = "\033[96m"
GRAY   = "\033[90m"
DIM    = "\033[2m"


def _color_val(v: float) -> str:
    """Color a dimension value: green if positive, red if negative."""
    s = f"{v:+.3f}"
    if v > 0.1:   return GREEN  + s + RESET
    if v < -0.1:  return RED    + s + RESET
    return GRAY + s + RESET


def _bar(value: float, width: int = 24) -> str:
    """ASCII bar centered at zero."""
    mid = width // 2
    norm = (value + 1.0) / 2.0
    pos = int(norm * width)
    chars = []
    for i in range(width):
        if i == mid:
            chars.append(GRAY + "│" + RESET)
        elif (value >= 0 and mid <= i < pos) or (value < 0 and pos <= i < mid):
            chars.append(GREEN + "█" + RESET if value >= 0 else RED + "█" + RESET)
        else:
            chars.append(GRAY + "·" + RESET)
    return "".join(chars)


def _print_state(state, joint_positions=None):
    print()
    print(f"  {BOLD}5D Emotion State{RESET}  {DIM}(t={state.t:.1f}s  active_waves={state.active_waves}){RESET}")
    print()
    labels = ["Valence           ", "Dominance         ",
              "Novelty           ", "Social Orientation", "Temporal Focus    "]
    for i, (label, dim) in enumerate(zip(labels, DIMENSIONS)):
        v = float(state.vector[i])
        bar = _bar(v)
        val_str = _color_val(v)
        print(f"  {CYAN}{label}{RESET}  {bar}  {val_str}")
    print()

    if joint_positions is not None:
        print(f"  {BOLD}G1 Joint Targets{RESET}  {DIM}(12 DOFs){RESET}")
        print()
        pairs = list(zip(JOINT_NAMES, joint_positions))
        for i in range(0, len(pairs), 2):
            name1, val1 = pairs[i]
            line = f"  {YELLOW}{name1:<24}{RESET} {_color_val(val1):>10}"
            if i + 1 < len(pairs):
                name2, val2 = pairs[i + 1]
                line += f"    {YELLOW}{name2:<24}{RESET} {_color_val(val2):>10}"
            print(line)
        print()


def main():
    print()
    print(f"  {BOLD}EmoEcho{RESET} — Wave-Based Affective Simulation for Humanoid Robots")
    print(f"  {DIM}Mallarapu & Bayat · Northeastern University · 2026{RESET}")
    print()
    print(f"  {GRAY}Type any sentence and press Enter to update the robot's emotional state.")
    print(f"  Type 'reset' to clear all waves. Ctrl+C to exit.{RESET}")
    print()

    engine = WaveEngine()
    bridge = GenesisBridge(use_mock=True)
    bridge.setup()

    while True:
        try:
            text = input(f"  {BOLD}>{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n  {GRAY}Goodbye.{RESET}\n")
            sys.exit(0)

        if not text:
            continue

        if text.lower() == "reset":
            engine.reset()
            print(f"\n  {YELLOW}Wave pool cleared.{RESET}\n")
            continue

        if text.lower() in ("help", "?"):
            print()
            print(f"  {GRAY}Commands:{RESET}")
            print(f"    <utterance>   — process text and update state")
            print(f"    reset         — clear all active waves")
            print(f"    exit          — quit")
            print()
            continue

        if text.lower() in ("exit", "quit"):
            print(f"\n  {GRAY}Goodbye.{RESET}\n")
            sys.exit(0)

        # Process
        t = engine.now()
        engine.inject(text, t=t)
        state = engine.tick(t=t)
        result = bridge.step(state.vector)

        _print_state(state, result.joint_positions)

        if not result.feasible:
            print(f"  {YELLOW}⚠  Joint-limit violation detected — amplitude clamped.{RESET}\n")

        print(f"  {DIM}Feasibility rate: {bridge.feasibility_rate:.4f} "
              f"over {bridge.tick_total} ticks{RESET}")
        print()


if __name__ == "__main__":
    main()

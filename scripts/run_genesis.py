"""
scripts/run_genesis.py
~~~~~~~~~~~~~~~~~~~~~~
End-to-end Genesis simulation runner.

Streams one or more utterances into EmoEcho, steps the Genesis scene,
and prints per-tick joint states and feasibility stats.

Usage:
    # Single utterance
    python scripts/run_genesis.py --utterance "I'm nervous but curious"

    # Multiple utterances from file (one per line)
    python scripts/run_genesis.py --file scripts/example_utterances.txt

    # Run for N seconds with a single utterance, then decay naturally
    python scripts/run_genesis.py --utterance "I feel hopeful" --duration 10

    # Force mock scene (no Genesis install required)
    python scripts/run_genesis.py --utterance "test" --mock
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

# Allow running from repo root without installing
sys.path.insert(0, ".")

from emoecho.wave.engine import WaveEngine
from emoecho.robot.genesis_bridge import GenesisBridge
from emoecho.robot.ros2_publisher import ROS2Publisher
from emoecho.robot.pose_mlp import JOINT_NAMES
from emoecho.nlp.lexicon import DIMENSIONS

TICK_RATE = 30.0   # Hz
DT        = 1.0 / TICK_RATE

RESET = "\033[0m"; BOLD = "\033[1m"; DIM = "\033[2m"
GREEN = "\033[92m"; RED = "\033[91m"; CYAN = "\033[96m"; GRAY = "\033[90m"


def _fmt(v: float) -> str:
    s = f"{v:+.3f}"
    if v >  0.05: return GREEN + s + RESET
    if v < -0.05: return RED   + s + RESET
    return GRAY + s + RESET


def run(utterances: list[str], duration: float, use_mock: bool):
    print(f"\n  {BOLD}EmoEcho Genesis Runner{RESET}  tick_rate={TICK_RATE} Hz")
    print(f"  {DIM}utterances={len(utterances)}  duration={duration}s  mock={use_mock}{RESET}\n")

    engine  = WaveEngine(tick_rate=TICK_RATE)
    bridge  = GenesisBridge(use_mock=use_mock, tick_rate=TICK_RATE)
    ros_pub = ROS2Publisher()

    bridge.setup()
    ros_pub.setup()

    # Inject all utterances at staggered times
    inject_interval = max(duration / (len(utterances) + 1), 0.5)
    inject_times = [inject_interval * (i + 1) for i in range(len(utterances))]

    print(f"  {'Tick':>6}  {'t':>6}  {'Valence':>8}  {'Dominance':>9}  "
          f"{'Novelty':>8}  {'SocOr':>6}  {'TmpFoc':>7}  "
          f"{'Active':>6}  {'Feasible':>8}")
    print(f"  {'─'*86}")

    tick = 0
    t_start = engine.now()

    while True:
        t = engine.now()
        elapsed = t - t_start

        if elapsed >= duration:
            # Let waves decay for a bit, then stop when all dead
            state = engine.tick(t=t)
            if state.active_waves == 0:
                break
            if elapsed >= duration + 15.0:   # hard cutoff after 15s decay
                break
        else:
            # Check if any utterance should be injected now
            for i, inject_t in enumerate(inject_times):
                if elapsed >= inject_t and not hasattr(inject_times, f"_done_{i}"):
                    engine.inject(utterances[i], t=t)
                    setattr(inject_times, f"_done_{i}", True)
                    print(f"\n  {CYAN}↳ inject[{i}]{RESET}: \"{utterances[i]}\"\n")

        state  = engine.tick(t=t)
        result = bridge.step(state.vector)
        ros_pub.publish(result.joint_positions)

        v = state.vector
        if tick % 6 == 0:   # Print every 6th tick (5 Hz display)
            print(
                f"  {tick:>6}  {elapsed:>6.2f}"
                f"  {_fmt(float(v[0])):>8}"
                f"  {_fmt(float(v[1])):>9}"
                f"  {_fmt(float(v[2])):>8}"
                f"  {_fmt(float(v[3])):>6}"
                f"  {_fmt(float(v[4])):>7}"
                f"  {state.active_waves:>6}"
                f"  {'✓' if result.feasible else '✗':>8}"
            )

        tick += 1
        time.sleep(DT)

    print(f"\n  {'─'*86}")
    print(f"\n  {BOLD}Run complete.{RESET}")
    print(f"    Ticks:            {bridge.tick_total}")
    print(f"    Joint violations: {bridge.violation_total}")
    print(f"    Feasibility rate: {bridge.feasibility_rate:.4%}")
    print()

    ros_pub.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="EmoEcho Genesis end-to-end runner"
    )
    parser.add_argument(
        "--utterance", "-u", type=str, default=None,
        help="Single utterance to process (quoted string)."
    )
    parser.add_argument(
        "--file", "-f", type=str, default=None,
        help="Path to a text file with one utterance per line."
    )
    parser.add_argument(
        "--duration", "-d", type=float, default=8.0,
        help="Simulation duration in seconds (default: 8)."
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Force mock Genesis scene (no genesis-world install needed)."
    )
    args = parser.parse_args()

    utterances: list[str] = []

    if args.file:
        with open(args.file) as fh:
            utterances = [line.strip() for line in fh if line.strip()]
    elif args.utterance:
        utterances = [args.utterance]
    else:
        # Default demo sequence
        utterances = [
            "I'm nervous but curious about what happens next.",
            "I feel more confident now. I'm ready.",
        ]

    run(utterances, duration=args.duration, use_mock=args.mock)


if __name__ == "__main__":
    main()

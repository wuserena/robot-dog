#!/usr/bin/env python3
"""Export reward values every N iterations from TensorBoard event files.

Example:
  python export_reward_every_100.py \
    --run-dir logs/ppo/grid_action_walk/2026-04-17_18-03-08 \
    --every 100
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def _pick_event_file(run_dir: Path) -> Path:
    event_files = sorted(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event files found in: {run_dir}")
    return event_files[-1]


def _load_scalar_series(event_file: Path, tag: str):
    acc = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    if tag not in tags:
        raise KeyError(f"Scalar tag '{tag}' not found. Available tags: {tags}")
    return acc.Scalars(tag)


def _filter_every(events, every: int):
    selected = []
    for ev in events:
        step = int(ev.step)
        if step % every == 0:
            selected.append((step, float(ev.value)))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Export rewards every N iterations from TB logs.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run directory containing events.out.tfevents.*")
    parser.add_argument("--every", type=int, default=100, help="Iteration interval (default: 100)")
    parser.add_argument("--tag", type=str, default="Perf/mean_reward", help="TensorBoard scalar tag (default: Perf/mean_reward)")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path (default: <run-dir>/reward_every_<every>.csv)")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    event_file = _pick_event_file(run_dir)
    events = _load_scalar_series(event_file, args.tag)
    rows = _filter_every(events, args.every)

    output_path = args.output or (run_dir / f"reward_every_{args.every}.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "reward"])
        for step, reward in rows:
            writer.writerow([step, reward])

    print(f"[OK] Event file: {event_file}")
    print(f"[OK] Tag: {args.tag}")
    print(f"[OK] Wrote {len(rows)} rows to: {output_path}")


if __name__ == "__main__":
    main()

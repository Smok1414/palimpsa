"""Replay the configured TrainStream draws and count covered target positions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from palimpsa.loader import TrainStream


class WindowRecorder:
    """Record the real loader's selected slice without reading token contents."""

    def __init__(self, stream_size, length):
        self.stream_size = stream_size
        self.window = np.zeros(length + 1, dtype=np.uint16)
        self.starts = []

    def __len__(self):
        return self.stream_size

    def __getitem__(self, window):
        assert window.stop - window.start == self.window.size and window.step is None
        self.starts.append(window.start)
        return self.window


def coverage(recorders, domains, length):
    report = {}
    for domain, recorder in zip(domains, recorders, strict=True):
        starts = np.sort(np.asarray(recorder.starts, dtype=np.int64))
        # Targets occupy [start + 1, start + length], and all intervals have equal width.
        unique = int(length + np.minimum(np.diff(starts), length).sum()) if starts.size else 0
        presented = starts.size * length
        report[domain] = {"stream_positions": len(recorder), "windows": int(starts.size),
                          "presented_targets": int(presented), "unique_target_positions": unique,
                          "repeated_target_exposures": int(presented - unique),
                          "stream_coverage": unique / len(recorder)}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "docs/scale30m/configuration.json")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", nargs="+", type=int, help="attempt boundaries to report")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    train = cfg["training"]
    length, batch, accum = (train[key] for key in ("seq_len", "micro_batch", "gradient_accumulation"))
    steps = sorted(set(args.steps or [cfg["lr_pilot"]["steps"], *cfg["main"]["chunk_end_steps"]]))
    if min(steps) < 1 or args.out.exists():
        p.error("Positive step boundaries and a fresh output file are required.")
    stream = TrainStream(args.data, length, mix=train["domain_mix"], seed=train["seed"])
    recorders = [WindowRecorder(len(tokens), length) for tokens in stream.streams]
    stream.streams = recorders
    milestones = {}
    for step in range(steps[-1]):
        for micro in range(accum):
            stream.batch(step, micro, batch, rank=0)
        if step + 1 in steps:
            domains = coverage(recorders, stream.domains, length)
            totals = {key: sum(row[key] for row in domains.values())
                      for key in ("stream_positions", "presented_targets", "unique_target_positions",
                                  "repeated_target_exposures")}
            assert totals["presented_targets"] == (step + 1) * batch * accum * length
            milestones[str(step + 1)] = {"domains": domains, "totals": totals}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"seed": train["seed"], "rank": 0, "numpy": np.__version__, "context": length,
                   "micro_batch": batch, "gradient_accumulation": accum,
                   "data_root": str(args.data), "milestones": milestones}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()

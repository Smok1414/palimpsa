"""Bounded real-token RTX profile of the 30M ladder and a matched deeper Base."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from palimpsa import train
from palimpsa.loader import DOMAINS, token_path
from palimpsa.model import Config, PalimpsaLM, count_params, ladder_config

BATCH = 32768
LENGTH = 1024
MICRO = 4
STEPS = 12


def profile(args, name, cfg, *, stop_at=None, resume=None):
    out = args.out / name
    if args.read_existing:
        return summarize_profile(out, cfg)
    argv = ["--stage", "30M", "--variant", "base", "--device", "cuda", "--data", str(args.data),
            "--out", str(out), "--seed", "1", "--steps", str(STEPS), "--seq-len", str(LENGTH),
            "--micro-batch", str(MICRO), "--global-batch-tokens", str(BATCH), "--lr", ".002",
            "--warmup", "6", "--decay-start", "10", "--eval-every", str(STEPS),
            "--eval-windows", "4", "--log-every", "1", "--profile-telemetry"]
    if stop_at is not None:
        argv.extend(["--stop-at", str(stop_at)])
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if cfg == ladder_config("30M", "base"):
        train.main(argv)
    else:
        with patch.object(train, "ladder_config", return_value=cfg):
            train.main(argv)
    return summarize_profile(out, cfg, (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))


def summarize_profile(out, cfg, peak_bytes=None):
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    timings = [r for r in rows if "tok_s" in r]
    end = rows[-1]
    if end.get("event") != "end":
        raise ValueError(f"Incomplete profile metrics in {out}")
    if peak_bytes is None:
        allocated = max(r["peak_gib"] for r in timings)
        reserved = max(r["peak_reserved_gib"] for r in timings)
    else:
        allocated, reserved = (value / 2**30 for value in peak_bytes)
    return {
        "config": asdict(cfg), "end": end, "metrics": str(out / "metrics.jsonl"),
        "median_tok_s_after_step_3": statistics.median(r["tok_s"] for r in timings if r["step"] > 3),
        "peak_allocated_gib": allocated, "peak_reserved_gib": reserved,
        "memory_scope": "training metric rows" if peak_bytes is None else "whole worker",
        "checkpoint_bytes": (out / "ckpt.pt").stat().st_size,
    }, {r["step"]: r for r in timings}


def accounting(cfg, data):
    with torch.device("meta"):
        model = PalimpsaLM(cfg)
    total, trunk = count_params(model)
    q, kv = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
    attn = cfg.n_layers * 2 * cfg.d_model * (q + kv)
    mlp = cfg.n_layers * 3 * cfg.d_model * cfg.d_ff
    embed = cfg.vocab * cfg.d_model
    return {
        "total": total, "trunk": trunk, "attention_matrix": attn, "ffn_matrix": mlp,
        "norms": trunk - attn - mlp, "tied_matrix": embed,
        "causal_matrix_train_flop_per_target": 6 * (attn + mlp + embed + cfg.n_layers * q * (LENGTH + 1)),
        "train_stream_tokens": {d: token_path(data, d, "train.bin").stat().st_size // 2 for d in DOMAINS},
        "val_windows": {d: (token_path(data, d, "val.bin").stat().st_size // 2 - 1) // LENGTH for d in DOMAINS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true", help="profile the deeper arm first")
    parser.add_argument("--read-existing", action="store_true", help="summarize complete retained profile logs")
    args = parser.parse_args()
    if not args.read_existing:
        args.out.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise SystemExit("This profile requires the local CUDA GPU.")
    base = ladder_config("30M", "base")
    deep = Config(d_model=512, n_layers=12, n_heads=8, n_kv_heads=2, d_ff=1216, variant="base")
    if args.reverse:
        b, _ = profile(args, "deeper", deep)
        a, a_rows = profile(args, "ladder", base)
    else:
        a, a_rows = profile(args, "ladder", base)
        b, _ = profile(args, "deeper", deep)
    parent, parent_rows = profile(args, "split", base, stop_at=6)
    child, child_rows = profile(args, "resumed", base, resume=args.out / "split" / "ckpt.pt")
    original = {s: r for s, r in a_rows.items() if s > 6}
    assert original.keys() == child_rows.keys()
    report = {
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
        "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "seq_len": LENGTH, "micro_batch": MICRO, "global_batch_tokens": BATCH, "steps": STEPS,
        "deeper_profiled_first": args.reverse,
        "ladder": {**a, "accounting": accounting(base, args.data)},
        "deeper": {**b, "accounting": accounting(deep, args.data)},
        "resume": {"parent": parent, "child": child,
                   "max_abs_loss_delta_before_resume": max(
                       abs(a_rows[s]["loss"] - r["loss"]) for s, r in parent_rows.items()),
                   "same_logged_lrs": all(original[s]["lr"] == child_rows[s]["lr"] for s in original),
                   "max_abs_logged_loss_delta": max(abs(original[s]["loss"] - child_rows[s]["loss"])
                                                    for s in original)},
    }
    with (args.out / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()

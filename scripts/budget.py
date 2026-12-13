"""Kaggle quota budget of the program (section 7.3 stages, phase 2, candidates A4/A5) from measured speeds.

Measured inputs (1x T4, fp16, training tokens/s):
  100M Base 11,686   real training loop, micro-batch 8 (session 1, step 2b)
  10M  Base 40,919   model-level fwd+bwd, B=16, no optimizer step (session 1, step 3)
  SymA / Base 0.845  model-level, 100M, B=4 (session 1, step 3); applied to every SymBias variant
  GR compiled 0.78x of the same model without GR (10M, session 1); A5 elementwise gate 0.98x
30M is not measured: its MFU is interpolated in ln(FLOPs/token) between the 10M and 100M points.

Assumptions (not measured):
  one run per T4, two runs per session in parallel, perfect packing; quota = session hours [section 6];
  0.9 of session time is useful (start-up, compilation, lost work after a crash) [section 6.3];
  validation every 250 steps of the stable phase plus one final, 3 domains x 2M tokens, a forward-only token
  costs 1/3 of a training token [section 7.2];
  global batch 64K tokens at 10M, 128K at 30M, 256K at 100M; WSD decay branch = last 15% of its budget.

Usage: python scripts/budget.py [--base-10m 40919] [--symA-ratio 0.845] [--symA-ratio-10m X] [--base-100m 11686]
"""
from __future__ import annotations

import argparse
import math

V, PEAK = 32_000, 65e12
STAGES = {"10M": (384, 6, 65_536), "30M": (576, 9, 131_072), "100M": (768, 12, 262_144)}  # d, layers, batch
SYM = {"symA", "fox", "symA_rope", "ell_rope"}  # variants on the SDPA + SymBias path


def flops_per_token(d: int, n_layers: int, length: int = 1024) -> float:
    """Training FLOPs per token (6ND for matmuls incl. the tied head, plus causal attention)."""
    mm = n_layers * (2 * d * d + 2 * d * (d // 3) + 3 * d * (8 * d // 3))
    return 6 * mm + 6 * V * d + 6 * n_layers * length * d


def base_speeds(base_10m: float, base_100m: float, base_30m: float | None = None) -> tuple[dict, dict]:
    f = {s: flops_per_token(d, n) for s, (d, n, _) in STAGES.items()}
    mfu = {"10M": base_10m * f["10M"] / PEAK, "100M": base_100m * f["100M"] / PEAK}
    if base_30m:  # measured (first S2 session)
        mfu["30M"] = base_30m * f["30M"] / PEAK
    else:
        x = math.log(f["30M"] / f["10M"]) / math.log(f["100M"] / f["10M"])
        mfu["30M"] = mfu["10M"] + x * (mfu["100M"] - mfu["10M"])
    return {s: mfu[s] * PEAK / f[s] for s in STAGES}, mfu


def stage_ratio(stage: str, args) -> float:
    """SymA / Base throughput at a stage (per-stage measurement if given, else the 100M one)."""
    return {"10M": args.symA_ratio_10m, "30M": args.symA_ratio_30m}.get(stage) or args.symA_ratio


def run_cost(stage: str, variant: str, tokens: float, args, speeds: dict, extra: float = 1.0,
             branch: bool = False) -> float:
    """GPU-hours of one run (or one decay branch) including validation."""
    ratio = stage_ratio(stage, args) if variant in SYM else 1.0
    tps = speeds[stage] * ratio * extra
    steps = tokens / STAGES[stage][2]
    n_evals = 1 if branch else math.floor(0.85 * steps / args.eval_every) + 1
    eval_tokens = n_evals * 3 * args.eval_tokens_per_domain / 3  # forward-only = 1/3 of a training token
    return (tokens + eval_tokens) / tps / 3600


def stage_plan(cut: bool) -> dict[str, list]:
    """(stage, variant, tokens, count, kind) per line; cut=True applies the agreed cut list of section 7.3."""
    long_10m = 0.87e9 if cut else 1.3e9
    branches_10m = [0.435e9] if cut else [0.435e9, 0.87e9]
    fox_seeds = 1 if cut else 2
    return {
        "S2 (10M) -> G2": [
            ("10M", "base", 0.1e9, 3, "run"), ("10M", "symA", 0.1e9, 3, "run"),  # LR sweep
            ("10M", "base", long_10m, 1, "run"), ("10M", "symA", long_10m, 1, "run"),
            *[("10M", v, 0.15 * t, 1, "branch") for t in branches_10m for v in ("base", "symA")],
            ("10M", "fox", 0.435e9, 1, "run"), ("10M", "symA_rope", 0.435e9, 1, "run"),
            ("10M", "ell_rope", 0.435e9, 1, "run"),
        ],
        "S3 (30M) -> G3, STOP": [
            ("30M", "base", 0.8e9, 3, "run"), ("30M", "symA", 0.8e9, 3, "run"),
            ("30M", "fox", 0.8e9, fox_seeds, "run"),
            ("30M", "base", 0.15 * 0.4e9, 1, "branch"), ("30M", "symA", 0.15 * 0.4e9, 1, "branch"),
        ],
    }


def lines_cost(lines, args, speeds) -> tuple[float, float]:
    gpu_h, tokens = 0.0, 0.0
    for stage, variant, tok, count, kind in lines:
        extra = {"gr": args.gr_factor, "gate": args.gate_factor}.get(kind, 1.0)
        gpu_h += count * run_cost(stage, variant, tok, args, speeds, extra, branch=kind == "branch")
        tokens += count * tok
    return gpu_h, tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-100m", type=float, default=11_686)
    ap.add_argument("--base-10m", type=float, default=40_919)
    ap.add_argument("--symA-ratio", type=float, default=0.845)
    ap.add_argument("--symA-ratio-10m", type=float, default=None, help="default: --symA-ratio")
    ap.add_argument("--base-30m", type=float, default=None, help="measured 30M Base tok/s; default: interpolated")
    ap.add_argument("--symA-ratio-30m", type=float, default=None, help="default: --symA-ratio")
    ap.add_argument("--gr-factor", type=float, default=0.78)
    ap.add_argument("--gate-factor", type=float, default=0.98)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--useful", type=float, default=0.9)
    ap.add_argument("--week-hours", type=float, default=30.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-tokens-per-domain", type=float, default=2e6)
    args = ap.parse_args()
    speeds, mfu = base_speeds(args.base_10m, args.base_100m, args.base_30m)
    quota = lambda gpu_h: gpu_h / args.gpus / args.useful  # noqa: E731

    print("Speeds on 1x T4, training tokens/s (Base | SymA):")
    for s in STAGES:
        ratio = stage_ratio(s, args)
        tag = "interpolated" if s == "30M" and not args.base_30m else "measured"
        print(f"  {s:4s} {speeds[s]:8,.0f} | {speeds[s] * ratio:8,.0f}   MFU {mfu[s]:.1%}  ({tag})")
    print()
    for cut in (False, True):
        print("Minimal program" + (" with the agreed cuts (10M long run to 0.87B, FoX@30M one seed)" if cut else ""))
        total = 0.0
        for name, lines in stage_plan(cut).items():
            gpu_h, tok = lines_cost(lines, args, speeds)
            total += quota(gpu_h)
            print(f"  {name:22s} {tok / 1e9:6.2f}B tokens  {gpu_h:6.1f} GPU-h  {quota(gpu_h):6.1f} quota-h")
        print(f"  {'total S2+S3':22s} {'':14s} {'':10s} {total:6.1f} quota-h = {total / args.week_hours:.2f} weeks")
        print()
    cand = [("10M", "base", 0.435e9, 1, "gr"), ("10M", "symA", 0.435e9, 1, "gr"),
            ("10M", "base", 0.435e9, 1, "gate"), ("10M", "symA", 0.435e9, 1, "gate")]
    gpu_h, tok = lines_cost(cand, args, speeds)
    print(f"Candidates after G2 (A4 GR x2, A5 gate x2 at 10M): {tok / 1e9:.2f}B tokens, {gpu_h:.1f} GPU-h, "
          f"{quota(gpu_h):.1f} quota-h")
    print()
    print("Phase 2 (100M, Base + SymA, one seed each; only after a GO at G3):")
    for total_tok, branches in ((2e9, [1e9]), (3e9, [1e9, 2e9])):
        lines = [("100M", v, total_tok, 1, "run") for v in ("base", "symA")]
        lines += [("100M", v, 0.15 * t, 1, "branch") for t in branches for v in ("base", "symA")]
        gpu_h, tok = lines_cost(lines, args, speeds)
        print(f"  to {total_tok / 1e9:.0f}B, branches at {', '.join(f'{t / 1e9:.0f}B' for t in branches):7s} "
              f"{tok / 1e9:5.2f}B tokens  {gpu_h:6.1f} GPU-h  {quota(gpu_h):6.1f} quota-h = "
              f"{quota(gpu_h) / args.week_hours:.2f} weeks")


if __name__ == "__main__":
    main()

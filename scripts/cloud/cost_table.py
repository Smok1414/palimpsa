"""Dollars per billion training tokens from measured speeds: cloud smoke tests and the Kaggle T4 runs.

  python scripts/cloud/cost_table.py [--smoke <smoke_result.json> ...]

Per model: GPU-hours per 1B tokens = 1e9 / (tok/s * 3600), times OVERHEAD for evals every 250 steps and checkpoints
(measured on Kaggle: wall time per step / median step time = 1.114 Base, 1.121 SymA). The price per GPU-hour is the
offer price divided by its GPU count (one model per GPU). Kaggle is free but limited to 30 GPU-h per week, counted per
session hour: two models share one session, so a model costs half a quota-hour per T4-hour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OVERHEAD = 1.12
MODAL_T4 = 0.59  # $/h, for comparison with the free Kaggle T4
KAGGLE = {"base": ("runs/kaggle/s2_2/summary_s2-2.json", "B_long_a"),
          "symA": ("runs/kaggle/s2_2/summary_s2-2.json", "S_long_a"),
          "symA_rope": ("runs/kaggle/s2_3b/summary_s2-3b.json", "A2_symA_rope")}


def gpu_hours(tok_s: float) -> float:
    return 1e9 / tok_s / 3600 * OVERHEAD


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", nargs="*", default=[], help="smoke_result.json files from cloud_run.py")
    args = ap.parse_args()
    rows = []
    for variant, (path, rid) in KAGGLE.items():
        tok = json.loads((ROOT / path).read_text(encoding="utf-8"))["runs"][rid]["tok_s_median"]
        h = gpu_hours(tok)
        rows.append(("Kaggle", "T4", "0 (quota)", variant, tok, h,
                     f"0; {h / 2:.1f} quota-h; ${h * MODAL_T4:.2f} at Modal T4", path))
    for f in args.smoke:
        s = json.loads(Path(f).read_text(encoding="utf-8"))
        price = s["price_per_hour"] / max(1, s.get("n_gpu") or 1)
        gpu = (s.get("gpus") or ["?"])[0]
        for variant, sp in s.get("speed", {}).items():
            if sp.get("tok_s_median"):
                h = gpu_hours(sp["tok_s_median"])
                rows.append((Path(f).parent.name, gpu, f"{price:.3f}", variant, sp["tok_s_median"], h,
                             f"{h * price:.2f}", f))
    print("| platform | GPU | $/GPU-h | variant | tok/s (median) | GPU-h per 1B (+12%) | $ per 1B | source |")
    print("|---|---|---|---|---|---|---|---|")
    for p, g, pr, v, tok, h, usd, src in rows:
        print(f"| {p} | {g} | {pr} | {v} | {tok:,} | {h:.2f} | {usd} | `{src}` |")


if __name__ == "__main__":
    main()

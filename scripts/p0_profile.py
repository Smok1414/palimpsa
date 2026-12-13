"""Short training-throughput profile for P0 candidates A/B/C0 (local or Kaggle T4).

Protocol (09_EXPERIMENT_PLAN.md P0 item 5): median tok/s over measured steps after
warmup, evals off, AdamW(0.9,0.95,wd=0.1,lr=3e-3), fp16 autocast + GradScaler,
seq 1024. Tokens are synthetic (fixed seed): compute per step is data-independent;
the first-batch SHA-256 is logged for reproducibility/pairing checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from palimpsa.nontransformer import build_model, count_params


def profile_arm(arm, device="cuda", micro=2, warmup=10, measure=30, seed=1234, seq=1024):
    torch.manual_seed(seed)
    model = build_model(arm).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    g = torch.Generator().manual_seed(seed)
    batches = [torch.randint(0, 32000, (micro, seq + 1), generator=g) for _ in range(warmup + measure)]
    first_hash = hashlib.sha256(batches[0].numpy().tobytes()).hexdigest()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def step(i):
        x = batches[i].to(device)
        inp, tgt = x[:, :-1].contiguous(), x[:, 1:].contiguous()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                            dtype=torch.float16, enabled=(device == "cuda")):
            loss = model.loss_on_tokens(inp, tgt, impl="chunk")
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss.item()

    for i in range(warmup):
        step(i)
    times = []
    losses = []
    for i in range(warmup, warmup + measure):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        losses.append(step(i))
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times_sorted = sorted(times)
    median = times_sorted[len(times_sorted) // 2]
    tok_s = micro * seq / median
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    return {
        "arm": arm, "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "micro": micro, "seq": seq, "warmup_steps": warmup, "measure_steps": measure,
        "tok_s_median": tok_s, "tok_s_mean": micro * seq / (sum(times) / len(times)),
        "peak_gib": peak, "first_batch_sha256": first_hash,
        "loss_first": losses[0], "loss_last": losses[-1],
        "params": count_params(model),
        "torch": torch.__version__,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B", "C0"])
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--measure", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = profile_arm(a.arm, device=a.device, micro=a.micro, warmup=a.warmup,
                    measure=a.measure, seed=a.seed)
    print(json.dumps(r, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)


if __name__ == "__main__":
    main()

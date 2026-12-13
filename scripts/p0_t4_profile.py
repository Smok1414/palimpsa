"""Kaggle T4 short profile for P0 candidates A/B/C0 (09_EXPERIMENT_PLAN.md P0 item 5).

Sequential on one GPU: warmup 30, then measure >=20 steps within a 480 s/arm budget.
Prints one JSON line per arm plus a final summary JSON (downloadable result per
project rule 5: metrics/summary/logs only, no checkpoints are produced here).
Synthetic tokens, fixed seed: identical first batch for every arm (pairing check).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from palimpsa.nontransformer import build_model, count_params

SEED = 1234
SEQ = 1024
MICRO = 16
WARMUP = 30
MIN_MEASURE = 20
ARM_BUDGET_S = 480


def profile_one(arm, device):
    torch.manual_seed(SEED)
    model = build_model(arm).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator().manual_seed(SEED)
    first = torch.randint(0, 32000, (MICRO, SEQ + 1), generator=g)
    first_hash = hashlib.sha256(first.numpy().tobytes()).hexdigest()
    batches = [first] + [torch.randint(0, 32000, (MICRO, SEQ + 1), generator=g) for _ in range(400)]
    torch.cuda.reset_peak_memory_stats()

    def step(i):
        x = batches[i].to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model.loss_on_tokens(x[:, :-1].contiguous(), x[:, 1:].contiguous(), impl="chunk")
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss.item()

    for i in range(WARMUP):
        step(i)
    times, losses = [], []
    t0 = time.perf_counter()
    i = WARMUP
    while True:
        torch.cuda.synchronize()
        ts = time.perf_counter()
        losses.append(step(i))
        torch.cuda.synchronize()
        times.append(time.perf_counter() - ts)
        i += 1
        if len(times) >= MIN_MEASURE and (time.perf_counter() - t0 > ARM_BUDGET_S or len(times) >= 100):
            break
    times_sorted = sorted(times)
    median = times_sorted[len(times_sorted) // 2]
    out = {
        "arm": arm, "device_name": torch.cuda.get_device_name(0), "micro": MICRO, "seq": SEQ,
        "warmup_steps": WARMUP, "measure_steps": len(times),
        "tok_s_median": MICRO * SEQ / median,
        "tok_s_mean": MICRO * SEQ / (sum(times) / len(times)),
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "first_batch_sha256": first_hash, "loss_first": losses[0], "loss_last": losses[-1],
        "params": count_params(model), "torch": torch.__version__,
    }
    print("P0T4_RESULT " + json.dumps(out), flush=True)
    del model, opt, scaler
    torch.cuda.empty_cache()
    return out


def main():
    device = "cuda"
    results = [profile_one(arm, device) for arm in ("A", "B", "C0")]
    summary = {"results": results, "seed": SEED, "protocol": "warmup30 + measure>=20 within 480s/arm, micro16 seq1024 fp16 autocast AdamW 3e-3"}
    text = json.dumps(summary, indent=1)
    Path("/kaggle/working/p0_t4_summary.json").write_text(text)
    print("P0T4_SUMMARY_SHA256 " + hashlib.sha256(text.encode()).hexdigest(), flush=True)
    print(text, flush=True)


if __name__ == "__main__":
    main()

"""Candidate A4 cost on one T4: Gated Residual vs pre-norm, for Base and SymA, using the project model code.

Block level (as in G0): one Block of the 100M config, fwd+bwd, B=8, L=1024.
Model level: the full equal-parameter 100M (B=4) and 10M (B=16) models, fwd+bwd, autocast fp16.
GR is measured eager and with its read/write modules compiled (the paper fuses them into single kernels).
Usage (Kaggle, after the palimpsa package files are written next to this script): python t4_gr_bench.py
       python scripts/t4_gr_bench.py --smoke --device cpu   # syntax/run check only, tiny sizes
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path.cwd()))

from palimpsa.model import Block, BatchContext, PalimpsaLM, ladder_config, rope_cache  # noqa: E402
from palimpsa.symbolic import match_index, match_len  # noqa: E402


def bench(step, sec: float, device: str) -> float:
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for _ in range(3):
        step()
    sync()
    t0, n, mark = time.time(), 0, None
    while time.time() - t0 < sec:
        step()
        n += 1
        if mark is None and time.time() - t0 > sec / 2:
            sync()
            mark = (time.time(), n)
    sync()
    return (time.time() - mark[0]) / max(1, n - mark[1])


def compile_gr(module: torch.nn.Module) -> None:
    for block in getattr(module, "blocks", [module]):
        for name in ("read_attn", "write_attn", "read_mlp", "write_mlp"):
            if hasattr(block, name):
                setattr(block, name, torch.compile(getattr(block, name), dynamic=False))
    if hasattr(module, "read_final"):
        module.read_final = torch.compile(module.read_final, dynamic=False)


def block_case(variant, residual, compiled, bsz, length, device, smoke):
    cfg = ladder_config("1M" if smoke else "100M", variant, residual=residual)
    block = Block(cfg).to(device)
    if compiled:
        compile_gr(block)
    tokens = torch.randint(0, 4096, (bsz, length), device=device)
    rope = rope_cache(length, cfg.head_dim, cfg.rope_base, device) if cfg.use_rope else None
    sym = match_index(match_len(tokens), cfg.n_heads) if cfg.use_ell else None
    ctx = BatchContext(rope, sym)
    shape = (bsz, length, cfg.gr_branches, cfg.d_model) if residual == "gr" else (bsz, length, cfg.d_model)
    x = torch.randn(shape, device=device, requires_grad=True)

    def step():
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            out = block(x, ctx)
        out.float().square().mean().backward()

    return step, cfg


def model_case(stage, variant, residual, compiled, bsz, length, device, smoke):
    gate = "none"
    if residual.startswith("gate_"):  # candidate A5 rides along in the same session; never combined with GR
        gate, residual = residual[len("gate_"):], "prenorm"
    cfg = ladder_config("1M" if smoke else stage, variant, residual=residual, attn_gate=gate)
    model = PalimpsaLM(cfg).to(device)
    if compiled:
        compile_gr(model)
    idx = torch.randint(0, cfg.vocab, (bsz, length), device=device)

    def step():
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(idx)
        torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab).float(),
                                          idx[:, 1:].reshape(-1)).backward()

    return step, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sec", type=float, default=40.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    dev, length = args.device, (64 if args.smoke else 1024)
    sec = 1.0 if args.smoke else args.sec
    if dev == "cuda":
        print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    cases = [("block", "100M", v, r, c, 8) for v in ("base", "symA")
             for r, c in (("prenorm", False), ("gr", False), ("gr", True))]
    cases += [("model", "100M", v, r, c, 4) for v in ("base", "symA")
              for r, c in (("prenorm", False), ("gr", False), ("gr", True))]
    cases += [("model", "10M", v, r, c, 16) for v in ("base", "symA")
              for r, c in (("prenorm", False), ("gr", False), ("gr", True))]
    cases += [("model", "100M", "symA", "gr", False, 8)]  # memory probe at the planned micro-batch
    cases += [("model", "10M", v, f"gate_{g}", False, 16) for v in ("base", "symA")
              for g in ("elementwise", "headwise")]  # candidate A5, compared with the 10M pre-norm rows
    results = {}
    for kind, stage, variant, residual, compiled, bsz in cases:
        bsz = 2 if args.smoke else bsz
        label = f"{kind:5s} {stage:4s} {variant:4s} {residual:7s}{'+compile' if compiled else '':8s} B={bsz:2d}"
        if dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            make = block_case if kind == "block" else model_case
            step, cfg = (make(variant, residual, compiled, bsz, length, dev, args.smoke) if kind == "block"
                         else make(stage, variant, residual, compiled, bsz, length, dev, args.smoke))
            t = bench(step, sec, dev)
            tps = bsz * length / t
            peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
            results[(kind, stage, variant, residual, compiled, bsz)] = tps
            print(f"{label}: {tps:10,.0f} tok/s, d_ff {cfg.d_ff}, peak {peak:.2f} GiB", flush=True)
        except RuntimeError as exc:
            print(f"{label}: ERROR {str(exc)[:160]}", flush=True)
    print("\nGR cost (throughput relative to pre-norm of the same variant, stage and batch):")
    for (kind, stage, variant, residual, compiled, bsz), tps in results.items():
        ref = results.get((kind, stage, variant, "prenorm", False, bsz))
        if residual != "prenorm" and ref:
            print(f"  {kind} {stage} {variant} {residual}{'+compile' if compiled else ''} B={bsz}: {tps / ref:.2f}x")


if __name__ == "__main__":
    main()

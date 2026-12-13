"""Local P0 runner for non-transformer candidates A/B/C0 (09_EXPERIMENT_PLAN.md P0).

Runs, on local hardware only:
 1. fp64 seq-vs-chunk equivalence spot-check (small dims; full regime matrix is in
    tests/test_t14_nontransformer_p0.py, which must also pass),
 2. parameter recount vs the +/-2% band,
 3. precision drift: fp32 vs autocast-fp16 argmax flips (full size, CPU, T=1024)
    and state-norm growth T=1024 -> T=16384 (small dims),
 4. local training profiles at micro=2 (RTX 2050; no torch.compile on native Windows),
 5. bounded stability smoke (<=2000 steps at micro=2; state-norm abort rule),
and writes runs/p0_nontransformer/summary.json. The T4 micro=16 profile is a
separate authorised step (scripts/p0_profile.py on Kaggle); see summary["t4"].
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from palimpsa.nontransformer import build_model, count_params
from scripts.p0_profile import profile_arm

OUT = Path("runs/p0_nontransformer")
BASE_NONEMB = 9_442_944


def equivalence_spotcheck():
    res = {}
    for arm in ("A", "B", "C0"):
        torch.manual_seed(0)
        m = build_model(arm, d_model=32, n_layers=2, n_heads=2, head_dim=16,
                        vocab=97, d_ff=64, chunk=64).double()
        idx = torch.randint(0, 97, (2, 65))
        with torch.no_grad():
            d = (m(idx, impl="seq") - m(idx, impl="chunk")).abs().max().item()
        res[arm] = d
    return res


def drift_test(device):
    res = {}
    g = torch.Generator().manual_seed(99)
    probe = torch.randint(0, 32000, (1, 1024), generator=g)
    for arm in ("A", "B", "C0"):
        torch.manual_seed(7)
        m = build_model(arm).to(device).eval()
        with torch.no_grad():
            ref = m(probe.to(device), impl="chunk").argmax(-1)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                got = m(probe.to(device), impl="chunk").argmax(-1)
        flips = (ref != got).float().mean().item()
        res[arm] = {"argmax_flip_frac_fp32_vs_autocast16": flips,
                    "note": "mixer core is fp32 by design; flips measure bf16-style projection rounding only"}
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
    # state-norm growth with length (small dims, fp32)
    growth = {}
    for arm in ("A", "B", "C0"):
        torch.manual_seed(3)
        m = build_model(arm, d_model=32, n_layers=2, n_heads=2, head_dim=16,
                        vocab=97, d_ff=64, chunk=64).eval()
        norms = {}
        for T in (1024, 16384):
            idx = torch.randint(0, 97, (1, T))
            with torch.no_grad():
                m(idx, impl="chunk")
            norms[str(T)] = float(m.blocks[-1].mixer._last_state_norm)
        growth[arm] = {"state_norm": norms, "ratio_16k_1k": norms["16384"] / max(norms["1024"], 1e-30)}
    res["growth"] = growth
    return res


def smoke(arm, device, tok_s_hint, target_seconds=300, seed=555):
    steps = int(min(2000, max(300, target_seconds * tok_s_hint / (2 * 1024))))
    torch.manual_seed(seed)
    model = build_model(arm).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    g = torch.Generator().manual_seed(seed)
    window_norms, all_norms, aborted_at = [], [], None
    baseline = None
    bad_windows = 0
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        x = torch.randint(0, 32000, (2, 1025), generator=g).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            loss = model.loss_on_tokens(x[:, :-1].contiguous(), x[:, 1:].contiguous(), impl="chunk")
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        lv = loss.item()
        if not math.isfinite(lv):
            aborted_at = step
            break
        norms = [float(b.mixer._last_state_norm) for b in model.blocks
                 if b.mixer._last_state_norm is not None]
        if norms:
            all_norms.append(statistics.mean(norms))
        if step % 100 == 0 and len(all_norms) >= 100:
            med = statistics.median(all_norms[-100:])
            window_norms.append(med)
            if not math.isfinite(med):
                aborted_at = step
                break
            if baseline is None:
                baseline = med
            elif med > 10 * baseline:
                bad_windows += 1
                if bad_windows >= 3:
                    aborted_at = step
                    break
            else:
                bad_windows = 0
    return {"arm": arm, "steps_planned": steps, "steps_run": step,
            "aborted_at": aborted_at, "seconds": time.perf_counter() - t0,
            "last_loss": lv, "window_medians": window_norms,
            "baseline_median": baseline,
            "max_window_ratio": (max(window_norms) / baseline if window_norms and baseline else None)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary = {"device": device,
               "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    print("[1/4] equivalence spotcheck (fp64)")
    summary["equivalence_maxdiff"] = equivalence_spotcheck()
    print("[2/4] param counts")
    summary["params"] = {}
    for arm in ("A", "B", "C0"):
        torch.manual_seed(0)
        m = build_model(arm)
        c = count_params(m)
        c["within_2pct_band"] = int(BASE_NONEMB * 0.98) <= c["non_embedding"] <= int(BASE_NONEMB * 1.02)
        summary["params"][arm] = c
        del m
    print("[3/4] drift test")
    summary["drift"] = drift_test(device)
    print("[4/4] local profiles micro=2 + smoke")
    summary["local_profile"] = {}
    summary["smoke"] = {}
    for arm in ("A", "B", "C0"):
        p = profile_arm(arm, device=device, micro=2, warmup=10, measure=30)
        summary["local_profile"][arm] = p
        print(f"  {arm}: {p['tok_s_median']:.0f} tok/s, peak {p['peak_gib']:.2f} GiB")
        s = smoke(arm, device, p["tok_s_median"])
        summary["smoke"][arm] = s
        print(f"  {arm} smoke: {s['steps_run']} steps, aborted_at={s['aborted_at']}")
    summary["criteria"] = {
        "equiv_lt_1e_9": all(v < 1e-9 for v in summary["equivalence_maxdiff"].values()),
        "params_in_band": all(v["within_2pct_band"] for v in summary["params"].values()),
        "smoke_no_abort": all(v["aborted_at"] is None for v in summary["smoke"].values()),
        "t4_profile": "PENDING (separate authorised Kaggle step)",
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary["criteria"], indent=1))
    print(f"written {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()

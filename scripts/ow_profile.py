"""Bounded local RTX 2050 profile. Uses generated IDs and writes metrics only."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from palimpsa.model import PalimpsaLM, count_params, lm_loss, ordered_windows_config
from palimpsa.ordered_windows import OrderedWindow, window_summaries
from palimpsa.loader import TrainStream
from palimpsa.train import param_groups

ARMS = ("base", "ow_signed", "ow_symmetric")


def ids(batch, length, seed):
    return torch.randint(32000, (batch, length), generator=torch.Generator().manual_seed(seed)).cuda()


def memory():
    return {"allocated_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved()}


def training(model, batches, micro):
    model.train()
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096)
    times, ce, skips = [], [], 0
    baseline = None
    for i, (x, y) in enumerate(batches):
        if i == 4:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
        start = perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        loss = lm_loss(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        del logits
        torch.cuda.synchronize()
        if i >= 4:
            times.append(perf_counter() - start)
            ce.append(loss.item())
            skips += not math.isfinite(norm.item())
    peak = memory()
    return {"times_s": times, "aggregate_tok_s": micro * 1024 * len(times) / sum(times),
            "median_step_tok_s": micro * 1024 / statistics.median(times),
            "baseline_allocated_bytes": baseline, "peak": peak, "nonfinite_gradient_steps": skips,
            "loss_range": [min(ce), max(ce)], "final_loss_scale": scaler.get_scale()}


def saved_tensor_inventory(model, x, y):
    storages = {}
    per_mixer = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
        return tensor

    def profile_mixer(label):
        def hook(mixer, args):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                a, b, g, _ = mixer.project(args[0])
                _, _, m = window_summaries(a, b, mixer.width, mixer.sign)
                count = torch.arange(1, a.size(1) + 1, device=a.device).clamp_max(mixer.width)[None, :, None]
                order = m / count
                per_mixer[label] = {
                    "order_abs_p99": torch.quantile(order.abs().flatten(), 0.99).item(),
                    "order_abs_max": order.abs().max().item(),
                    "softsign_abs_ge_0_9_fraction": (order.abs() >= 9).float().mean().item(),
                    "gate_outside_0_01_to_0_99_fraction": ((g <= .01) | (g >= .99)).float().mean().item(),
                    "nonfinite_count": (~order.isfinite()).sum().item(),
                }
        return hook

    torch.cuda.empty_cache()
    hooks = [b.attn.register_forward_pre_hook(profile_mixer(i + 1))
             for i, b in enumerate(model.blocks) if isinstance(b.attn, OrderedWindow)]
    # Telemetry has its own pass and stays out of timing and memory runs.
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        model(x, last_only=True)
    for hook in hooks:
        hook.remove()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        loss = lm_loss(logits, y)
        forward_peak = memory()
        loss.backward()
    torch.cuda.synchronize()
    backward_peak = memory()
    model.zero_grad(set_to_none=True)
    return {"saved_unique_storage_bytes_including_weights": sum(storages.values()),
            "forward_peak": forward_peak, "forward_backward_peak": backward_peak,
            "mixers_at_end_of_short_profile": per_mixer}


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


@torch.no_grad()
def precision_probe(model, x):
    model.eval()
    reference = model(x)
    with torch.autocast("cuda", dtype=torch.float16):
        full = model(x)
        _, cache = model.prefill(x[:, :-8])
        tail = model.decode(x[:, -8:], cache)
    absolute = (reference - full.float()).abs()
    return {"fp16_fp32_logits_max_abs": absolute.max().item(),
            "fp16_fp32_logits_rms": absolute.square().mean().sqrt().item(),
            "fp16_fp32_greedy_agreement": (reference.argmax(-1) == full.argmax(-1)).float().mean().item(),
            "fp16_cached_tail_max_abs": (tail.float() - full[:, -8:].float()).abs().max().item(),
            "fp16_cached_tail_greedy_agreement": (tail.argmax(-1) == full[:, -8:].argmax(-1)).float().mean().item()}


@torch.inference_mode()
def serving(model, batch, prompt, repeats, seed, *, warmup=True):
    x = ids(batch, prompt, seed)
    prefill_ms, ttft_ms, token_ms = [], [], []
    for i in range(repeats + int(warmup)):
        torch.cuda.synchronize()
        start = perf_counter()
        logits, cache = model.prefill(x)
        torch.cuda.synchronize()
        end = perf_counter()
        if i or not warmup:
            prefill_ms.append(1000 * (end - start))
        del cache
        start = perf_counter()
        logits, cache = model.prefill(x)
        token = logits[:, -1].argmax(-1, keepdim=True)
        token.cpu()  # first token is available to the host
        end = perf_counter()
        if i or not warmup:
            ttft_ms.append(1000 * (end - start))
        for _ in range(16):
            start = perf_counter()
            token = model.decode(token, cache)[:, -1].argmax(-1, keepdim=True)
            token.cpu()
            if i or not warmup:
                token_ms.append(1000 * (perf_counter() - start))
        del cache
    return serving_stats(batch, prompt, prefill_ms, ttft_ms, token_ms)


def serving_stats(batch, prompt, prefill_ms, ttft_ms, token_ms):
    return {"batch": batch, "prompt": prompt, "prefill_ms": prefill_ms, "ttft_ms": ttft_ms,
            "decode_ms": token_ms, "median_prefill_ms": statistics.median(prefill_ms),
            "median_ttft_ms": statistics.median(ttft_ms), "p95_ttft_ms": p95(ttft_ms),
            "decode_tok_s": 1000 * batch * len(token_ms) / sum(token_ms),
            "median_decode_ms": statistics.median(token_ms), "p95_decode_ms": p95(token_ms)}


def interleaved_serving(args, device):
    shapes = ((1, 1008), (4, 128), (4, 512), (4, 1008))
    models = {}
    for arm in args.order:
        torch.manual_seed(20261130)
        models[arm] = PalimpsaLM(ordered_windows_config("10M", arm)).cuda().half().eval()
    report = {"device": device.name, "torch": torch.__version__, "precision": "FP16 resident weights",
              "arms": {arm: [] for arm in args.order}, "trials_per_shape": args.serving_repeats,
              "order": list(args.order)}
    for batch, length in shapes:
        metrics = {arm: ([], [], []) for arm in args.order}
        for arm in args.order:
            serving(models[arm], batch, length, 1, 20261130, warmup=False)
        for trial in range(args.serving_repeats):
            offset = trial % len(args.order)
            for arm in args.order[offset:] + args.order[:offset]:
                row = serving(models[arm], batch, length, 1, 20261130 + trial, warmup=False)
                for values, key in zip(metrics[arm], ("prefill_ms", "ttft_ms", "decode_ms")):
                    values.extend(row[key])
        for arm in args.order:
            report["arms"][arm].append(serving_stats(batch, length, *metrics[arm]))
        (args.out / "serving.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("served", batch, length, flush=True)


@torch.inference_mode()
def sdpa_kernels(model, seed):
    x = ids(1, 128, seed)
    _, cache = model.prefill(x)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        model(x, last_only=True)
        model.decode(x[:, -1:], cache)
        torch.cuda.synchronize()
    return sorted(e.key for e in prof.key_averages() if "scaled_dot_product" in e.key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16, choices=range(4, 33))
    parser.add_argument("--micro", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--serving-repeats", type=int, default=7, choices=range(3, 25))
    parser.add_argument("--order", nargs=3, choices=ARMS, default=ARMS)
    parser.add_argument("--local-data", type=Path, help="preload paired windows from the existing token streams")
    parser.add_argument("--interleaved-serving", action="store_true", help="rotate arm order within each serving shape")
    args = parser.parse_args()
    if len(set(args.order)) != len(ARMS):
        parser.error("profile each arm once")
    device = torch.cuda.get_device_properties(0)
    if "RTX 2050" not in device.name:
        raise RuntimeError("profile requires the local RTX 2050")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.interleaved_serving:
        interleaved_serving(args, device)
        return
    report = {"device": device.name, "torch": torch.__version__, "cuda": torch.version.cuda,
              "seed": 20261130, "train_micro": args.micro, "train_length": 1024,
              "measured_steps": args.steps, "warmup_steps": 4, "train_precision": "FP16 autocast",
              "serving_precision": "FP16 resident weights with FP32 scan and norms",
              "shared_source": str(args.local_data) if args.local_data else "fixed seeded synthetic token IDs",
              "train_arm_order": list(args.order),
              "serving_repeats": args.serving_repeats, "arms": {}}
    batches = []
    if args.local_data:
        stream = TrainStream(args.local_data, 1024, seed=report["seed"])
        for i in range(args.steps + 5):
            x, y, _, _ = stream.batch(i, 0, args.micro)
            batches.append((x.cuda(), y.cuda()))
    else:
        for i in range(args.steps + 5):
            seq = ids(args.micro, 1025, report["seed"] + i)
            batches.append((seq[:, :-1], seq[:, 1:]))
    for arm in args.order:
        torch.cuda.empty_cache()
        torch.manual_seed(report["seed"])
        model = PalimpsaLM(ordered_windows_config("10M", arm)).cuda()
        row = {"params": count_params(model)}
        row["training"] = training(model, batches[:-1], args.micro)
        row["memory_and_saturation_probe"] = saved_tensor_inventory(model, *batches[-1])
        row["numerics_10m"] = precision_probe(model, batches[-1][0][:1])
        # Serving weights are independently initialized, with identical sign-twin tensors.
        del model
        torch.cuda.empty_cache()
        torch.manual_seed(report["seed"])
        model = PalimpsaLM(ordered_windows_config("10M", arm)).cuda().half().eval()
        row["serving"] = [serving(model, b, length, args.serving_repeats, report["seed"])
                          for b in (1, 4) for length in (128, 512, 1008)]
        row["serving_sdpa_kernels"] = sdpa_kernels(model, report["seed"])
        report["arms"][arm] = row
        (args.out / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(arm, row["training"]["aggregate_tok_s"], row["training"]["peak"], flush=True)
        del model


if __name__ == "__main__":
    main()

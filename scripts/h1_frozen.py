"""Local frozen-Base correctness, quality and serving profile. No training or network I/O."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from palimpsa.h1_research import Budget, FrozenGQA, MODES, oracle_pages
from scripts.generate import load_model

BASE = "runs/local_10m/B_d435/ckpt.pt"
DATA = "data/tokens"
DOMAINS = ("web", "code", "math")
SCIQ = "runs/local_10m/benchmark_cache/sciq.parquet"
TOKENIZER = "data/tokenizer/tokenizer.json"


class Readout:
    def __init__(self, budget, position=None, evidence=None):
        self.budget, self.position, self.evidence = budget, position, evidence
        self.rows = []
        self.routes = []

    def __call__(self, mass, pages, eligible, positions, visits, shortfall):
        if self.position is not None:
            if self.position < int(positions[0]) or self.position > int(positions[-1]):
                return
            i = self.position - int(positions[0])
            mass, eligible = mass[:, :, i:i + 1], eligible[i:i + 1]
            if pages is not None:
                pages = pages[:, :, i:i + 1]
            if visits is not None:
                visits = visits[:, :, i:i + 1]
            if shortfall is not None:
                shortfall = shortfall[:, :, i:i + 1]
        heads = mass.size(-2)
        distant = mass.sum(-1)
        if pages is None:
            retained = distant
        elif not pages.numel() or not mass.size(-1):
            retained = distant * 0
        else:
            ids = pages.clamp_min(0).unsqueeze(-2).expand(*pages.shape[:-1], heads, pages.size(-1))
            retained = (mass.gather(-1, ids) * pages.ge(0).unsqueeze(-2)).sum(-1)
        # Required pages are the group teacher's highest-mass eligible pages, at the matched cap.
        top = oracle_pages(mass, eligible, self.budget.pages)
        needed = top.ge(0)
        hits = needed if pages is None else (top[..., None] == pages.unsqueeze(-2)).any(-1) & needed
        cohort = distant >= 0.10
        eligible_heads = eligible.gt(0)[None, None, :, None].expand_as(cohort)
        ratio = retained / distant.clamp_min(1e-20)
        row = [needed.sum(), hits.sum(), eligible_heads.sum(), (retained - distant).double().sum(),
               cohort.sum(), (ratio * cohort).double().sum(), (ratio * eligible_heads).double().sum(),
               distant.double().sum(), retained.double().sum(),
               needed.sum() if pages is None else pages.ge(0).sum(),
               needed.new_zeros((), dtype=torch.long) if visits is None else visits.sum(),
               needed.new_zeros((), dtype=torch.long) if shortfall is None else shortfall.sum(),
               eligible.gt(0).sum() * mass.size(0) * mass.size(1),
               ((ratio < 0.10) & cohort).sum()]
        self.rows.append(torch.stack([x.to(torch.float64) for x in row]))
        if pages is not None:
            self.routes.append(pages)

    def result(self):
        keys = ("needed_pages", "page_hits", "eligible_heads", "total_mass_minus_count", "remote_cohort_heads",
                "remote_cohort_recall_sum", "remote_recall_sum", "dense_remote_mass_sum", "retained_remote_mass_sum",
                "selected_page_slots_capped", "node_visits", "fallback_pages", "eligible_group_queries",
                "cohort_recall_below_0_10")
        result = dict(zip(keys, torch.stack(self.rows).sum(0).tolist()))
        if self.evidence is not None:
            if not self.routes:
                result["evidence_page_recall"] = 1.0
                result["evidence_page_any_group_hit"] = True
            else:
                pages = self.routes[0]
                evidence = torch.tensor(self.evidence, device=pages.device)
                seen = (evidence == pages[..., None]).any(-2)
                result["evidence_page_recall"] = seen.float().mean().item()
                result["evidence_page_any_group_hit"] = seen.any().item()
        return result


def stream(domain):
    return np.memmap(ROOT / DATA / domain / "val.bin", mode="r", dtype=np.uint16)


def validation_cases(max_length, windows, seed):
    for i, domain in enumerate(DOMAINS):
        offsets = np.load(ROOT / DATA / domain / "val_offsets.npy")
        rng = np.random.default_rng(seed + i)
        eligible = np.flatnonzero(np.diff(offsets) >= max_length + 1)
        selected = rng.permutation(eligible)[:windows]
        if len(selected) < windows:
            raise ValueError(f"not enough long validation documents in {domain}")
        for j, doc in enumerate(selected):
            start = int(rng.integers(offsets[doc], offsets[doc + 1] - max_length))
            yield domain, int(doc), start, ("locked" if j == len(selected) - 1 else "main")


def val_row(arm, tokens, budget):
    readout = Readout(budget)
    hidden = arm.full(tokens[:, :-1], readout)
    terms = []
    for x, y in zip(hidden.split(256, dim=1), tokens[:, 1:].split(256, dim=1)):
        logits = arm.logits(x).float()
        terms.append(F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none"))
    loss = torch.cat(terms)
    result = readout.result()
    result.update(nll=loss.double().mean().item(), nll_quartiles=[s.double().mean().item() for s in loss.tensor_split(4)],
                  targets=loss.numel(), evaluated_queries=loss.numel() * arm.model.cfg.n_heads)
    return result, torch.cat(readout.routes, dim=2).cpu() if readout.routes else None


def quality(arms, args, emit):
    for length in args.lengths:
        for domain, doc, start, split in validation_cases(max(args.lengths), args.windows, args.seed):
            values = np.array(stream(domain)[start:start + length + 1], dtype=np.int64)
            tokens = torch.from_numpy(values).to(args.device)[None, :]
            routes = {}
            for mode, arm in arms.items():
                result, ids = val_row(arm, tokens, args.budget)
                routes[mode] = ids
                if mode == "h1" and routes.get("flat") is not None:
                    result["flat_page_hits"] = int(((ids[..., None] == routes["flat"].unsqueeze(-2)).any(-1)
                                                  & ids.ge(0)).sum())
                emit(kind="validation", mode=mode, length=length, domain=domain, doc=doc, offset=start,
                     split=split, **result)
            if args.device == "cuda" and length >= 8192:
                torch.cuda.empty_cache()


def fact_cases(tokenizer, seed):
    from pyarrow.parquet import ParquetFile

    def enc(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    rng = random.Random(seed)
    names = ("Atlas", "Orion", "Cedar", "Delta", "Maple", "Mercury", "Iris", "Jasper", "Canyon", "Willow",
             "Amber", "Aspen", "Sierra", "Harbor", "Falcon", "Luna")
    colors = ("red", "green", "blue", "black", "white", "purple", "orange", "yellow")
    for i in range(len(names)):
        choices = rng.sample(colors, 4)
        prefix = f"\nThe access code for {names[i]} is"
        options = [enc(" " + a)[0] for a in choices]
        yield "needle", i, enc(prefix + f" {choices[0]}.\n"), enc(prefix), options

    rows = ParquetFile(ROOT / SCIQ).read().to_pylist()
    for i in rng.sample(range(len(rows)), len(rows)):
        row = rows[i]
        support = row["support"] or ""
        if not support or row["correct_answer"].lower() not in support.lower():
            continue
        answers = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
        options = [enc(" " + a)[0] for a in answers]
        if len(set(options)) == len(options):
            yield "sciq", i, enc("\n" + support + "\n"), enc(f"\nQuestion: {row['question']}\nAnswer:"), options


def fact_score(arm, seq, options, device, observer=None):
    ids = torch.tensor(seq, device=device)[None, :]
    logits = arm.logits(arm.full(ids, observer)[:, -1:]).flatten().float()[options]
    scores = logits.tolist()
    return {"correct": scores[0] > max(scores[1:]), "margin": scores[0] - max(scores[1:]),
            "choice_logits": scores}


def facts(arms, args, emit):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(ROOT / TOKENIZER))
    web = stream("web")
    used = {"needle": 0, "sciq": 0}
    for task, case, support, query, options in fact_cases(tokenizer, args.seed):
        if min(used.values()) >= args.facts:
            break
        if used[task] >= args.facts:
            continue
        j = used[task]
        used[task] += 1
        dense = arms["dense"]
        for supplied in (False, True):
            short = (support if supplied else []) + query
            emit(kind="fact_calibration", task=task, case=case, support=supplied, mode="dense", length=len(short),
                 **fact_score(dense, short, options, args.device))
        offset = 11_351 + j * (max(args.lengths) + 1) + (520_000 if task == "sciq" else 0)
        for length in args.lengths:
            prompt = web[offset:offset + length].astype(np.int64).tolist()
            prompt[-len(query):] = query
            start = round(length * (0.15, 0.40, 0.65)[j % 3])
            end = start + len(support)
            if end > length - max(len(query), args.budget.local + args.budget.page):
                raise ValueError("evidence must fit entirely in the remote region")
            emit(kind="fact", task=task, case=case, mode="dense_no_support", length=length, offset=offset,
                 **fact_score(dense, prompt, options, args.device))
            prompt[start:end] = support
            pages = list(range(start // args.budget.page, (end - 1) // args.budget.page + 1))
            for mode, arm in arms.items():
                observer = Readout(args.budget, position=length - 1, evidence=pages)
                # Restrict diagnostics to the answer query; selection still runs over the whole prompt.
                score = fact_score(arm, prompt, options, args.device, observer)
                emit(kind="fact", task=task, case=case, mode=mode, length=length, offset=offset,
                     evidence_start=start, evidence_end=end, options=options, **score, **observer.result())
            if args.device == "cuda" and length >= 8192:
                torch.cuda.empty_cache()


def device_sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def prefill_tokens(length, extra, device):
    return torch.tensor(np.array(stream("web")[765_108:765_108 + length + extra], dtype=np.int64),
                        device=device)[None, :]


def profile(arms, args, emit):
    from torch.utils.flop_counter import FlopCounterMode

    for length in args.lengths:
        ids = prefill_tokens(length, args.decode, args.device)
        prompt = ids[:, :length]
        capacity = ids.size(1)
        for repeat in range(-1, args.repeats):
            order = list(arms)
            random.Random(args.seed + repeat).shuffle(order)
            for mode in order:
                arm = arms[mode]
                device_sync(args.device)
                if args.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                before = time.perf_counter()
                logits, cache = arm.prefill(prompt, capacity)
                device_sync(args.device)
                prefill_ms = (time.perf_counter() - before) * 1e3
                first_token = logits.argmax(-1).item()
                device_sync(args.device)
                ttft_ms = (time.perf_counter() - before) * 1e3
                times = []
                for i in range(args.decode if repeat >= 0 else min(3, args.decode)):
                    token = ids[:, length + i:length + i + 1]
                    before = time.perf_counter()
                    arm.decode(token, cache)
                    device_sync(args.device)
                    times.append((time.perf_counter() - before) * 1e3)
                if repeat >= 0:
                    emit(kind="profile", length=length, mode=mode, repeat=repeat, prefill_ms=prefill_ms,
                         ttft_ms=ttft_ms, first_token=first_token, decode_ms=times,
                         peak_allocated=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                         peak_reserved=torch.cuda.max_memory_reserved() if args.device == "cuda" else None)
                del cache
        for mode, arm in arms.items():
            prefill = FlopCounterMode(display=False)
            decode = FlopCounterMode(display=False)
            with prefill:
                _, cache = arm.prefill(prompt, capacity)
            with decode:
                arm.decode(ids[:, length:length + 1], cache)
            del cache
            def ops(counter):
                return {str(op): value for op, value in counter.get_flop_counts()["Global"].items()}
            emit(kind="flops", length=length, mode=mode,
                 prefill_flops=prefill.get_total_flops(), decode_flops=decode.get_total_flops(),
                 prefill_ops=ops(prefill), decode_ops=ops(decode))


def precision(model, args, emit):
    import copy

    other = copy.deepcopy(model).to(torch.float32 if model.embed.weight.dtype == torch.float16 else torch.float16)
    fp32, fp16 = (model, other) if model.embed.weight.dtype == torch.float32 else (other, model)
    tokens = prefill_tokens(704, 0, args.device)
    for mode in MODES:
        a, b = FrozenGQA(fp32, mode, args.budget), FrozenGQA(fp16, mode, args.budget)
        fp = a.logits(a.full(tokens)).float()
        hp = b.logits(b.full(tokens)).float()
        prefix, cache = b.prefill(tokens[:, :671], tokens.size(1), last_only=False)
        cached = torch.cat([prefix, b.decode(tokens[:, 671:], cache)], dim=1).float()
        again = b.logits(b.full(tokens)).float()
        suppress = tokens.clone()
        suppress[:, 671:] = suppress[:, 671:].roll(1, dims=1)
        edited = b.logits(b.full(suppress)).float()[:, :671]
        cut = b.logits(b.full(tokens[:, :671])).float()
        assert fp.isfinite().all() and hp.isfinite().all() and cached.isfinite().all()
        targets = tokens[:, 1:].flatten()
        def nll(x):
            return F.cross_entropy(x[:, :-1].flatten(0, 1), targets).item()
        emit(kind="precision", mode=mode, length=tokens.size(1), fp16_fp32_mean=(hp - fp).abs().mean().item(),
             fp16_fp32_max=(hp - fp).abs().max().item(), fp16_fp32_nll_delta=nll(hp) - nll(fp),
             cache_mean=(cached - hp).abs().mean().item(), cache_max=(cached - hp).abs().max().item(),
             cache_nll_delta=nll(cached) - nll(hp), cache_argmax_agreement=(cached.argmax(-1) == hp.argmax(-1)).float().mean().item(),
             repeat_bit_exact=torch.equal(hp, again), suffix_edit_max=(hp[:, :671] - edited).abs().max().item(),
             cut_max=(hp[:, :671] - cut).abs().max().item(),
             dense_native_max=(fp - fp32(tokens)).abs().max().item() if mode == "dense" else None)


def cachecheck(arms, args, emit):
    for length in args.lengths:
        ids = prefill_tokens(length, 4, args.device)
        start = length - 3
        for mode, arm in arms.items():
            def trace_tail(rows):
                def trace(left, right, pages):
                    if right > start:
                        rows.append(pages[:, :, max(0, start - left):])
                return trace

            decode_routes, full_routes = [], []
            # Cross a page closure and its binary carry in each length bucket.
            _, cache = arm.prefill(ids[:, :start], ids.size(1))
            cached = arm.decode(ids[:, start:], cache, trace=trace_tail(decode_routes)).float()
            full = arm.logits(arm.full(ids, trace=trace_tail(full_routes))[:, start:]).float()
            expected = ids[:, start + 1:].flatten()
            delta = F.cross_entropy(cached[:, :-1].flatten(0, 1), expected) - F.cross_entropy(
                full[:, :-1].flatten(0, 1), expected)
            assert torch.isfinite(cached).all() and torch.isfinite(full).all()
            mismatch = (cached.argmax(-1) != full.argmax(-1))[0]
            top2 = full.topk(2, dim=-1).values[0]
            routes = None
            if decode_routes and decode_routes[0].numel():
                a = torch.cat(decode_routes, dim=2).sort(-1).values
                b = torch.cat(full_routes, dim=2).sort(-1).values
                routes = (a != b).any(-1)[0].sum(0).tolist()
            emit(kind="cachecheck", mode=mode, length=length, positions=list(range(start, ids.size(1))),
                 logit_mean=(full - cached).abs().mean().item(), logit_max=(full - cached).abs().max().item(),
                 nll_delta=delta.item(), argmax_matches=int((~mismatch).sum()), different_route_groups=routes,
                 mismatched_positions=(start + mismatch.nonzero().flatten()).tolist(),
                 full_margin_at_mismatch=(top2[:, 0] - top2[:, 1])[mismatch].tolist())


def counters(arms, args):
    """Expose separately replayable serving ranges to Nsight Compute."""
    for length in args.lengths:
        ids = prefill_tokens(length, 2, "cuda")
        for mode, arm in arms.items():
            # An untimed launch initializes allocator and library state ahead of the range.
            _, warm = arm.prefill(ids[:, :64], 65)
            arm.decode(ids[:, 64:65], warm)
            del warm
            torch.cuda.synchronize()
            marker = torch.cuda.nvtx.range_start(f"H1_{mode}_{length}_prefill")
            _, cache = arm.prefill(ids[:, :length], ids.size(1))
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_end(marker)
            marker = torch.cuda.nvtx.range_start(f"H1_{mode}_{length}_decode")
            arm.decode(ids[:, length:length + 1], cache)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_end(marker)
            del cache
            torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", choices=("quality", "facts", "profile", "precision", "cachecheck", "counters"), required=True)
    parser.add_argument("--ckpt", default=BASE)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--lengths", type=int, nargs="+", default=(1024, 4096, 8192, 16384))
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--facts", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--decode", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    if args.output is None and args.run != "counters":
        parser.error("--output is required except for the Nsight counter pass")
    if args.run == "counters" and args.device != "cuda":
        parser.error("the Nsight counter pass requires CUDA")
    if args.run == "facts" and "dense" not in args.modes:
        parser.error("fact probes require the paired dense control")
    args.budget = Budget()
    torch.set_num_threads(2)
    model, info = load_model(args.ckpt, args.device)
    if model.cfg.d_model != 384 or model.cfg.n_layers != 6:
        raise ValueError("the screen expects the historical 10M Base")
    model.to(torch.float32 if args.device == "cpu" or args.fp32 or args.run == "precision" else torch.float16)
    arms = {mode: FrozenGQA(model, mode, args.budget) for mode in args.modes}
    if args.run == "counters":
        counters(arms, args)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        def emit(**data):
            out.write(json.dumps(data, ensure_ascii=True, allow_nan=False) + "\n")
            out.flush()

        with open(args.ckpt, "rb") as f:
            checkpoint_hash = hashlib.file_digest(f, "sha256").hexdigest()
        emit(kind="metadata", run=args.run, checkpoint=args.ckpt, checkpoint_sha256=checkpoint_hash,
             checkpoint_info=info, budget=asdict(args.budget), layer_zero_based=arms["h1"].layer,
             device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu", torch=torch.__version__,
             dtype=str(model.embed.weight.dtype), lengths=args.lengths, seed=args.seed, data=DATA, sciq=SCIQ,
             tokenizer=TOKENIZER, windows=args.windows, facts=args.facts, repeats=args.repeats, decode=args.decode)
        if args.run == "precision":
            precision(model, args, emit)
        else:
            {"quality": quality, "facts": facts, "profile": profile, "cachecheck": cachecheck}[args.run](arms, args, emit)


if __name__ == "__main__":
    main()

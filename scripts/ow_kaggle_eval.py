"""Evaluate frozen matched OW endpoints inside the private Kaggle session."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from palimpsa.eval import _sequence_logprobs, val_loss
from palimpsa.model import Config, PalimpsaLM, ladder_config
from palimpsa.ordered_windows import OrderedWindow
from scripts.gqa7_pair import TRAIN_STEPS
from scripts.ow_kaggle import ARMS, DECAY_START, write_json
from scripts.ow_profile import serving


def choices(model, payload, device):
    result = {}
    for name, cases in payload.items():
        correct, normalized, predicted = 0, 0, []
        for first in range(0, len(cases), 4):
            group = cases[first:first + 4]
            ids = [ids for item in group for ids in item["ids"]]
            starts = [start for item in group for start in item["starts"]]
            values = _sequence_logprobs(model, ids, device, False, starts)
            for item in group:
                n = len(item["ids"])
                scores, values = values[:n], values[n:]
                pred = max(range(n), key=scores.__getitem__)
                norm_pred = max(range(n), key=lambda j: scores[j] / item["lengths"][j])
                correct += pred == item["gold"]
                normalized += norm_pred == item["gold"]
                predicted.append(norm_pred)
        result[name] = {"n": len(cases), "raw_correct": correct, "normalized_correct": normalized,
                        "normalized_predictions": predicted}
    return result


def edit_pair(module, args, mode):
    means_a, means_b, pair = args[0].chunk(3, -1)
    if mode == "zero":
        pair = torch.zeros_like(pair)
    elif mode == "reverse":
        pair = -pair
    else:
        pair = pair.roll(1, dims=0)  # swap among unrelated examples in non-singleton batches
    return (torch.cat((means_a, means_b, pair), dim=-1),)


def interventions(model, data, device, length, batch):
    from functools import partial
    mixers = [b.attn for b in model.blocks if isinstance(b.attn, OrderedWindow)]
    if not mixers:
        return {}
    modes = ("native", "zero", "shuffled") + (("reverse",) if mixers[0].sign == -1 else ())
    results = {}
    for mode in modes:
        with ExitStack() as hooks:
            if mode != "native":
                for mixer in mixers:
                    hook = mixer.wo.register_forward_pre_hook(partial(edit_pair, mode=mode))
                    hooks.callback(hook.remove)
            results[mode] = val_loss(model, data, seq_len=length, batch=batch, max_windows=16,
                                     device=device, amp=device == "cuda")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    frozen = json.loads(gzip.decompress(args.bench.read_bytes()))
    cases = {name: group[:2] if args.smoke else group for name, group in frozen["tasks"].items()}
    report = {"provenance": frozen["provenance"], "models": {}, "smoke": args.smoke,
              "nll_precision": "fp32" if args.smoke else "fp16 autocast", "choice_precision": "fp32"}
    device, length, expected = ("cpu", 16, 2) if args.smoke else ("cuda", 1024, TRAIN_STEPS)
    for arm in ARMS:
        checkpoint = torch.load(args.train / arm / "ckpt.pt", map_location="cpu", weights_only=True)
        config = ladder_config("10M", arm)
        if checkpoint["step"] != expected or Config(**checkpoint["config"]) != config:
            raise ValueError(f"{arm} endpoint step or config mismatch")
        settings = checkpoint["args"]
        if not args.smoke:
            required = {"seed": 1, "lr": .003, "warmup": 200, "decay_start": DECAY_START, "micro_batch": 16,
                        "global_batch_tokens": 32768, "weight_decay": .1, "clip": 1., "z_loss": .0001}
            if any(settings.get(k) != value for k, value in required.items()):
                raise ValueError(f"{arm} checkpoint uses a different study protocol")
        model = PalimpsaLM(config).to(device).eval()
        model.load_state_dict(checkpoint["model"])
        del checkpoint
        row = {"full_validation": val_loss(model, args.data, seq_len=length, batch=1 if args.smoke else 16,
                                           device=device, amp=not args.smoke),
               "choices": choices(model, cases, device),
               "pair_interventions": interventions(model, args.data, device, length, 4)}
        if not args.smoke:
            model.half()
            row["generation_profile"] = [serving(model, batch, prompt, 7, 20261130)
                                         for batch, prompt in ((1, 128), (1, 512), (1, 1008), (4, 512))]
        report["models"][arm] = row
        write_json(args.out, report)
        print(f"OW_EVAL {arm} {json.dumps(row['full_validation'])}", flush=True)
        del model
        if not args.smoke:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

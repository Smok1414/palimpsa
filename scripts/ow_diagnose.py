"""Frozen diagnostics for OW v17 and its historical Base controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from palimpsa.loader import DOMAINS, EOS_ID, doc_ids, token_path, val_windows
from palimpsa.model import Config, PalimpsaLM, ladder_config
from palimpsa.ordered_windows import OrderedWindow
from palimpsa.symbolic import attend
from scripts.gqa7_pair import TARGET_TOKENS, TOKEN_HASHES, TRAIN_STEPS, kaggle_data
from scripts.ow_kaggle import ARMS, DECAY_START

V17_TOKENIZER_SHA256 = "cbc1e52e96a180103432fa174ba10965cdf2cdcd0d9862c8adaf0f61f4c5870a"


def load_model(args, arm):
    path = args.train / arm / "ckpt.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ladder_config("10M", arm)
    expected = {"seed": 1, "lr": .003, "warmup": 200, "decay_start": DECAY_START,
                "steps": TRAIN_STEPS, "seq_len": 1024, "micro_batch": 16, "global_batch_tokens": 32768,
                "weight_decay": .1, "clip": 1., "z_loss": .0001}
    if cfg != Config(**ckpt["config"]) or ckpt["step"] != (2 if args.smoke else TRAIN_STEPS):
        raise ValueError(f"Unexpected endpoint step or geometry in {path}")
    if not args.smoke and any(ckpt["args"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected training protocol in {path}")
    model = PalimpsaLM(cfg)
    model.load_state_dict(ckpt["model"])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = {"sha256": digest, "step": ckpt["step"], "source": str(path)}
    return model.to(args.device).eval(), meta


def attach(stack, handle):
    stack.callback(handle.remove)


def sample(x):
    return x[:, ::8].flatten(0, 1).float().cpu()


class NativeCapture:
    def __init__(self, model, stack):
        self.layers = [defaultdict(list) for _ in model.blocks]
        for row, block in zip(self.layers, model.blocks):
            attach(stack, block.register_forward_pre_hook(self.input_hook(row)))
            attach(stack, block.norm2.register_forward_pre_hook(self.after_mixer_hook(row)))
            attach(stack, block.register_forward_hook(self.output_hook(row)))
            if isinstance(block.attn, OrderedWindow):
                fix_observer(stack, block.attn, self.pair_observer(row))
                attach(stack, block.attn.wo.register_forward_hook(self.pair_readout_hook(row)))

    @staticmethod
    def input_hook(row):
        def hook(module, args):
            row["input"].append(sample(args[0]))
        return hook

    @staticmethod
    def after_mixer_hook(row):
        def hook(module, args):
            row["after_mixer"].append(sample(args[0]))
        return hook

    @staticmethod
    def output_hook(row):
        def hook(module, args, output):
            row["output"].append(sample(output))
        return hook

    @staticmethod
    def pair_observer(row):
        def observe(raw, count, gate, features):
            row["raw_normalized"].append(sample(raw / count))
            row["gate"].append(sample(gate))
            row["features"].append(sample(features))
        return observe

    @staticmethod
    def pair_readout_hook(row):
        def hook(module, args, output):
            pair = sample(args[0]).chunk(3, -1)[2]
            weight = module.weight.detach()[:, -pair.shape[1]:].float().cpu()
            row["pair_write"].append(F.linear(pair, weight).square().mean().reshape(1))
            row["full_write"].append(sample(output).square().mean().reshape(1))
        return hook

    def report(self, width, length):
        reports, outputs = {}, {}
        for i, row in enumerate(self.layers, 1):
            inputs, mixed, final = (torch.cat(row[f]) for f in ("input", "after_mixer", "output"))
            mixer_update = mixed - inputs
            info = {"input_to_mixer_residual_cka": cka(inputs, mixed), "input_to_output_cka": cka(inputs, final),
                    "mixer_update_over_input_rms": rms(mixer_update) / rms(inputs),
                    "mlp_update_over_input_rms": rms(final - mixed) / rms(mixed)}
            if "features" in row:
                gate = torch.cat(row["gate"])
                a, b, pair = torch.cat(row["features"]).chunk(3, -1)
                raw = torch.cat(row["raw_normalized"]).abs()
                position = torch.arange(0, length, 8).repeat(raw.shape[0] // len(range(0, length, 8)))
                full = position >= width - 1
                saturated = raw >= 9
                derivative = (1 + raw).reciprocal().square()
                info["pair"] = {
                    "p99_abs_raw_over_count": torch.quantile(raw.flatten(), .99).item(),
                    "saturated_fraction": saturated.float().mean().item(),
                    "saturated_full_windows_fraction": saturated[full].float().mean().item() if full.any() else None,
                    "lane_saturation_fraction_p90": torch.quantile(saturated.float().mean(0), .9).item(),
                    "mean_softsign_derivative": derivative.mean().item(),
                    "mean_gated_softsign_derivative": (gate * derivative).mean().item(),
                    "gate_mean": gate.mean().item(), "gate_below_point1": (gate < .1).float().mean().item(),
                    "gate_above_point9": (gate > .9).float().mean().item(),
                    "mean_a_rms": rms(a), "mean_b_rms": rms(b), "pair_rms": rms(pair),
                    "projected_pair_over_full_mixer_rms": (
                        torch.cat(row["pair_write"]).mean() / torch.cat(row["full_write"]).mean()).sqrt().item(),
                }
            reports[str(i)] = info
            outputs[str(i)] = (final, mixer_update)
        return reports, outputs


def rms(x):
    return x.square().mean().sqrt().item()


def cka(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return ((x.T @ y).norm().square() / ((x.T @ x).norm() * (y.T @ y).norm())).item()


def fix_observer(stack, mixer, observer):
    stack.callback(setattr, mixer, "observe", mixer.observe)
    mixer.observe = observer


def edit_readout(mode, scale, state):
    def hook(module, args):
        a, b, pair = args[0].chunk(3, -1)
        if mode in ("zero_a", "zero_means"):
            a = torch.zeros_like(a)
        if mode in ("zero_b", "zero_means"):
            b = torch.zeros_like(b)
        if mode == "zero_pair":
            pair = torch.zeros_like(pair)
        if mode == "flip_pair":
            pair = -pair
        if mode == "permute_pair":
            pair = pair.roll(1, dims=0)
        if mode in ("permute_raw_keep_gate", "raw_scale", "raw_scale_match_rms"):
            raw, count, gate = state[0]
            z = raw / count
            edited = z.roll(1, dims=0) if mode == "permute_raw_keep_gate" else z * scale
            changed = gate * F.softsign(edited)
            if mode == "raw_scale_match_rms":
                original_rms = (gate * F.softsign(z)).square().mean((0, 1)).sqrt()
                changed_rms = changed.square().mean((0, 1)).sqrt()
                changed = changed * (original_rms / changed_rms.clamp_min(1e-12))
            pair = changed.to(pair.dtype)
        return (torch.cat((a, b, pair), dim=-1),)
    return hook


def add_intervention(stack, model, layer, mode, scale=1.):
    for i, block in enumerate(model.blocks, 1):
        mixer = block.attn
        if not isinstance(mixer, OrderedWindow) or layer not in (None, i):
            continue
        state = []
        if mode in ("permute_raw_keep_gate", "raw_scale", "raw_scale_match_rms"):
            def observe(raw, count, gate, features, state=state):
                state[:] = [(raw, count, gate)]
            fix_observer(stack, mixer, observe)
        attach(stack, mixer.wo.register_forward_pre_hook(edit_readout(mode, scale, state)))


def restrict_gqa(stack, model, layers, width, uniform):
    """Keep the trained Base projections, editing only which keys compete and their weights."""
    def masked_forward(mixer):
        def forward(x, ctx):
            q, k, v = mixer.project(x, ctx)
            k, v = mixer.expand_kv(k, v)
            length = x.shape[1]
            positions = torch.arange(length, device=x.device)
            distance = positions[:, None] - positions[None, :]
            keep = (distance >= 0) & (distance < width)
            bias = torch.zeros_like(distance, dtype=q.dtype).masked_fill(~keep, float("-inf"))
            q = torch.zeros_like(q) if uniform else q
            update = attend(q, k, v, bias, mixer.cfg.attn_impl)
            return mixer.wo(update.transpose(1, 2).reshape_as(x))
        return forward

    for i in layers:
        mixer = model.blocks[i - 1].attn
        stack.callback(delattr, mixer, "forward")
        mixer.forward = masked_forward(mixer)


def base_context_controls(args, model, x, y, native, classes):
    """Frozen GQA span and weighting controls on the block indices used by OW v17."""
    width = model.cfg.ow_window
    layers = (2, 4, 6)  # OW v17 block indices, one-based.
    masks = sequence_masks(x, y, width)
    masks.update({f"token_{name}": classes[y] == name for name in np.unique(classes)})

    def compare(selected, span, uniform=False):
        changed, _ = evaluate(args, model, x, y, lambda stack: restrict_gqa(stack, model, selected, span, uniform))
        return changed - native

    identity = compare(layers, x.shape[1])
    identity_max = float(np.abs(identity).max())
    if identity_max > .002:
        raise RuntimeError(f"Explicit causal mask moved Base NLL by up to {identity_max:.4f} nat")
    limited = compare(layers, width)
    uniform = compare(layers, width, uniform=True)
    edits = {"span_all": limited, "uniform_vs_same_span": uniform - limited}
    for i in layers:
        limited = compare((i,), width)
        edits[f"span_layer_{i}"] = limited
        edits[f"uniform_vs_same_span_layer_{i}"] = compare((i,), width, uniform=True) - limited
    return {"layers": layers, "width": width, "explicit_causal_identity_max_abs_nll": identity_max,
            "contrasts": {name: gaps(delta, x, y, masks, classes, model.cfg.vocab, args.start_window)
                          for name, delta in edits.items()}}


@torch.inference_mode()
def evaluate(args, model, x, y, setup=None, *, suffix=None):
    result = []
    with ExitStack() as stack:
        capture = setup(stack) if setup else None
        for start in range(0, len(x), args.batch):
            x_np, y_np = x[start:start + args.batch], y[start:start + args.batch]
            if suffix:
                x_np, y_np = x_np[:, -suffix:], y_np[:, -suffix:]
            inputs = torch.from_numpy(x_np).to(args.device)
            docs = torch.from_numpy(doc_ids(x_np)).to(args.device)
            targets = torch.from_numpy(y_np).to(args.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.device == "cuda"):
                logits = model(inputs, docs, last_only=suffix is not None)
            if suffix:
                targets = targets[:, -1:]
            flat = logits.flatten(0, 1)
            loss = torch.cat([F.cross_entropy(flat[i:i + 512].float(), targets.flatten()[i:i + 512],
                                              reduction="none") for i in range(0, len(flat), 512)])
            result.append(loss.reshape_as(targets).cpu().numpy())
    return np.concatenate(result), capture


def paired(delta, mask):
    counts = mask.sum(axis=1)
    sums = np.where(mask, delta, 0.).sum(axis=1, dtype=np.float64)
    n = counts.sum()
    if not n:
        return {"n": 0}
    boundaries = np.arange(0, len(counts), 4)
    cs, ss = np.add.reduceat(counts, boundaries), np.add.reduceat(sums, boundaries)
    boot = np.random.default_rng(20261201).integers(len(cs), size=(1000, len(cs)))
    boot_n = cs[boot].sum(axis=1)
    means = ss[boot].sum(axis=1)[boot_n > 0] / boot_n[boot_n > 0]
    return {"n": int(n), "mean": float(sums.sum() / n),
            "bootstrap95": np.quantile(means, [.025, .975]).tolist() if (cs > 0).sum() >= 4 else None}


def sequence_masks(x, y, width):
    age = np.zeros_like(x)
    repeat = np.full_like(x, -1)
    for row, (inputs, targets) in enumerate(zip(x, y)):
        seen, begin = {}, 0
        for i, (token, target) in enumerate(zip(inputs, targets)):
            if i and inputs[i - 1] == EOS_ID:
                seen, begin = {}, i
            seen[token] = i
            if target != EOS_ID and target in seen:
                repeat[row, i] = i - seen[target]
            age[row, i] = i - begin
    return {"all": np.ones_like(x, dtype=bool), "eos_target": y == EOS_ID,
            "near_boundary_or_row_start": age < 16, "at_least_window_tokens_in_row_current_doc": age >= width - 1,
            "repeat_1_to_16": (repeat >= 0) & (repeat < 16),
            "repeat_17_to_window": (repeat >= 16) & (repeat < width),
            "repeat_beyond_window": repeat >= width,
            "unseen_in_row_current_doc": (repeat < 0) & (y != EOS_ID)}


def token_classes(path, vocab):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    if tok.get_vocab_size() != vocab or tok.id_to_token(EOS_ID) is None:
        raise ValueError("Unexpected tokenizer vocabulary")
    classes = []
    for i in range(vocab):
        s = tok.decode([i], skip_special_tokens=False)
        plain = s.strip()
        if i == EOS_ID:
            name = "eos"
        elif not plain:
            name = "whitespace"
        elif plain.isdecimal():
            name = "digits"
        elif plain.isalpha():
            name = "letters"
        elif plain.isascii() and all(not c.isalnum() for c in plain):
            name = "ascii_punctuation_or_operator"
        else:
            name = "mixed_or_byte_fragment"
        classes.append(name)
    return np.array(classes)


def gaps(delta, x, y, masks, classes, vocab, first_window):
    mask_results = {name: paired(delta, mask) for name, mask in masks.items()}
    n = np.bincount(y.ravel(), minlength=vocab)
    s = np.bincount(y.ravel(), weights=delta.ravel(), minlength=vocab)
    eligible = np.flatnonzero(n >= 32)
    token_rows = sorted(eligible, key=lambda i: s[i] / n[i], reverse=True)[:20]
    burden_rows = sorted(eligible, key=lambda i: s[i], reverse=True)[:20]

    def tokens(ids):
        return [{"id": int(i), "n": int(n[i]), "mean": float(s[i] / n[i]),
                 "contribution_to_mean": float(s[i] / y.size), "class": str(classes[i])} for i in ids]

    worst = np.argsort(-delta.mean(axis=1))[:10]
    return {"strata": mask_results, "largest_mean_token_gaps": tokens(token_rows),
            "largest_contributions_to_mean": tokens(burden_rows),
            "worst_windows": [{"index": first_window + int(i), "mean": float(delta[i].mean()),
                               "input_eos": int((x[i] == EOS_ID).sum())} for i in worst]}


def run_domain(args, domain, x, y, report, classes):
    native = {}
    base_states = None
    for arm in ARMS:
        print(f"{domain} {arm}", flush=True)
        model, meta = load_model(args, arm)
        vocab, width = model.cfg.vocab, model.cfg.ow_window
        if arm not in report["checkpoints"]:
            report["checkpoints"][arm] = meta
        losses, capture = evaluate(args, model, x, y, lambda stack: NativeCapture(model, stack))
        native[arm] = losses
        layers, states = capture.report(width, x.shape[1])
        if base_states is None:
            base_states = states
        for layer, values in layers.items():
            base_output, base_update = base_states[layer]
            output, update = states[layer]
            values["output_cka_with_base_same_depth"] = cka(base_output, output)
            values["mixer_update_cka_with_base_same_depth"] = cka(base_update, update)
            if int(layer) > 1:
                values["mixer_update_cka_with_previous_block"] = cka(states[str(int(layer) - 1)][1], update)
        row = {"native_nll": float(losses.mean(dtype=np.float64)), "layers": layers}
        report["domains"][domain][arm] = row
        if x.shape[1] > width:
            row["suffix_removal_last_target"] = {}
            for length in (width, width // 4):
                restricted, _ = evaluate(args, model, x, y, suffix=length)
                delta = restricted - losses[:, -1:]
                row["suffix_removal_last_target"][str(length)] = paired(delta, np.ones_like(delta, dtype=bool))
        if arm == "base":
            if x.shape[1] > width:
                row["gqa_context_controls"] = base_context_controls(args, model, x, y, losses, classes)
            continue
        seq_masks = sequence_masks(x, y, width)
        lex_masks = {f"token_{name}": classes[y] == name for name in np.unique(classes)}
        row["vs_base"] = gaps(losses - native["base"], x, y, {**seq_masks, **lex_masks},
                              classes, vocab, args.start_window)
        row["interventions"] = {}
        modes = [(None, "identity", 1.), (None, "raw_scale", 1.), (None, "raw_scale", 1. / 16),
                 (None, "raw_scale", .25), (None, "raw_scale_match_rms", 1. / 16),
                 (None, "raw_scale_match_rms", .25), (None, "zero_a", 1.), (None, "zero_b", 1.)]
        for layer in (None, *(i for i, b in enumerate(model.blocks, 1) if isinstance(b.attn, OrderedWindow))):
            for mode in ("zero_pair", "zero_means", "permute_pair", "permute_raw_keep_gate"):
                modes.append((layer, mode, 1.))
            if arm == "ow_signed":
                modes.append((layer, "flip_pair", 1.))
            else:
                modes.append((layer, "raw_scale", 1. / 16))
        for layer, mode, scale in modes:
            name = f"{layer or 'all'}:{mode}:{scale:g}"
            if name in row["interventions"]:
                continue
            changed, _ = evaluate(args, model, x, y, lambda stack: add_intervention(stack, model, layer, mode, scale))
            delta = changed - losses
            if (mode == "identity" or (mode == "raw_scale" and scale == 1.)) and np.abs(delta).max() > .002:
                raise RuntimeError(f"Identity control moved NLL in {arm} {domain}: {name}")
            row["interventions"][name] = {group: paired(delta, mask) for group, mask in seq_masks.items()}
        if arm == "ow_symmetric":
            report["domains"][domain]["signed_minus_symmetric"] = gaps(
                native["ow_signed"] - losses, x, y, {**seq_masks, **lex_masks}, classes, vocab, args.start_window)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    checkpoints = p.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--train", type=Path, help="parent of base/ow_signed/ow_symmetric checkpoints")
    checkpoints.add_argument("--historical-base", type=Path, help="local trained 10M Base for GQA controls only")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--windows", type=int, default=64)
    p.add_argument("--start-window", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-context", type=int, default=16)
    args = p.parse_args()
    if args.out.exists() or args.batch < 2 or args.windows < args.batch or args.windows % args.batch:
        p.error("Use a fresh output file and at least two rows per batch; windows must be a multiple of batch.")
    if args.start_window < 0 or not 1 <= args.smoke_context <= 1024:
        p.error("Use a nonnegative window offset and a smoke context within [1, 1024].")
    if args.historical_base and args.smoke:
        p.error("Historical Base and OW smoke are separate modes.")
    digest = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    if digest != V17_TOKENIZER_SHA256:
        p.error("Tokenizer digest differs from the frozen v17 tokenizer.")
    reference = None
    train_targets = 64 if args.smoke else TARGET_TOKENS
    if args.historical_base:
        for domain in DOMAINS:
            with token_path(args.data, domain, "val.bin").open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != TOKEN_HASHES[f"{domain}_val.bin"]:
                    p.error(f"Validation digest differs from the frozen v17 split for {domain}.")
        ckpt = torch.load(args.historical_base, map_location="cpu", weights_only=True)
        cfg = ladder_config("10M", "base")
        if Config(**ckpt["config"]) != cfg or ckpt["step"] < 1:
            p.error("Historical Base must be a trained 10M Base checkpoint.")
        reference = PalimpsaLM(cfg)
        reference.load_state_dict(ckpt["model"])
        reference = reference.to(args.device).eval()
        train_fields = ("seed", "seq_len", "micro_batch", "global_batch_tokens", "steps", "decay_start", "lr")
        train_targets = ckpt["step"] * ckpt["args"]["global_batch_tokens"]
        with args.historical_base.open("rb") as stream:
            base_meta = {"source": str(args.historical_base), "step": ckpt["step"],
                         "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                         "settings": {k: ckpt["args"][k] for k in train_fields}}
        del ckpt
    elif not args.smoke:
        args.data = kaggle_data(args.data)
    torch.set_num_threads(2)
    length = args.smoke_context if args.smoke else 1024
    classes = token_classes(args.tokenizer, 32000)
    report = {"smoke": args.smoke, "precision": "fp16_autocast" if args.device == "cuda" else "fp32",
              "torch": str(torch.__version__), "windows_per_domain": args.windows,
              "first_window": args.start_window, "context": length,
              "batch": args.batch, "presented_train_targets": train_targets,
              "tokenizer_sha256": digest,
              "checkpoints": {}, "domains": {domain: {} for domain in DOMAINS}}
    if reference is not None:
        report["checkpoints"]["historical_base"] = base_meta
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        x, y = val_windows(args.data, domain, length, args.start_window + args.windows)
        x, y = x[args.start_window:], y[args.start_window:]
        if len(x) != args.windows:
            raise ValueError(f"Insufficient validation windows for {domain}")
        if reference is None:
            run_domain(args, domain, x, y, report, classes)
        else:
            print(f"{domain} historical Base", flush=True)
            native, _ = evaluate(args, reference, x, y)
            report["domains"][domain] = {"native_nll": float(native.mean(dtype=np.float64)),
                                        **base_context_controls(args, reference, x, y, native, classes)}
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()

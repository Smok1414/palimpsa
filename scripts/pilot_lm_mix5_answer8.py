"""Compare eightfold answer-token CE with the saved 5% mixed-data pilot."""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import pilot_lm_mix5 as pilot
from palimpsa.loader import DOMAINS, EOS_ID

OUT = pilot.ROOT / "runs/local_10m/lm_mix5_answer8"
FRESH_SEED = 925617
FRESH_FORMS = {
    "statement": " In the records, {key} appears with the value",
    "question": " Which entry is stored for {key} alongside the other keys?",
}
BOOTSTRAP_SEED = 541207


def verify_mask(batches, mask, tok):
    control, mixed = batches["control"], batches["mix5"]
    replaced = (control != mixed).any(axis=-1)
    assert (replaced.sum(axis=1) == 1).all()
    assert not mask[~replaced].any()
    # Reassemble the packed stream from shifted targets and independently locate answers from EOS.
    windows = mixed[replaced]
    assert np.array_equal(windows[1:, 0], windows[:-1, -1])
    packed = np.r_[windows[0, 0], windows[:, 1:].ravel()]
    boundaries = np.flatnonzero(packed == EOS_ID)
    assert boundaries[0] == 0
    expected = boundaries[1:] - 1
    np.testing.assert_array_equal(np.flatnonzero(mask[replaced].ravel()) + 1, expected)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        records, query = tok.decode(packed[start+1:end].tolist()).rsplit(";", 1)
        matches = []
        for template in pilot.TRAIN_FORMS:
            pattern = re.escape(template).replace(r"\{key\}", r"([a-z]+)")
            pattern = pattern.replace(r"\{gap\}", "(?:" + "|".join(map(re.escape, pilot.GAPS)) + ")")
            matches.extend(re.findall(pattern + r" ([a-z]+)$", query))
        assert len(matches) == 1
        key, answer = matches[0]
        table = dict(re.findall(r"([a-z]+) [=:] ([a-z]+)", records))
        assert table[key] == answer and tok.encode(" " + answer).ids == [packed[end-1]]
    full = boundaries[:-1] >= ((boundaries[1:] - 2) // pilot.LENGTH) * pilot.LENGTH
    return dict(verified_answer_labels=len(expected), exact_mask_sha256=pilot.array_hash(mask),
                targets_with_full_prompt=int(full.sum()),
                spans_per_update=np.bincount(mask.sum(axis=(1,2))).tolist())


def verify_loss():
    rng = torch.Generator().manual_seed(382914)
    logits = torch.randn(pilot.WINDOWS, pilot.LENGTH, 13, generator=rng, dtype=torch.float64).requires_grad_()
    labels = torch.randint(13, logits.shape[:2], generator=rng)
    weights = torch.ones_like(labels, dtype=logits.dtype)
    weights[4, :5] = 8
    update_weight = weights.sum().item()
    actual = sum(pilot.weighted_micro_loss(x, y, (w.ravel() == 8).nonzero(as_tuple=True)[0], update_weight)
                 for x, y, w in zip(logits.split(4), labels.split(4), weights.split(4)))
    ce = F.cross_entropy(logits.flatten(0, 1), labels.ravel(), reduction="none").reshape_as(labels)
    expected = (weights * ce).sum()/update_weight + 1e-4 * logits.logsumexp(-1).square().mean()
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    grad, = torch.autograd.grad(actual, logits)
    ref_grad, = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(grad, ref_grad, rtol=1e-12, atol=1e-12)
    return dict(loss_error=float((actual - expected).detach().abs()),
                max_gradient_error=float((grad - ref_grad).abs().max()))


def compare(success, n):
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(5000, n))
    result = {}
    for ref in ("native", "control", "mix5"):
        delta = {k:v.astype(int)-success[ref][k] for k,v in success["answer8"].items()}
        delta["mean"] = np.mean(list(delta.values()), axis=0)
        result[ref] = {
            k: dict(delta_pp=float(v.mean()*100), ci95_pp=(100*np.quantile(v[indices].mean(1), [.025,.975])).tolist(),
                    layouts_improved=int((v>0).sum()), layouts_worsened=int((v<0).sum()))
            for k,v in delta.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    tag = "smoke" if args.smoke else "full"
    base, out = pilot.OUT / tag, OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads((base / "summary.json").read_text(encoding="utf8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != ref["device"]:
        raise RuntimeError(f"Original evaluation used {ref['device']}. Use the same device for this comparison.")
    torch.set_num_threads(2)
    torch.manual_seed(10493)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = Tokenizer.from_file(str(pilot.ROOT / "data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens = True
    n, nval, micro, steps = ref["pairs"], ref["validation_windows"], ref["micro"], ref["train_data"]["steps"]
    batches, audit, mask = pilot.make_train_data(tok, steps, ref["train_data"]["source_seed"])
    assert audit == ref["train_data"]
    mask_audit = verify_mask(batches, mask, tok)
    assert mask_audit["verified_answer_labels"] == audit["in_stream_answer_targets"]
    if not args.smoke:
        assert mask_audit["verified_answer_labels"] == 1051
    previous, previous_audit = pilot.make_holdout(tok, n, ref["seed"], out/"previous.jsonl")
    assert pilot.file_hash(out/"previous.jsonl") == ref["holdout_sha256"]
    fresh, fresh_audit = pilot.make_holdout(tok, n, 925619 if args.smoke else FRESH_SEED,
                                          out/"fresh.jsonl", FRESH_FORMS)
    assert {r["prompt_a"].rsplit(";",1)[0] for r in next(iter(previous.values()))}.isdisjoint(
        r["prompt_a"].rsplit(";",1)[0] for r in next(iter(fresh.values())))
    report = dict(device=device, hardware=ref["hardware"], smoke=args.smoke, n=n, validation_windows=nval,
                  micro=micro, data=audit, mask=mask_audit, loss_check=verify_loss(),
                  parent_sha256=pilot.file_hash(pilot.PARENT), protocol_sha256=pilot.file_hash(OUT/"protocol.md"),
                  holdouts={name: dict(sha256=pilot.file_hash(out/f"{name}.jsonl"), audit=info)
                            for name,info in (("previous",previous_audit),("fresh",fresh_audit))})
    assert report["parent_sha256"] == ref["parent_sha256"]
    paths = dict(native=pilot.PARENT, control=base/"control.pt", mix5=base/"mix5.pt", answer8=out/"answer8.pt")
    for name in ("native", "control", "mix5"):
        assert pilot.file_hash(paths[name]) == ref["measurements"][name]["checkpoint_sha256"]
    pilot.write_json(out/"design.json", report)
    np.save(out/"answer_mask.npy", mask, allow_pickle=False)
    print("Data and holdouts frozen; masked labels and weighted loss verified.", flush=True)
    start = time.monotonic()
    report["training"] = pilot.train_arm(batches["mix5"], "answer8", ref["parent_sha256"], audit["mix5_sha256"],
                                        micro, paths["answer8"], device, answer_mask=mask)
    report["measurements"], flags, logits = {}, {"previous":{},"fresh":{}}, {}
    for name,path in paths.items():
        merged = {f"{set_name}_{k}":v for set_name, cases in (("previous",previous),("fresh",fresh))
                  for k,v in cases.items()}
        data, hits, scores = pilot.evaluate(path, merged, device, nval)
        measurements = report["measurements"][name] = dict(checkpoint_sha256=pilot.file_hash(path),
                                                            validation=data["validation"])
        for set_name, cases in (("previous",previous),("fresh",fresh)):
            measurements[set_name] = {k:data["binding"][f"{set_name}_{k}"] for k in cases}
            flags[set_name][name] = {k:hits[f"{set_name}_{k}"] for k in cases}
            logits.update({f"{name}_{set_name}_{k}":scores[f"{set_name}_{k}"] for k in cases})
        if name != "answer8":
            assert measurements["previous"] == ref["measurements"][name]["binding"]
            for domain in (*DOMAINS,"macro"):
                assert abs(data["validation"][domain]-ref["measurements"][name]["validation"][domain]) < 1e-5
        print(name, measurements["fresh"], measurements["validation"], flush=True)
    np.savez_compressed(out/"logits.npz", **logits)
    report["contrasts"] = {name:compare(hits,n) for name,hits in flags.items()}
    measures = report["measurements"]
    report["nll_deltas"] = {ref_name:{d:measures["answer8"]["validation"][d]-measures[ref_name]["validation"][d]
                                    for d in (*DOMAINS,"macro")} for ref_name in ("native","control","mix5")}
    primary = report["contrasts"]["fresh"]["control"]["mean"]
    binding_ok = primary["delta_pp"] >= 5 and primary["ci95_pp"][0] > 0
    nll_ok = all(report["nll_deltas"][k][d]<=.005 for k in ("native","control") for d in DOMAINS)
    report["gate"] = dict(binding=binding_ok, nll=nll_ok,
                          verdict="smoke only" if args.smoke else ("GO" if binding_ok and nll_ok else "NO-GO"))
    report["seconds_after_setup"] = time.monotonic() - start
    assert pilot.file_hash(pilot.PARENT) == report["parent_sha256"]
    pilot.write_json(out/"summary.json", report)
    print(report["gate"], flush=True)


if __name__ == "__main__":
    main()

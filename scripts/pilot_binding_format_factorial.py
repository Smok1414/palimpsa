"""Compare format diversification on Base and A3 with a balanced training schedule."""
import json

import numpy as np
import torch
from tokenizers import Tokenizer

import pilot_binding_format_training as pilot
from palimpsa.eval import val_loss

ROOT = pilot.ROOT
OUT = pilot.OUT.parent / "format_training_factorial"
TEST_SEED = 319867
VAL_WINDOWS = 256
QUERIES = ("statement", "question")


def save_weights(model, path):
    source = torch.load(path, map_location="cpu", weights_only=True)
    output = OUT / f"{path.parent.name}_{model.branch}.pt"
    temporary = output.with_suffix(".tmp")
    torch.save({
        "model": {name: p.cpu() for name, p in model.state_dict().items()},
        "config": source["config"], "step": source["step"],
        "pilot_steps": pilot.STEPS, "pilot_format": model.branch,
    }, temporary)
    temporary.replace(output)


def main():
    torch.manual_seed(123)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(ROOT / "data/tokenizer/tokenizer.json"))
    pairs = [pilot.bench.make_pair(TEST_SEED, i) for i in range(1000)]
    datasets = {name: [pilot.heldout(p, name, tok) for p in pairs] for name in QUERIES}
    for examples in datasets.values():
        pilot.check_zero(examples)
    for fmt in pilot.formats.FORMATS:
        datasets[fmt] = [pilot.formats.make_case(p, "new", fmt, tok) for p in pairs]
    report = dict(device=device, test_seed=TEST_SEED, lr=pilot.LR, steps=pilot.STEPS,
                  validation_windows_per_domain=VAL_WINDOWS, branches={})
    outcomes = {}

    def save():
        (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    for arch, dirname in (("Base", "B_d435"), ("A3", "A3_ell_rope")):
        path = ROOT / "runs/local_10m" / dirname / "ckpt.pt"
        for branch in ("initial", "matched", "independent"):
            model = pilot.load_checkpoint(path, device)
            model.branch = branch
            label = f"{arch}_{branch}"
            meta = {}
            if branch != "initial":
                meta = pilot.train(model, tok, device, branch == "independent", balanced=True)
                assert meta["tokens"] == 354606
                for fmt, count in meta["formats"].items():
                    if count:
                        gold = meta["gold_counts"][fmt]
                        assert len(gold["a"]) == len(gold["b"]) == 16
                        assert set(gold["a"].values()) == {count // 16}
                save_weights(model, path)
            scores = pilot.evaluate(model.eval(), datasets, device)
            outcomes[label] = {name: correct for name, (correct, _) in scores.items()}
            result = dict(training=meta, binding={
                name: dict(pair=float(correct.mean()), individual=acc)
                for name, (correct, acc) in scores.items()})
            report["branches"][label] = result
            save()
            print(label, result["binding"], flush=True)
            result["validation"] = val_loss(model, ROOT / "data/tokens", batch=4,
                                            max_windows=VAL_WINDOWS, device=device, amp=(device == "cuda"))
            save()
            print(label, result["validation"], flush=True)
            del model

    differences = {}
    for arch in ("Base", "A3"):
        more = outcomes[f"{arch}_independent"]
        less = outcomes[f"{arch}_matched"]
        differences[arch] = {name: more[name].astype(int) - less[name] for name in datasets}
    differences["A3_minus_Base"] = {
        name: differences["A3"][name] - differences["Base"][name] for name in datasets}
    indices = np.random.default_rng(TEST_SEED).integers(len(pairs), size=(4000, len(pairs)))
    report["contrasts"] = {}
    for label, deltas in differences.items():
        deltas["heldout_mean"] = np.mean([deltas[name] for name in QUERIES], axis=0)
        report["contrasts"][label] = {
            name: dict(delta=float(delta.mean()), ci95=np.quantile(delta[indices].mean(1), [.025, .975]).tolist())
            for name, delta in deltas.items()
        }
    save()


if __name__ == "__main__":
    main()

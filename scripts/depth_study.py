"""Frozen development selection and held-out depth recurrence diagnostic."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from palimpsa.depth_recurrence import FrozenDepth, schedules
from palimpsa.eval import load_checkpoint

OUT = ROOT / "runs/depth_recurrence_20261205"
MODELS = ("B_1300", "S_1300", "A2_symA_rope", "A3_ell_rope")
DOMAINS = ("web", "code", "math")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", "utf8")
    tmp.replace(path)


def get(name):
    return json.loads((OUT / name).read_text("utf8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup():
    torch.set_num_threads(4)
    torch.manual_seed(19073)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def documents():
    rng = np.random.default_rng(729011)
    splits = {"development": {}, "final": {}}
    seen = set()
    for domain in DOMAINS:
        folder = ROOT / "data/tokens" / domain
        stream = np.memmap(folder / "val.bin", dtype=np.uint16, mode="r")
        starts = np.append(np.load(folder / "val_offsets.npy"), len(stream))
        eligible = rng.permutation(np.where(np.diff(starts) >= 131)[0])
        cursor = iter(eligible)
        for split, size in (("development", 8), ("final", 48)):
            docs = []
            while len(docs) < size:
                doc = next(cursor)
                pos = int(starts[doc])
                seq = stream[pos:pos+129]
                key = sha_bytes(seq[:64].tobytes())
                if key in seen:
                    continue
                seen.add(key)
                docs.append({"document": int(doc), "start": pos, "prefix_hash": key})
            splits[split][domain] = docs
    return splits


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def tensors(split, domain):
    coords = get("split.json")[split][domain]
    stream = np.memmap(ROOT / "data/tokens" / domain / "val.bin", dtype=np.uint16, mode="r")
    length = 65 if split == "development" else 129
    return torch.tensor(np.stack([stream[r["start"]:r["start"]+length] for r in coords]).astype("int64"), device=DEVICE)


def nll(reader, batches, trace=False):
    losses, stats = {}, {}
    for domain, samples in batches.items():
        values = []
        for j, slab in enumerate(samples.split(4)):
            history = [] if trace and j == 0 else None
            h = reader.hidden(slab[:, :-1], history)
            logits = reader.head(h)
            ce = F.cross_entropy(logits.flatten(0, 1), slab[:, 1:].flatten(), reduction="none")
            values.extend(ce.reshape(slab.size(0), -1).mean(1).tolist())
            if history is not None:
                stats[domain] = torch.stack(history).tolist()
        losses[domain] = values
    macro = float(np.mean([np.mean(v) for v in losses.values()]))
    if not np.isfinite(macro):
        raise ValueError("nonfinite loss")
    return dict(macro=macro, documents=losses, hidden=stats)


def check(reader):
    ids = torch.tensor([[0, 11, 12, 11, 12, 14, 11, 12, 15, 20, 11, 12],
                        [0, 10, 20, 20, 10, 20, 10, 20, 30, 20, 30, 20]], device=DEVICE)
    full = reader(ids)
    changed = ids.clone()
    changed[:, 7:] += 1
    future = (reader(changed)[:, :7] - full[:, :7]).abs().max().item()
    logits, cache = reader.prefill(ids[:, :5], ids.size(1))
    errors = [(logits-full[:, 4:5]).abs().max().item()]
    ptrs = [t.data_ptr() for layer in cache.layers for t in layer if t is not None]
    assert len(set(ptrs)) == len(ptrs)
    for j in range(5, ids.size(1)):
        logits = reader.append(ids[:, j:j+1], cache)
        errors.append((logits-full[:, j:j+1]).abs().max().item())
        torch.testing.assert_close(logits, full[:, j:j+1], atol=4e-3, rtol=3e-4)
    assert future < 1e-4, future
    return dict(future_max=future, cache_max=max(errors), nonaliasing_tensors=len(ptrs))


def weight_path(name):
    return ROOT / "runs/local_10m" / name / "ckpt.pt"


@torch.inference_mode()
def main():
    setup()
    OUT.mkdir(exist_ok=True)
    if not (OUT / "split.json").exists():
        save("split.json", documents())
    if not (OUT / "freeze.json").exists():
        save("freeze.json", dict(selection="lowest dev macro NLL in extra and same-depth classes separately; tie by depth then order; native always reported; all models locked before final",
             protocol_sha256=sha(OUT/"protocol.md"), split_sha256=sha(OUT/"split.json"),
             weights={m: sha(weight_path(m)) for m in MODELS}, device=torch.cuda.get_device_name(0) if DEVICE=="cuda" else "CPU",
             torch=torch.__version__, dtype="FP32", dev_seed=729011, final_benchmark_seed=719481))
    dev = {d: tensors("development", d) for d in DOMAINS}
    for name in MODELS:
        model = load_checkpoint(weight_path(name), DEVICE).eval().requires_grad_(False)
        path = OUT / (name+"_dev.jsonl")
        rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        seen = {tuple(r["order"]) for r in rows}
        for kind, start, width, t, order in schedules(len(model.blocks)):
            if order in seen:
                continue
            reader = FrozenDepth(model, order)
            if kind == "native":
                ids = dev["web"][:1, :20]
                assert torch.equal(model(ids), reader(ids))
            result = nll(reader, dev, trace=True)
            row = dict(kind=kind, start=start, width=width, T=t, order=order, depth=len(order), **result)
            with path.open("a", encoding="utf8") as f:
                f.write(json.dumps(row, allow_nan=False)+"\n")
            rows.append(row)
            seen.add(order)
        choices = {}
        for k in ("native", "extra", "matched"):
            choices[k] = min((r for r in rows if r["kind"]==k), key=lambda r:(r["macro"],r["depth"],r["order"]))
        save(name+"_selected.json", {k:{i:r[i] for i in ("start","width","T","order","macro")} for k,r in choices.items()})
        print(name,len(rows),[(k,r["macro"]) for k,r in choices.items()],flush=True)
        del model
    save("locked.json", {m:get(m+"_selected.json") for m in MODELS})


if __name__ == "__main__":
    main()


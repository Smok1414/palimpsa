"""Rebuild the training batch behind a logged step and describe its windows (CPU only, no model).

train.py logs the loss of optimizer step s after `step += 1`, so the logged step s used
TrainStream.batch(step=s - 1, micro=0..accum-1). The loader is a pure function of (seed, step, micro, rank),
so the batch is rebuilt exactly from the local token files (the same bytes as the Kaggle dataset).

Per window: domain, start offset, number of documents (EOS), unique-token fraction, zlib ratio of the decoded
text (low = repetitive), share of digits / non-ASCII / whitespace, and a short preview. The domain mix of the
step is compared with the steps around it.

Usage: python scripts/inspect_batch.py --step 999 [--seed 1] [--micro-batch 16] [--accum 4] [--around 100]
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from palimpsa.loader import EOS_ID, TrainStream, find_data_root  # noqa: E402


def window_stats(tokens: np.ndarray, text: str) -> dict:
    raw = text.encode("utf-8", errors="replace")
    n = max(len(text), 1)
    return {"docs": int((tokens == EOS_ID).sum()) + 1, "uniq": len(np.unique(tokens)) / len(tokens),
            "zlib": len(zlib.compress(raw, 9)) / max(len(raw), 1),
            "digits": sum(c.isdigit() for c in text) / n, "non_ascii": sum(ord(c) > 127 for c in text) / n,
            "space": sum(c.isspace() for c in text) / n, "chars": len(text)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True, help="logged step (metrics.jsonl)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--around", type=int, default=100, help="compare the domain mix with +-N steps")
    ap.add_argument("--show", default="", help="comma list of window indices to print in full")
    ap.add_argument("--rank", default="", help="'FIRST,LAST' logged steps of the run: rank this step by the loss "
                                               "predicted from the domain mix alone (running minimum from FIRST)")
    ap.add_argument("--domain-loss", default="3.9962,2.2236,2.9286", help="web,code,math weights for --rank")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ROOT / "data" / "tokenizer" / "tokenizer.json"))
    data = TrainStream(find_data_root("auto"), args.seq_len, seed=args.seed)
    step = args.step - 1
    rows = []
    for micro in range(args.accum):
        x, _, _, which = data.batch(step, micro, args.micro_batch)
        for i in range(x.shape[0]):
            ids = x[i].numpy()
            text = tok.decode(ids.tolist(), skip_special_tokens=False)
            rows.append({"w": len(rows), "micro": micro, "domain": data.domains[which[i]], "ids": ids,
                         "text": text, **window_stats(ids, text)})

    counts = {d: sum(r["domain"] == d for r in rows) for d in data.domains}
    print(f"logged step {args.step} = loader step {step}, seed {args.seed}, {len(rows)} windows: {counts}")
    expected = {d: round(w * len(rows), 1) for d, w in zip(data.domains, data.weights)}
    print(f"expected mix: {expected}")
    lo, hi = max(0, step - args.around), step + args.around
    others = []
    for s in range(lo, hi + 1):
        if s == step:
            continue
        mix = np.zeros(len(data.domains), dtype=int)
        for micro in range(args.accum):
            rng = np.random.default_rng([args.seed, s, micro, 0])  # same draw order as TrainStream.batch
            mix += np.bincount(rng.choice(len(data.domains), size=args.micro_batch, p=data.weights),
                               minlength=len(data.domains))
        others.append(mix)
    others = np.array(others)
    for k, d in enumerate(data.domains):
        rank = (others[:, k] < counts[d]).mean()
        print(f"  {d:5s} {counts[d]:3d} windows; steps {lo}-{hi}: mean {others[:, k].mean():.1f}, "
              f"min {others[:, k].min()}, max {others[:, k].max()}, share of steps below this one {rank:.2f}")

    print("\n w  mic domain docs  uniq  zlib digit nonasc space  preview")
    for r in rows:
        prev = r["text"][:70].replace("\n", "\\n").replace("\t", "\\t")
        print(f"{r['w']:2d} {r['micro']:3d} {r['domain']:5s} {r['docs']:4d} {r['uniq']:5.2f} {r['zlib']:5.2f} "
              f"{r['digits']:5.2f} {r['non_ascii']:6.2f} {r['space']:5.2f}  {prev}")

    for d in data.domains:
        sel = [r for r in rows if r["domain"] == d]
        if sel:
            z = np.array([r["zlib"] for r in sel])
            u = np.array([r["uniq"] for r in sel])
            print(f"{d}: zlib median {np.median(z):.2f} (min {z.min():.2f}, max {z.max():.2f}); "
                  f"uniq median {np.median(u):.2f} (min {u.min():.2f})")

    if args.rank:
        first, last = (int(v) for v in args.rank.split(","))
        loss = np.array([float(v) for v in args.domain_loss.split(",")])
        steps = np.arange(first - 1, last)  # loader steps of the logged steps first..last
        mix = np.zeros((len(steps), len(data.domains)))
        for j, s in enumerate(steps):
            for micro in range(args.accum):
                rng = np.random.default_rng([args.seed, int(s), micro, 0])
                mix[j] += np.bincount(rng.choice(len(data.domains), size=args.micro_batch, p=data.weights),
                                      minlength=len(data.domains))
        pred = mix @ loss / mix.sum(axis=1)
        excess = pred - np.minimum.accumulate(np.concatenate([[np.inf], pred[:-1]]))
        excess[0] = 0.0
        me = int(np.where(steps == step)[0][0])
        order = np.argsort(pred)[::-1]
        print(f"\nmix-only prediction over logged steps {first}-{last} ({len(steps)} batches), domain loss {loss}:")
        print(f"  this step: predicted {pred[me]:.3f} (median {np.median(pred):.3f}), rank {int(np.where(order == me)[0][0]) + 1}"
              f" by predicted loss, excess over running min {excess[me]:.3f}")
        top = np.argsort(excess)[::-1][:3]
        print("  largest mix-only excess: " + ", ".join(f"logged {steps[k] + 1}: {excess[k]:.3f}" for k in top))

    for w in [int(v) for v in args.show.split(",") if v]:
        r = rows[w]
        print(f"\n===== window {w} ({r['domain']}, micro {r['micro']}) =====")
        print(r["text"])


if __name__ == "__main__":
    main()

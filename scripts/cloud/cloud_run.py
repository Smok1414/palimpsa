"""Run Palimpsa training on a rented GPU machine (swm pod) or inside a Modal container, with a spending limit.

The machine needs: this project's code (palimpsa/, scripts/, tests/, pyproject.toml), the token dataset folder (the
flat Kaggle layout with SHA256SUMS.txt), Python with torch, numpy, tokenizers, pytest. One training process per GPU,
the same runner as on Kaggle (scripts/kaggle_s2.py: Runner, preflight), so the protocol is identical.

Spending limit: the runs get a hard time limit = min(--max-hours, (budget - already spent) / price per hour - reserve),
passed to train.py as --max-minutes; train.py then stops cleanly and writes its checkpoint. A status line
"spent / left" is printed every 10 minutes and written to <out>/cloud_status.json. The price is the offer price per
hour (all GPUs of the machine together); it is an estimate, the provider's billing is authoritative.

Emergency stop (clean, with checkpoints): `python scripts/cloud/cloud_run.py stop --out <out>` creates <out>/STOP;
every train.py started by this script stops after its current step. Hard stop: terminate the machine
(swm pod terminate / modal app stop), losing at most the work since the last checkpoint (every 30 min).

  python scripts/cloud/cloud_run.py smoke --data <dataset> --out <out> --minutes 15 --price-per-hour 0.14 --budget-usd 2
  python scripts/cloud/cloud_run.py run --data <dataset> --out <out> --gpu0 A2_long --gpu1 seed2_B,seed2_S \
      --price-per-hour 0.14 --budget-usd 4 --spent-usd 0.10 --max-hours 20 [--resume]
  python scripts/cloud/cloud_run.py stop --out <out>
  python scripts/cloud/cloud_run.py status --out <out>
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kaggle_s2 import Runner, Status, preflight, read_rows, write_json  # noqa: E402
from plan_s2 import STEPS, Run, decay_start  # noqa: E402

LR = "3e-3"  # chosen in S2-1 for both Base and SymA
K1, K2 = decay_start(STEPS["0.435B"]), decay_start(STEPS["0.87B"])  # 5642, 11283


def jobs() -> dict[str, Run]:
    """Named runs, built with the same Run class as the Kaggle plan (micro-batch 16, warmup 200, WSD)."""
    s13, s435 = STEPS["1.3B"], STEPS["0.435B"]
    return {
        # A2 on the S_long protocol: constant LR, decay over the last 15 %, eval every 250, stable checkpoints kept;
        # compared with B_long / S_long at the same steps (same seed = same batches).
        "A2_long": Run("A2_long", "symA_rope", LR, 0, s13, s13, decay_start(s13), 250, "A2 long run to 1.3B",
                       keep=f"{K1},{K2}"),
        # Second seed of the S2-2 pair at D/N = 20: standalone runs with the schedule of the d435 branches.
        "seed2_B": Run("seed2_B", "base", LR, 0, s435, s435, K1, 1000, "Base seed 2, 0.435B", seed=2),
        "seed2_S": Run("seed2_S", "symA", LR, 0, s435, s435, K1, 1000, "SymA seed 2, 0.435B", seed=2),
    }


def smoke_argv(variant: str, out: Path, data: str) -> list[str]:
    """Speed probe: the real 10M setting (micro-batch 16, 64K-token batch, warmup 200, LR 3e-3), no evals."""
    return ["--stage", "10M", "--variant", variant, "--seed", "1", "--lr", LR, "--steps", "100000", "--warmup", "200",
            "--micro-batch", "16", "--global-batch-tokens", "65536", "--eval-every", "1000000", "--eval-windows", "8",
            "--log-every", "5", "--ckpt-minutes", "100000", "--data", data, "--out", str(out / f"smoke_{variant}")]


def tok_s(run_dir: Path) -> dict:
    rows = [r for r in read_rows(run_dir / "metrics.jsonl") if "tok_s" in r]
    steady = sorted(r["tok_s"] for r in rows[len(rows) // 2:])
    return {"steps": rows[-1]["step"] if rows else 0, "tok_s_median": steady[len(steady) // 2] if steady else None,
            "peak_gib": max((r.get("peak_gib", 0) for r in rows), default=None)}


class Meter:
    """Spent / left from the wall clock and the offer price; prints every `every` seconds."""

    def __init__(self, out: Path, price: float, budget: float, spent0: float, every: float = 600):
        self.out, self.price, self.budget, self.spent0, self.every = out, price, budget, spent0, every
        self.t0, self.stop = time.time(), threading.Event()

    def line(self) -> dict:
        hours = (time.time() - self.t0) / 3600
        spent = self.spent0 + hours * self.price
        info = {"time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "hours": round(hours, 3),
                "price_per_hour": self.price, "spent_usd": round(spent, 3), "budget_usd": self.budget,
                "left_usd": round(self.budget - spent, 3)}
        write_json(self.out / "cloud_status.json", info)
        print(f"[cost] {info['hours']:.2f} h, spent ${info['spent_usd']:.2f} / budget ${self.budget:.2f}, "
              f"left ${info['left_usd']:.2f} (estimate; provider billing is authoritative)", flush=True)
        return info

    def loop(self) -> None:
        while not self.stop.wait(self.every):
            self.line()


def allowed_hours(args) -> float:
    left = args.budget_usd - args.spent_usd
    hours = min(args.max_hours, left / args.price_per_hour - args.reserve_hours)
    if hours <= 0.05:
        raise SystemExit(f"budget left ${left:.2f} does not allow a run at ${args.price_per_hour}/h "
                         f"(reserve {args.reserve_hours} h)")
    return hours


def start(args, session: str) -> tuple[Runner, Status, Meter, dict]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)
    hours = allowed_hours(args)
    status = Status(out, session)
    runner = Runner(argparse.Namespace(max_hours=hours, work=str(out), dry_run=args.dry_run, inject_fail=""), status,
                    str(Path(args.data).resolve()))
    meter = Meter(out, args.price_per_hour, args.budget_usd, args.spent_usd)
    summary = {"session": session, "hard_limit_hours": round(hours, 3), "price_per_hour": args.price_per_hour,
               "budget_usd": args.budget_usd, "spent_before_usd": args.spent_usd, "start": meter.line()}
    status.event(f"hard time limit {hours:.2f} h (budget ${args.budget_usd}, already spent ${args.spent_usd}, "
                 f"${args.price_per_hour}/h, reserve {args.reserve_hours} h)")
    threading.Thread(target=meter.loop, daemon=True).start()
    return runner, status, meter, summary


def with_stop(argv: list[str], out: Path) -> list[str]:
    return argv + ["--stop-file", str(out / "STOP")]


def cmd_smoke(args) -> None:
    out = Path(args.out)
    runner, status, meter, summary = start(args, "cloud-smoke")
    n_gpu = preflight(runner, status, summary) if not args.skip_checks else 0
    import torch

    n_gpu = n_gpu or torch.cuda.device_count()
    variants = args.variants.split(",")
    per_run_min = args.minutes * (1 if n_gpu >= len(variants) else n_gpu / len(variants))
    queues: dict[int, list] = {g: [] for g in range(max(1, n_gpu))}
    for i, v in enumerate(variants):  # round-robin over the GPUs; each run gets per_run_min
        argv = with_stop(smoke_argv(v, runner.out, runner.data_root), out) + ["--max-minutes", f"{per_run_min:.2f}"]
        queues[i % len(queues)].append((f"smoke_{v}", argv, None))
    runner.run_queues(queues)
    summary["gpus"] = summary.get("gpus") or [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    summary["n_gpu"] = n_gpu
    summary["per_run_minutes"] = round(per_run_min, 2)
    summary["speed"] = {v: tok_s(runner.out / f"smoke_{v}") for v in variants}
    price_gpu = args.price_per_hour / max(1, n_gpu)  # one model per GPU, the offer price shared by its GPUs
    summary["usd_per_1B_tokens_per_model"] = {
        v: round(price_gpu * 1e9 / s["tok_s_median"] / 3600, 3) for v, s in summary["speed"].items()
        if s["tok_s_median"]}
    summary["end"] = meter.line()
    meter.stop.set()
    status.data["state"] = "done"
    status.save()
    write_json(out / "smoke_result.json", summary)
    print(json.dumps(summary, indent=1), flush=True)


def cmd_run(args) -> None:
    out = Path(args.out)
    named = jobs()
    wanted = {0: [j for j in args.gpu0.split(",") if j], 1: [j for j in args.gpu1.split(",") if j]}
    unknown = [j for q in wanted.values() for j in q if j not in named]
    if unknown:
        raise SystemExit(f"unknown jobs {unknown}; known: {sorted(named)}")
    runner, status, meter, summary = start(args, "cloud-run")
    n_gpu = preflight(runner, status, summary) if not args.skip_checks else 1
    queues = {}
    for gpu, ids in wanted.items():
        if not ids:
            continue
        q = []
        for rid in ids:
            argv = with_stop(named[rid].argv(str(runner.out), runner.data_root), out)
            if args.resume and (runner.out / rid / "ckpt.pt").exists():
                argv += ["--resume", "auto"]  # continue from <out>/s2/<rid>/ckpt.pt after an interruption
            q.append((rid, argv, None))
        queues[gpu] = q
    if n_gpu < 2 and len(queues) > 1:
        status.event("fewer than 2 GPUs: the queues run one after the other on GPU0")
        queues = {0: [j for q in queues.values() for j in q]}
    runner.run_queues(queues)
    summary["runs"] = {rid: tok_s(runner.out / rid) | {"state": status.data["runs"].get(rid, {}).get("state")}
                       for q in queues.values() for rid, _, _ in q}
    summary["end"] = meter.line()
    meter.stop.set()
    status.data["state"] = "done"
    status.save()
    write_json(out / "run_result.json", summary)
    print(json.dumps(summary, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "run"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True, help="dataset folder (flat layout with SHA256SUMS.txt)")
        p.add_argument("--out", required=True)
        p.add_argument("--price-per-hour", type=float, required=True, help="offer price, all GPUs together, $/h")
        p.add_argument("--budget-usd", type=float, required=True, help="limit for this stage")
        p.add_argument("--spent-usd", type=float, default=0.0, help="already spent in this stage before this start")
        p.add_argument("--max-hours", type=float, default=24.0)
        p.add_argument("--reserve-hours", type=float, default=0.25,
                       help="kept out of the budget for start-up, upload and the idle time before auto-down")
        p.add_argument("--skip-checks", action="store_true", help="skip dataset sha256 and the unit tests")
        p.add_argument("--dry-run", action="store_true", help="tiny 1M CPU runs with the same structure (local test)")
        if name == "smoke":
            p.add_argument("--minutes", type=float, default=15.0, help="training time per GPU")
            p.add_argument("--variants", default="base,symA")
        else:
            p.add_argument("--gpu0", default="")
            p.add_argument("--gpu1", default="")
            p.add_argument("--resume", action="store_true")
    for name in ("stop", "status"):
        sub.add_parser(name).add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "stop":
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "STOP").write_text(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), encoding="utf-8")
        print(f"wrote {Path(args.out) / 'STOP'}: every run stops cleanly after its current step")
    elif args.cmd == "status":
        for name in ("cloud_status.json", "status.json"):
            p = Path(args.out) / name
            print(p.read_text(encoding="utf-8") if p.exists() else f"{p} not found")
    else:
        {"smoke": cmd_smoke, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()

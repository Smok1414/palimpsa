"""Post-hoc Trackio import for P1-E (run with .venv-trackio python).

Trackio 0.47.0 lives in the isolated .venv-trackio (Python 3.12, no torch),
while training runs in the main Python 3.14 env (torch, no trackio) — that
is why the previous agent could not import trackio from the working env.
This script logs the already-recorded per-run loss histories (primary
source: runs/p1e/runs/*.json + loss_curves.csv) into a local Trackio project.
Set env TRACKIO_DIR=<project>/runs/p1e/trackio to keep storage in-folder.

Usage: .venv-trackio\\Scripts\\python.exe scripts/p1e_trackio_import.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "p1e" / "runs"


def main():
    import trackio

    imported = []
    for f in sorted(RUNS.glob("*.json")):
        if f.name.endswith("_eval.json"):
            continue
        rec = json.loads(f.read_text())
        hist = rec.get("loss_history", [])
        if not hist:
            continue
        run = trackio.init(
            project="palimpsa-p1e",
            name=rec["tag"],
            config={"arm": rec["arm"], "seed": rec["seed"], "task": rec["task"],
                    "supervised_tokens": rec["supervised_tokens"],
                    "status": rec["status"]},
        )
        for h in hist:
            run.log({"loss": h["loss"], "gnorm": h["gnorm"], "lr": h["lr"],
                     "sup_tokens": h["sup_tokens"]}, step=h["step"])
        run.finish()
        imported.append(rec["tag"])
        print(f"trackio imported {rec['tag']} ({len(hist)} points)")
    print(json.dumps({"imported": imported}))


if __name__ == "__main__":
    main()

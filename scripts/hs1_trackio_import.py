"""Trackio import for HS-1 (run with .venv-trackio python; trackio 0.47 there,
torch env has no trackio — same split as P1-E, see p1e_trackio_import.py).

Modes:
  --dry-run   list what would be imported, write nothing
  --qual      import runs/hs1_qual/n8_results.json as one qualification run
  (default)   import future HS-1 Kaggle run records from runs/hs1/runs/*.json
              (loss_history per run, same schema as P1-E), project palimpsa-hs1.
Storage stays in-folder via TRACKIO_DIR env (set by the caller / here).
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TRACKIO_DIR", str(ROOT / "runs" / "hs1" / "trackio"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--qual", action="store_true")
    args = ap.parse_args()
    if args.qual:
        src = ROOT / "runs" / "hs1_qual" / "n8_results.json"
        recs = json.loads(src.read_text()) if src.exists() else []
        if args.dry_run:
            print(json.dumps({"mode": "qual-dry-run", "runs": [f"{r['arm']}:{r['task']}" for r in recs]}))
            return
        import trackio
        run = trackio.init(project="palimpsa-hs1", name="hs1_qual_n8",
                           config={"source": "runs/hs1_qual/n8_results.json", "n_records": len(recs)})
        for i, r in enumerate(recs):
            run.log({"train_acc": r["train_acc"], "wall_s": r["wall_s"],
                     "reached_step": r["reached_step"] or 0}, step=i)
        run.finish()
        print(json.dumps({"imported_qual_records": len(recs)}))
        return
    runs_dir = ROOT / "runs" / "hs1" / "runs"
    files = sorted(runs_dir.glob("*.json")) if runs_dir.exists() else []
    files = [f for f in files if not f.name.endswith("_eval.json")]
    if args.dry_run:
        print(json.dumps({"mode": "dry-run", "files": [f.name for f in files]}))
        return
    import trackio
    imported = []
    for f in files:
        rec = json.loads(f.read_text())
        hist = rec.get("loss_history", [])
        if not hist:
            continue
        run = trackio.init(project="palimpsa-hs1", name=rec["tag"],
                           config={"arm": rec.get("arm"), "seed": rec.get("seed"),
                                   "task": rec.get("task"),
                                   "supervised_tokens": rec.get("supervised_tokens"),
                                   "status": rec.get("status")})
        for h in hist:
            run.log({"loss": h["loss"], "gnorm": h["gnorm"], "lr": h["lr"],
                     "sup_tokens": h["sup_tokens"]}, step=h["step"])
        run.finish()
        imported.append(rec["tag"])
        print(f"trackio imported {rec['tag']} ({len(hist)} points)")
    print(json.dumps({"imported": imported}))


if __name__ == "__main__":
    main()

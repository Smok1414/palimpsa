"""P1-E Kaggle driver (runs inside the single bundle cell on Kaggle T4).

Executes ONLY the runs not completed before the 2026-12-11 local-training
stop (completed TR arm-seeds are never repeated):
  main Stage 2 (Copy is the only TR-qualified task): A/B x seeds {1,2} x copy
  diagnostic (TR-unqualified tasks, budget permitting): A/B x seeds {1,2} x {vb, state}
  confirmatory seed 3 (pre-registered rule): if an NT arm's mean gated Copy
  (2 seeds) >= 0.50 or >= TR mean - 0.10 (TR Copy gated = 1.0/1.0 locally),
  train seed 3 for that arm and TR seed 3 on Copy.
Resumable: runs with an existing *_eval.json (status completed) are skipped;
a *_latest.pt without final resumes via train_one(resume=True).
Diagnostic vb/state verdicts remain INCONCLUSIVE per protocol regardless of
values; this driver only produces the measurements.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

OUT = Path(__file__).resolve().parent.parent / "runs" / "p1e"
TR_COPY_GATED = {1: 1.0, 2: 1.0}  # completed locally before stop; not repeated


def done(tag):
    p = OUT / "runs" / f"{tag}_eval.json"
    if p.exists():
        try:
            return json.loads(p.read_text()).get("status") == "completed"
        except Exception:
            return False
    return False


def run_one(arm, seed, task):
    from scripts.p1e_run import train_one, evaluate_run
    tag = f"{arm}_s{seed}_{task}"
    if done(tag):
        print(f"skip completed {tag}", flush=True)
        return
    latest = OUT / "checkpoints" / f"{tag}_latest.pt"
    if not latest.exists():
        # Stage a transferred resume checkpoint (e.g. A_s1_copy step 250) from
        # notebook inputs when present under /kaggle/input.
        import shutil
        for cand in Path("/kaggle/input").rglob(f"{tag}_latest.pt"):
            latest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cand, latest)
            print(f"staged transfer checkpoint {cand} -> {latest}", flush=True)
            break
    train_one(arm, seed, task, resume=latest.exists())
    evaluate_run(arm, seed, task)


def gated(tag):
    p = OUT / "runs" / f"{tag}_eval.json"
    return json.loads(p.read_text())["gated_value"] if p.exists() else None


def main():
    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA'}", flush=True)
    assert torch.cuda.is_available(), "Kaggle GPU required; refusing CPU fallback"
    t0 = time.time()
    for arm in ("A", "B"):
        for seed in (1, 2):
            run_one(arm, seed, "copy")
    # confirmatory seed 3 rule (Copy only, the TR-qualified task)
    tr_mean = sum(TR_COPY_GATED.values()) / len(TR_COPY_GATED)
    for arm in ("A", "B"):
        vals = [gated(f"{arm}_s{s}_copy") for s in (1, 2)]
        if all(v is not None for v in vals) and (sum(vals) / 2 >= 0.50 or sum(vals) / 2 >= tr_mean - 0.10):
            print(f"prospective {arm} copy mean={sum(vals)/2:.3f} -> seed3 + TR seed3", flush=True)
            run_one(arm, 3, "copy")
            run_one("TR", 3, "copy")
    for arm in ("A", "B"):
        for seed in (1, 2):
            for task in ("vb", "state"):
                run_one(arm, seed, task)
    summary = {}
    for arm in ("TR", "A", "B"):
        for seed in (1, 2, 3):
            for task in ("copy", "vb", "state"):
                v = gated(f"{arm}_s{seed}_{task}")
                if v is not None:
                    summary[f"{arm}_s{seed}_{task}"] = v
    (OUT / "kaggle_gated_summary.json").write_text(json.dumps(summary, indent=1))
    print("P1E_KAGGLE_GATED_SUMMARY " + json.dumps(summary), flush=True)
    print(f"P1E_KAGGLE_DONE wall_s={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()

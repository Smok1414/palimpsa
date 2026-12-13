"""Freeze HS-1 protocol (runs/hs1/protocol.json + SHA-256).

Computes: measured parameter counts (by building the models), eval-set hash
(fresh HS-1 worlds), analytic FLOP counter (frozen formula, NOT wall time),
iso-FLOP step counts, code SHA-256 for every frozen source file.
Run once after numerical qualification; re-running overwrites the freeze --
do not re-run after any HS-1 training result exists.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def flops_forward_per_token(kind: str, T: int = 64, chunk: int = 64) -> int:
    """Analytic forward FLOPs/token, matrix proxy (2 FLOPs per MAC).

    Components (frozen counter definition):
      linear d->m: 2*d*m per token
      attention scores+AV: 4*T*d per block (full-T count, stated upper form)
      delta core (main): seq-form state ops 3*H*dk^2 MACs + nominal chunk
        workspace KK/QK 2*chunk*dk*H MACs, per token per delta block
      delta core (placebo): norm+coef+scale ~4*H*dk MACs, no workspace
      beta/decay gates + conv: 2*(2*d*H) + 2*(3*d*4) FLOPs per delta block
      tied head: 2*V*d
    Realised subchunk counts are logged per run but do NOT enter this counter;
    wall time is reported separately and never converted to FLOPs here.
    """
    d, H, dk, V = 128, 4, 32, 512
    head = 2 * V * d

    def tr_block(dff):
        return 2 * 4 * d * H * dk + 4 * T * d + 2 * 3 * d * dff

    def delta_core(placebo):
        gates_conv = 2 * (2 * d * H) + 2 * (3 * d * 4)
        proj = 2 * 4 * d * H * dk
        if placebo:
            core = 2 * (4 * H * dk)
        else:
            core = 2 * (3 * H * dk * dk + 2 * chunk * dk * H)
        return proj + gates_conv + core

    if kind == "TR4":
        return 4 * tr_block(256) + head
    if kind == "TR4W":
        return 4 * tr_block(432) + head
    if kind == "HB":
        return 4 * (tr_block(256) + delta_core(False)) + head
    if kind == "HB_P":
        return 4 * (tr_block(256) + delta_core(True)) + head
    raise ValueError(kind)


def main():
    import torch
    from palimpsa.hybrid import build_hybrid, count_params_hybrid
    from palimpsa.model import Config, PalimpsaLM
    from scripts import hs1_data as h1
    from scripts.p1e_run import param_counts  # TR4 / A4 counts, measured

    torch.manual_seed(0)
    hb = count_params_hybrid(build_hybrid("HB", seed=0))
    hbp = count_params_hybrid(build_hybrid("HB_P", seed=0))
    cfgw = Config(vocab=512, d_model=128, n_layers=4, n_heads=4, n_kv_heads=4,
                  head_dim=32, d_ff=432, variant="base")
    tr4w_total = sum(p.numel() for p in PalimpsaLM(cfgw).parameters())

    sets = h1.build_eval_sets_hs1()
    eval_hash = h1.eval_set_hash_hs1(sets)
    cell_sizes = {name: (len(cell["items"]) * (2 if cell["kind"] == "pair" else 1))
                  for name, cell in sets.items()}

    F = {k: flops_forward_per_token(k) for k in ("TR4", "TR4W", "HB", "HB_P")}
    steps_state, steps_copy, steps_vb = 3200, 1000, 1600
    tr4f_state = round(steps_state * F["HB"] / F["TR4"])
    tr4f_copy = round(steps_copy * F["HB"] / F["TR4"])

    code_files = [
        "palimpsa/hybrid.py", "palimpsa/nontransformer.py", "palimpsa/model.py",
        "scripts/hs1_data.py", "scripts/p1e_data.py", "scripts/p1e_run.py",
        "scripts/hs1_run.py", "scripts/hs1_qualify.py",
        "scripts/hs1_trackio_import.py", "scripts/hs1_freeze.py",
        "tests/test_t19_hybrid_h1b.py",
    ]
    protocol = {
        "protocol": "HS-1",
        "frozen_before_training": True,
        "frozen_after": "numerical qualification N1-N13 (docs/architecture_discovery/hybrid_memory/04) PASS",
        "historical_context": "P1 NO-GO; P1-D Stage2 FAIL; P1-E closed (TR Copy GO, A Copy confirmatory NO-GO, B NO-GO, VB/State INCONCLUSIVE). HS-1 is a new protocol, not a P1-E continuation. State steps floor 3200 = 2x P1-E floor, historically informed by TR loss plateau ~3.1 at 1600 steps (runs/p1e/runs/TR_s*_state.json).",
        "purpose": "Does H1-B (parallel Delta branch) improve State Update over a comparable Transformer without destroying Copy?",
        "device_policy": "all arms on Kaggle T4 (single device type), free quota only, $0; local training prohibited; resume same-device only",
        "determinism_pins": {"allow_tf32": False, "float32_matmul_precision": "highest",
                             "expected_kaggle_torch": "2.11.0+cu128 (P1-E Kaggle env); launch must record actual torch/cuda/cudnn versions in the session log, mismatch vs expected = stop and record as protocol deviation before any quality claim"},
        "resource": "Kaggle notebook palimpsa-s2 only, clean single-cell bundle, remote-only training guard required",
        "quota_cap_h": 10.0,
        "pilot_spec": "Q4: A4 on pilot streams (hs1_data.PILOT_STREAM_BASE_HS1), seeds 901-903, State 3200 steps, mean choice_updated on pilot-dev (build_pilot_eval_sets_hs1, 250 pairs) >= 0.80. Q5: TR4 same pilot streams/seeds/steps, mean choice_updated <= 0.90. Failure of Q4 or Q5 = STOP, new owner decision; no adaptive gated-config change. Pilot/dev/confirmatory world hash-disjointness verified in data qualification artifact.",
        "arms": {
            "TR4": {"def": "PalimpsaLM base d_ff=256", "params": param_counts("TR"), "seeds": [1, 2, 3, 4, 5],
                    "role": "reference (iso-token/depth)"},
            "TR4W": {"def": "PalimpsaLM base d_ff=432", "total_params": tr4w_total, "seeds": [1, 2, 3, 4, 5],
                     "role": "PRIMARY control (iso-parameter vs HB)"},
            "HB": {"def": "H1-B parallel delta branch, alpha0=0.1/head, 4 blocks", "params": hb,
                   "seeds": [1, 2, 3, 4, 5], "role": "PRIMARY candidate"},
            "HB_P": {"def": "HB with M-reset placebo delta branch (M_{t-1}=0 each token; read=self-term only)",
                     "params": hbp, "seeds": [1, 2, 3, 4, 5], "role": "mechanism ablation (same params/init/optimizer; delta-core FLOPs lower, see flop_counter)"},
            "TR4F": {"def": "TR4 trained with iso-FLOP scaled steps", "seeds": [1, 2, 3, 4, 5],
                     "steps_state": tr4f_state, "steps_copy": tr4f_copy, "role": "iso-FLOP control (State gate; Copy descriptive)"},
            "A4": {"def": "pure DeltaMixer arm A (existing)", "params": param_counts("A"), "seeds": [1, 2, 3],
                   "tasks": ["state"], "role": "diagnostic only, no confirmatory claim"},
        },
        "tasks": {
            "state": {"steps": steps_state, "batch": 64, "supervised_tokens_per_run": 204800,
                      "gated_cell": "state_gated", "ood_cells": ["state_upd6"]},
            "copy": {"steps": steps_copy, "batch": 64, "gated_cell": "copy_L8",
                     "ood_cells": ["copy_L48"]},
            "vb": {"steps": steps_vb, "batch": 64, "gated_cell": "vb_gated", "ood_cells": ["vb_k16"]},
        },
        "data": {
            "stream_base_hs1": h1.STREAM_BASE_HS1,
            "eval_base_hs1": h1.EVAL_BASE_HS1,
            "eval_set_sha256": eval_hash,
            "eval_cell_worlds": cell_sizes,
            "updated_fraction_state_gated": h1.updated_fraction(sets, "state_gated"),
            "state_candidates": "latest values UNION stale (superseded) values; chance computed per example from candidate count",
            "streams": "identical per (task,seed) across arms; fresh examples every step, never repeated",
        },
        "metrics": {
            "primary_state": "choice_acc on UPDATED stratum of state_gated (realised 210 updated pairs / 420 worlds per seed of 500 pairs; 6 candidates incl stale distractors, chance 1/6), candidates incl stale distractors",
            "co_primary_state": "free_acc (vocab argmax) on updated stratum",
            "guard_copy": "free-exact on copy_L8 (500/seed)",
            "secondary": ["vb_gated choice", "state overall choice/free", "copy L4/L16/L32/L48",
                          "state k8/filler64/upd4/upd6", "vb k8/filler64/k16", "per-position copy acc"],
        },
        "gates_go_all_required": [
            "1 effect: mean_seed(HB-TR4W primary) >= +0.10 AND min_seed >= 0.00 AND seed-fixed pooled cluster-bootstrap 95% CI (B=10000, seed 2026125111) excludes 0",
            "2 copy guard: HB copy_L8 worst-seed >= 0.98 AND mean >= TR4 mean - 0.02 (point gate, n=500/seed)",
            "3 mechanism: mean_seed(HB-HB_P primary) >= +0.05 AND min_seed >= 0 (training-ablation estimand: enabling delta recurrence at equal params/steps; HB_P delta-core FLOPs are 0.904x HB)",
            "4 iso-FLOP(proxy): mean_seed(HB-TR4F primary) >= +0.05 AND min_seed >= 0 (TR4F steps from frozen analytic flop counter)",
            "5 stability: every confirmatory arm-seed completes schedule, no nonfinite; nonfinite = gate failure, never excluded or rerun",
            "6 free co-gate: mean_seed(HB-TR4W free_updated) >= -0.02",
        ],
        "statistics": "paired per-seed diffs (mean/min carry the gate); pooled cluster bootstrap over counterfactual pairs is descriptive (does not cover seed variance); discordant-pair counts reported; secondary family Holm-adjusted if comparative language used",
        "flop_counter": {
            "definition": "analytic forward FLOPs/token at T=64, chunk=64; matrix proxy 2/MAC; components documented in scripts/hs1_freeze.py flops_forward_per_token; realised subchunk journal logged per run but not in counter; wall time reported separately, never converted to FLOPs",
            "forward_flops_per_token": F,
            "ratios_vs_TR4": {k: round(v / F["TR4"], 4) for k, v in F.items()},
            "iso_flop_steps": {"TR4F_state": tr4f_state, "TR4F_copy": tr4f_copy},
        },
        "qualification": "Q1-Q6 per 05_EXPERIMENT_PROTOCOL_HS1.md sec.4 (oracle/contamination, shortcuts, scoring, pilot firewall seeds 901-903 disjoint, headroom pilot-TR4<=0.90 at 3200 steps, numerical N1-N13 PASS) -- all before confirmatory launch; pilot/Q worlds disjoint from confirmatory seeds/worlds",
        "training": {"precision": "fp32 pure (no autocast/GradScaler in tiny screen, as P1-E)", "optimizer": "AdamW lr=3e-3 betas(0.9,0.95) wd=0.01 eps=1e-8 clip=1.0",
                     "schedule": "warmup 50 linear then cosine to 0.1*lr at planned steps; full schedule every run; no early/saturation stopping",
                     "checkpoint_every_steps": 250,
                     "checkpoint_contents": ["model", "optimizer", "python_random_stream_state", "torch_rng_state", "alpha_raw (in model)", "step", "supervised_tokens"],
                     "checkpoint_policy": "private Kaggle artifacts outside session temp env; ledger of completed arm-seeds; completed arm-seeds never repeated; resume same-device only after SHA-256/parent-step verification"},
        "artifacts": "per-example predictions (gold/free/choice/logit_gold/margin/strata/pair_id); loss+gnorm+clipfrac every 10 steps; decay/state-RMS/alpha every 100 steps (loud failure, no silent except); dev eval every 250 steps on dev worlds (diagnostic only, no stop rights); independent scoring audit from predictions before verdict; Trackio import via scripts/hs1_trackio_import.py from Kaggle outputs",
        "code_sha256": {rel: sha256_file(ROOT / rel) for rel in code_files},
        "stopping_rules": ["any Q-layer or N-test failure stops confirmatory launch", "nonfinite stops the arm-seed (gate 5)", "quota cap 8h not exceeded without new owner decision", "no budget/gate changes after seeing quality results"],
    }
    out = ROOT / "runs" / "hs1" / "protocol.json"
    if out.exists() and "--force" not in sys.argv:
        raise SystemExit("protocol.json already frozen; re-freeze requires explicit --force "
                         "(only legitimate before any HS-1 training result exists)")
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(protocol, indent=1) + "\n").encode().replace(b"\r\n", b"\n")
    out.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    (ROOT / "runs" / "hs1" / "protocol.sha256.txt").write_text(digest + "\n")
    print("frozen", out, digest)
    print("HB params", hb, "HB_P params", hbp, "TR4W total", tr4w_total)
    print("FLOPs/token", F, "TR4F steps", tr4f_state, tr4f_copy)
    print("eval_hash", eval_hash)


if __name__ == "__main__":
    main()

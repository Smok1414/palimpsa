"""HS-2 stage-1 qualification tests: protocol 13 sec.11 Q-A/Q-B/Q-F/Q-G/Q-H/Q-J
plus the sec.4 BaseT formula regression points. CPU only, no training campaign:
tiny-model steps here are qualification smoke (<=5 min), never HS-2 runs.

Frozen HS-1 files (palimpsa/model.py, hybrid.py, nontransformer.py, train.py,
eval.py, loader.py) are untouched; everything HS-2 lives in palimpsa/hs2_train.py
and common helpers (lr_at, param_groups, save_atomic, lm_loss) are imported.

Tolerances below are pinned numbers measured on this machine (2026-12-12);
see the stage-1 report table for the executed values.
"""
import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import palimpsa.hs2_train as hs2
import palimpsa.train as train_mod
from palimpsa.eval import val_loss
from palimpsa.hs2_train import (
    HS2_ARMS,
    CheckpointRotator,
    HS2EvalAdapter,
    JournaledDeltaMixer,
    LineageError,
    SubchunkJournal,
    alpha_zero_eval,
    build_hs2_model,
    collect_subchunk_journal,
    forward_hidden_hs2,
    hs2_chunked_loss,
    hs2_monitor_rows,
    install_subchunk_journal,
    cuda_training_guard_error,
    liveness_deltas,
    load_hs2_checkpoint,
    main as hs2_main,
    make_optimizer,
    peek_hs2_checkpoint,
    pin_determinism_hs2,
    read_ledger,
    resolve_seed_pair,
    save_hs2_checkpoint,
    sha256_file,
    state_reset_eval,
    steps_base_t,
    train_range,
    validate_same_schedule_resume_lineage,
    validate_screen_resume_lineage,
)
from palimpsa.hybrid import HybridLM, collect_monitor
from palimpsa.loader import DOMAINS, EOS_ID, TrainStream, doc_ids, val_windows
from palimpsa.model import BatchContext, Config, PalimpsaLM, count_params, lm_loss, rope_cache
from palimpsa.nontransformer import DeltaMixer

TINY = dict(d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=32, d_ff=256, vocab=512)
EVAL_PARITY_TOL = 1e-6        # Q-B: adapter NLL vs direct-forward NLL (measured ~0)
CHUNKED_LOSS_TOL = 1e-6       # Q-A: chunked-head loss vs full lm_loss (abs)
CHUNKED_GRAD_TOL = 1e-5       # Q-A: embed grad max|diff|
DECODE_PARITY_TOL = 2e-5      # Q-G: max|dlogit| decode_step vs forward, full GQA geometry


def make_data(root, n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    for d in DOMAINS:
        (root / d).mkdir(parents=True, exist_ok=True)
        for name, size in (("train.bin", n), ("val.bin", n // 4)):
            arr = rng.integers(2, 500, size).astype(np.uint16)
            arr[rng.random(size) < 0.02] = EOS_ID
            arr.tofile(root / d / name)
    return root


def rand_tokens(b, t, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (b, t), generator=g)


def train_ns(**kw):
    base = dict(steps=10, warmup=0, decay_start=-1, decay_frac=0.15, lr=3e-3,
                micro_batch=2, global_batch_tokens=128, seq_len=64, clip=1.0,
                z_loss=1e-4, head_chunk=1024)
    base.update(kw)
    return types.SimpleNamespace(**base)


def tiny_cli(out, arm="BaseW", steps=3, **over):
    args = ["--arm", arm, "--data", over.pop("data"), "--out", str(out), "--steps", str(steps),
            "--device", "cpu", "--allow-cpu-smoke", "--seq-len", "64", "--micro-batch", "2",
            "--global-batch-tokens", "256", "--d-model", "128", "--n-layers", "2",
            "--n-heads", "4", "--n-kv-heads", "2", "--head-dim", "32", "--d-ff", "256",
            "--vocab", "512", "--eval-every", "1000", "--log-every", "1",
            "--data-seed", "101", "--init-seed", "101"]
    for k, v in over.items():
        args += [k] if v == "" else [k, str(v)]
    return args


# ------------------------------------------------------------------ Q-A trainer
def test_qa_full_geometry_param_counts():
    basew = build_hs2_model("BaseW", init_seed=101)
    hb = build_hs2_model("HB", init_seed=101)
    tw, nw = count_params(basew)
    th, nh = sum(p.numel() for p in hb.parameters()), sum(p.numel() for p in hb.parameters()) - hb.embed.weight.numel()
    assert (tw, nw) == (25_325_184, 13_037_184), (tw, nw)
    assert (th, nh) == (25_325_292, 13_037_292), (th, nh)
    assert nh - nw == 108
    assert hb.cfg.d_ff == 1024 and hb.cfg.chunk == 64 and hb.cfg.alpha_init == 0.1
    assert basew.cfg.d_ff == 1544 and basew.cfg.n_kv_heads == 2 and hb.cfg.n_kv_heads == 2
    assert all(blk.alpha_raw.shape == (6,) for blk in hb.blocks)


def test_qa_common_helpers_imported_not_copied():
    assert hs2.lr_at is train_mod.lr_at
    assert hs2.param_groups is train_mod.param_groups
    assert hs2.save_atomic is train_mod.save_atomic
    assert hs2.lm_loss is lm_loss


def test_qa_doc_never_passed_as_impl(monkeypatch):
    seen = []
    orig = HybridLM.forward_hidden

    def spy(self, idx, impl="chunk", *a, **k):
        seen.append(impl)
        return orig(self, idx, impl=impl, *a, **k)

    monkeypatch.setattr(HybridLM, "forward_hidden", spy)
    m = build_hs2_model("HB", init_seed=0, overrides=TINY)
    x, y = rand_tokens(2, 37, 512, 1), rand_tokens(2, 37, 512, 2)
    doc = torch.from_numpy(doc_ids(x.numpy()))
    loss = hs2_chunked_loss(m, x, y, doc)
    loss.backward()
    assert seen and all(isinstance(s, str) and s == "chunk" for s in seen), seen


def test_qa_chunked_loss_matches_full_lm_loss():
    x, y = rand_tokens(2, 37, 512, 3), rand_tokens(2, 37, 512, 4)
    y = y.clone(); y[0, :5] = -100  # ignored rows exercise per-chunk kept-count weighting
    doc = torch.from_numpy(doc_ids(x.numpy()))
    losses, grads = [], []
    for use_hs2 in (False, True):
        m = build_hs2_model("HB", init_seed=5, overrides=TINY)
        if use_hs2:
            loss = hs2_chunked_loss(m, x, y, doc, head_chunk=16)
        else:
            loss = lm_loss(m(x, impl="chunk"), y)
        loss.backward()
        losses.append(loss.item())
        grads.append(m.embed.weight.grad.clone())
    assert abs(losses[1] - losses[0]) <= CHUNKED_LOSS_TOL, losses
    diff = (grads[1] - grads[0]).abs().max().item()
    assert diff <= CHUNKED_GRAD_TOL, diff


def test_qa_train_step_and_nonfinite_guard(tmp_path):
    m = build_hs2_model("HB", init_seed=0, overrides=TINY)
    opt = make_optimizer(m, lr=3e-3, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    x, y = rand_tokens(2, 20, 512, 6), rand_tokens(2, 20, 512, 7)
    doc = torch.from_numpy(doc_ids(x.numpy()))
    res = hs2.hs2_train_step(m, opt, scaler, [(x, y, doc)], lr=3e-3, device="cpu", amp=False)
    assert np.isfinite(res["loss"]) and res["skipped"] == 0
    assert any(not torch.equal(a, b) for a, b in zip(m.state_dict().values(), before.values()))
    # all-ignored targets -> nonfinite loss -> raise BEFORE any optimizer step
    mid = {k: v.clone() for k, v in m.state_dict().items()}
    bad_y = torch.full_like(y, -100)
    with pytest.raises(hs2.NonFiniteError):
        hs2.hs2_train_step(m, opt, scaler, [(x, bad_y, doc)], lr=3e-3, device="cpu", amp=False)
    for k, v in m.state_dict().items():
        assert torch.equal(v, mid[k]), k


def test_qa_main_hb_end_to_end(tmp_path):
    root = make_data(tmp_path / "data")
    out = tmp_path / "hb"
    summary = hs2_main(tiny_cli(out, arm="HB", data=str(root), steps=3,
                                **{"--init-seed": "102", "--journal": "", "--monitor-every": "2"}))
    assert summary["step"] == 3 and summary["status"] == "completed"
    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    start = rows[0]
    assert start["arm"] == "HB" and start["data_seed"] == 101 and start["init_seed"] == 102
    assert start["journal"] is True and "tok_s" in rows[1] and "skipped" in rows[1]
    mon = [r for r in rows if "subchunk_journal" in r]
    assert mon and mon[0]["subchunk_journal"]["total"] > 0
    assert (out / "ckpt_final.pt").exists()
    led = read_ledger(out / "ledger.jsonl")
    assert any(e.get("event") == "completed" and e.get("arm") == "HB" for e in led)


def test_qa_cpu_training_guard(tmp_path):
    with pytest.raises(SystemExit, match="allow-cpu-smoke"):
        hs2_main(["--arm", "HB", "--data", str(tmp_path), "--out", str(tmp_path / "o"),
                  "--steps", "3", "--device", "cpu"])


# ------------------------------------------------------------------ Q-B eval adapter
def test_qb_eval_adapter_parity(tmp_path):
    root = make_data(tmp_path)
    m = build_hs2_model("HB", init_seed=2, overrides=TINY).eval()
    adapter = HS2EvalAdapter(m)
    got = val_loss(adapter, root, seq_len=64, batch=2, max_windows=3, device="cpu", amp=False)
    want = {}
    for domain in DOMAINS:
        xa, ya = val_windows(root, domain, 64, 3)
        total, count = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(xa), 2):
                x = torch.from_numpy(xa[i:i + 2]); y = torch.from_numpy(ya[i:i + 2])
                nll = F.cross_entropy(m(x, impl="chunk").float().reshape(-1, 512),
                                      y.reshape(-1), reduction="none").double()
                total += nll.sum().item(); count += nll.numel()
        want[domain] = total / count
    want["macro"] = float(np.mean([want[d] for d in DOMAINS]))
    for k in want:
        assert abs(got[k] - want[k]) <= EVAL_PARITY_TOL, (k, got[k], want[k])
    # adapter forward == direct forward logits (doc ignored)
    x = rand_tokens(1, 19, 512, 8); doc = torch.from_numpy(doc_ids(x.numpy()))
    with torch.no_grad():
        assert torch.equal(adapter(x, doc), m(x, impl="chunk"))


# ------------------------------------------------------------------ Q-F subchunk journal
def test_qf_journal_counts_and_loud_without():
    plain = build_hs2_model("HB", init_seed=0, overrides=TINY).eval()
    x = rand_tokens(1, 70, 512, 11)
    with torch.no_grad():
        plain(x, impl="chunk")
    with pytest.raises(RuntimeError, match="journal"):
        collect_subchunk_journal(plain)  # plain DeltaMixer: no instrumentation -> loud

    m = build_hs2_model("HB", init_seed=0, overrides=TINY, journal=True).eval()
    with pytest.raises(RuntimeError):
        collect_subchunk_journal(m)  # journaled but no forward yet -> total 0 -> loud
    with torch.no_grad():
        m(x, impl="chunk")
    s = collect_subchunk_journal(m)
    assert s["total"] > 0 and sum(s["distribution"].values()) == s["total"]
    assert 0.0 <= s["frac_cs1"] <= 1.0
    # seq impl records nothing (no subchunking) -> loud again after reset
    hs2.reset_subchunk_journals(m)
    with torch.no_grad():
        m(x, impl="seq")
    with pytest.raises(RuntimeError):
        collect_subchunk_journal(m)


def test_qf_journal_invariance_outputs_and_grads():
    torch.manual_seed(0)
    plain = DeltaMixer(32, 2, 16, chunk=16)
    jour = JournaledDeltaMixer(32, 2, 16, chunk=16)
    jour.load_state_dict(plain.state_dict())
    x0 = torch.randn(2, 70, 32)
    results = []
    for mx in (plain, jour):
        xi = x0.detach().clone().requires_grad_(True)
        y = mx(xi, impl="chunk")
        y.pow(2).mean().backward()
        results.append((y.detach(), xi.grad.clone(), mx.wq.weight.grad.clone()))
        mx.zero_grad(set_to_none=True)
    assert (results[1][0] - results[0][0]).abs().max().item() <= 1e-6
    assert (results[1][1] - results[0][1]).abs().max().item() <= 1e-6
    assert (results[1][2] - results[0][2]).abs().max().item() <= 1e-6


def test_qf_journal_gradcheck_fp64():
    torch.manual_seed(0)
    mx = JournaledDeltaMixer(16, 2, 8, chunk=8).double()
    x = torch.randn(1, 20, 16, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: mx(v, impl="chunk"), (x,),
                                    eps=1e-6, atol=1e-4, rtol=1e-3)
    s = collect_subchunk_journal(mx)
    assert s["total"] > 0


# ------------------------------------------------------------------ Q-G numerical qualification
def _copy_shared_weights(hb, base):
    with torch.no_grad():
        hb.embed.weight.copy_(base.embed.weight); hb.norm_f.weight.copy_(base.norm_f.weight)
        for hb_blk, b_blk in zip(hb.blocks, base.blocks):
            hb_blk.norm1.weight.copy_(b_blk.norm1.weight); hb_blk.norm2.weight.copy_(b_blk.norm2.weight)
            for n in ("wq", "wk", "wv", "wo", "q_norm", "k_norm"):
                getattr(hb_blk.attn, n).weight.copy_(getattr(b_blk.attn, n).weight)
            for n in ("w_gate", "w_up", "w_down"):
                getattr(hb_blk.mlp, n).weight.copy_(getattr(b_blk.mlp, n).weight)


def test_qg_alpha_zero_full_geometry_bitwise():
    torch.manual_seed(0)
    cfg = Config(vocab=32000, d_model=384, n_layers=6, n_heads=6, n_kv_heads=2,
                 head_dim=64, d_ff=1024, variant="base")
    base = PalimpsaLM(cfg).eval()
    hb = build_hs2_model("HB", init_seed=99).eval()
    _copy_shared_weights(hb, base)
    with torch.no_grad():
        for blk in hb.blocks:
            blk.alpha_raw.fill_(-100.0)  # sigmoid(-100) == 0.0 in fp32 (measured)
        idx = rand_tokens(1, 1024, 32000, 5)
        rope = rope_cache(1024, 64, 10000.0, idx.device)
        x = base.embed(idx)
        for blk in base.blocks:
            x = blk(x, BatchContext(rope, None))
        bh = base.norm_f(x)
        hh = hb.forward_hidden(idx, impl="chunk")
    assert torch.equal(bh, hh), (bh - hh).abs().max().item()


def test_qg_decode_parity_gqa_full_geometry():
    hb = build_hs2_model("HB", init_seed=3).eval()
    idx = rand_tokens(1, 128, 32000, 9)
    with torch.no_grad():
        ref = hb(idx, impl="chunk")
        state = hb.init_decode_state(1, idx.device)
        outs = [hb.decode_step(idx[:, p:p + 1], state, p) for p in range(128)]
        got = torch.cat(outs, dim=1)
    diff = (got - ref).abs().max().item()
    assert (got.argmax(-1) == ref.argmax(-1)).all()
    assert diff <= DECODE_PARITY_TOL, diff


def test_qg_exact_resume_model_opt_scaler_rng_step(tmp_path):
    stream = TrainStream(make_data(tmp_path / "data"), 64, seed=101)
    ns = train_ns(steps=12, micro_batch=2, global_batch_tokens=128, seq_len=64)
    m = build_hs2_model("HB", init_seed=7, overrides=TINY)
    opt = make_optimizer(m); scaler = torch.amp.GradScaler("cuda", enabled=False)
    train_range(m, opt, scaler, stream, args=ns, device="cpu", amp=False, start_step=0, stop_step=3)
    path = tmp_path / "c.pt"
    digest = save_hs2_checkpoint(path, m, opt, scaler, step=3, arm="HB", args_dict=vars(ns))
    ref_randn = torch.randn(4)  # RNG state at save point, ref timeline
    train_range(m, opt, scaler, stream, args=ns, device="cpu", amp=False, start_step=3, stop_step=7)
    ref = {k: v.clone() for k, v in m.state_dict().items()}

    m2 = build_hs2_model("HB", init_seed=1234, overrides=TINY)
    opt2 = make_optimizer(m2); scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    info = load_hs2_checkpoint(path, m2, opt2, scaler2, expected_arm="HB", expected_step=3,
                               expected_sha256=digest)
    assert torch.equal(torch.randn(4), ref_randn)
    train_range(m2, opt2, scaler2, stream,  # stateless stream: same object, step-indexed batches
                args=ns, device="cpu", amp=False, start_step=info["step"], stop_step=7)
    worst = max((ref[k] - v).abs().max().item() for k, v in m2.state_dict().items())
    assert worst == 0.0, worst


def test_qg_monitor_loud_before_forward():
    plain = build_hs2_model("HB", init_seed=0, overrides=TINY).eval()
    with pytest.raises(RuntimeError):
        hs2_monitor_rows(plain)
    with torch.no_grad():
        plain(rand_tokens(1, 9, 512, 10))
    # plain (unjournaled) HB: monitor rows alone are not enough -- the Cs
    # journal is mandatory for HB and its absence fails loudly.
    with pytest.raises(RuntimeError, match="journal"):
        hs2_monitor_rows(plain)

    m = build_hs2_model("HB", init_seed=0, overrides=TINY, journal=True).eval()
    with pytest.raises(RuntimeError):
        hs2_monitor_rows(m)  # before any forward: monitor instrumentation missing
    with torch.no_grad():
        m(rand_tokens(1, 9, 512, 10))
    rows = hs2_monitor_rows(m)
    assert len(rows["monitor"]) == TINY["n_layers"]
    assert rows["subchunk_journal"] is not None and rows["subchunk_journal"]["total"] > 0


def test_qg_liveness_deltas_signs_and_reset_parity():
    torch.manual_seed(0)
    m = build_hs2_model("HB", init_seed=0, overrides=TINY)
    g = torch.Generator().manual_seed(7)
    full_seq = torch.randint(0, 512, (4, 49), generator=g)
    x, y = full_seq[:, :-1], full_seq[:, 1:]
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
    m.train()
    for _ in range(30):  # qualification overfit of one fixed batch (not training campaign)
        loss = hs2_chunked_loss(m, x, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    m.eval()
    alpha_before = [b.alpha_raw.detach().clone() for b in m.blocks]
    d = liveness_deltas(m, [(x, y)], device="cpu")
    assert d["delta_noDelta"] == d["nll_alpha0"] - d["nll_full"]
    assert d["delta_reset"] == d["nll_reset"] - d["nll_full"]
    assert d["delta_noDelta"] > 0.05, d   # measured +0.310224 via hs2 helpers (2026-12-12)
    assert d["delta_reset"] > 0.03, d     # measured +0.194158 via hs2 helpers
    for blk, saved in zip(m.blocks, alpha_before):
        assert torch.equal(blk.alpha_raw.detach(), saved)
        assert blk.placebo is False
    # eval-only guard: contexts refuse during training mode
    m.train()
    with pytest.raises(RuntimeError):
        with alpha_zero_eval(m):
            pass
    with pytest.raises(RuntimeError):
        with state_reset_eval(m):
            pass
    m.eval()
    # reset parity at zero delta input: placebo/reset branch == normal branch (both zero)
    blk = m.blocks[0]
    a = torch.zeros(2, 16, TINY["d_model"])
    with torch.no_grad():
        normal = blk.delta_branch(a, impl="chunk")
        with state_reset_eval(m):
            reset = blk.delta_branch(a, impl="chunk")
    assert torch.equal(normal, reset) and torch.equal(normal, torch.zeros_like(normal))


# ------------------------------------------------------------------ Q-H determinism
def test_qh_pin_determinism_hs2():
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
            torch.get_float32_matmul_precision())
    try:
        pins = pin_determinism_hs2()
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
        assert pins["allow_tf32"] is False and pins["torch"] == torch.__version__
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev[0]
        torch.backends.cudnn.allow_tf32 = prev[1]
        torch.set_float32_matmul_precision(prev[2])


def test_qh_seed_resolution():
    assert resolve_seed_pair() == (1, 1)
    assert resolve_seed_pair(seed=7) == (7, 7)
    assert resolve_seed_pair(data_seed=101, init_seed=102) == (101, 102)
    assert resolve_seed_pair(seed=5, init_seed=102) == (5, 102)
    assert resolve_seed_pair(data_seed=101) == (101, 101)


def test_qh_data_seed_batch_identity_steps(tmp_path):
    root = make_data(tmp_path)
    s1 = TrainStream(root, 64, seed=101)
    s2 = TrainStream(root, 64, seed=101)
    s3 = TrainStream(root, 64, seed=102)
    differ = False
    for step in (0, 1, 250, 1250):
        for micro in range(4):
            a = s1.batch(step, micro, 4, rank=0)
            b = s2.batch(step, micro, 4, rank=0)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
            if not torch.equal(a[0], s3.batch(step, micro, 4, rank=0)[0]):
                differ = True
    assert differ  # sanity: a different data seed really draws different batches


def test_qh_init_seed_changes_weights_data_seed_does_not(tmp_path):
    a = build_hs2_model("BaseW", init_seed=102, overrides=TINY)
    b = build_hs2_model("BaseW", init_seed=101, overrides=TINY)
    c = build_hs2_model("BaseW", init_seed=101, overrides=TINY)
    assert any(not torch.equal(pa, pb) for pa, pb in zip(a.state_dict().values(), b.state_dict().values()))
    for pa, pc in zip(b.state_dict().values(), c.state_dict().values()):
        assert torch.equal(pa, pc)  # determinism A/A at init: same init seed, bitwise


def test_qh_determinism_aa_train_range(tmp_path):
    root = make_data(tmp_path)
    finals = []
    for _ in range(2):
        stream = TrainStream(root, 64, seed=101)
        ns = train_ns(steps=4, micro_batch=2, global_batch_tokens=128, seq_len=64)
        m = build_hs2_model("BaseW", init_seed=101, overrides=TINY)
        opt = make_optimizer(m); scaler = torch.amp.GradScaler("cuda", enabled=False)
        train_range(m, opt, scaler, stream, args=ns, device="cpu", amp=False,
                    start_step=0, stop_step=4)
        finals.append({k: v.clone() for k, v in m.state_dict().items()})
    assert all(torch.equal(finals[0][k], finals[1][k]) for k in finals[0])


def test_qh_split_resume_main_exact(tmp_path):
    root = make_data(tmp_path / "data")
    full_out, split_out = tmp_path / "full", tmp_path / "split"
    # The uninterrupted and split timelines are separate qualification
    # sessions (same arm-seed+schedule completed in one session may not be
    # repeated in it); the split timeline shares one session across pause/resume.
    full_sess, split_sess = tmp_path / "sess_full", tmp_path / "sess_split"
    hs2_main(tiny_cli(full_out, data=str(root), steps=6, **{"--session-root": str(full_sess)}))
    hs2_main(tiny_cli(split_out, data=str(root), steps=6, **{"--stop-at": "3", "--session-root": str(split_sess)}))
    s = hs2_main(tiny_cli(split_out, data=str(root), steps=6,
                          **{"--resume": "auto", "--session-root": str(split_sess)}))
    assert s["step"] == 6
    full = torch.load(full_out / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"]
    split = torch.load(split_out / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"]
    worst = max((full[k].float() - split[k].float()).abs().max().item() for k in full)
    assert worst == 0.0, worst


# ------------------------------------------------------------------ Q-J resume + rotation
def test_qj_schedule_identity_until_1297():
    from palimpsa.train import lr_at as _lr_at
    screen = train_ns(steps=1526, lr=3e-3)
    conf = train_ns(steps=6638, lr=3e-3)
    assert int(1526 * 0.85) == 1297 and int(6638 * 0.85) == 5642
    for step in range(0, 1297):
        assert _lr_at(step, screen) == _lr_at(step, conf), step
    # step == decay_start is the first decay-branch step but its value is still
    # the peak (lr * (steps-step)/(steps-decay_start) == lr): values stay equal
    # through 1297 inclusive and diverge from 1298.
    assert _lr_at(1297, screen) == _lr_at(1297, conf) == 3e-3
    assert _lr_at(1298, screen) < _lr_at(1298, conf) == 3e-3
    assert _lr_at(1500, screen) < 3e-3


def test_qj_schedule_extension_trajectory_exact(tmp_path):
    """Scaled analogue of save@1250 -> resume into 6638-schedule -> 1500:
    screen=200 (decay@170), confirmatory=800 (decay@680), save@150,
    uninterrupted-conf to 180 vs screen-to-150 + resume-conf to 180.
    Real-number LR identity is proven separately (test above); this proves
    the weight trajectory mechanism (step-indexed batches + schedule swap)."""
    root = make_data(tmp_path)
    screen = train_ns(steps=200, micro_batch=2, global_batch_tokens=64, seq_len=32)
    conf = train_ns(steps=800, micro_batch=2, global_batch_tokens=64, seq_len=32)

    def fresh():
        m = build_hs2_model("HB", init_seed=101, overrides=TINY)
        return m, make_optimizer(m), torch.amp.GradScaler("cuda", enabled=False)

    stream = TrainStream(root, 32, seed=101)
    m, opt, sc = fresh()
    train_range(m, opt, sc, stream, args=conf, device="cpu", amp=False, start_step=0, stop_step=180)
    ref = {k: v.clone() for k, v in m.state_dict().items()}

    m2, opt2, sc2 = fresh()
    train_range(m2, opt2, sc2, stream, args=screen, device="cpu", amp=False, start_step=0, stop_step=150)
    path = tmp_path / "parent.pt"
    digest = save_hs2_checkpoint(path, m2, opt2, sc2, step=150, arm="HB", args_dict=vars(screen))
    m3, opt3, sc3 = fresh()
    info = load_hs2_checkpoint(path, m3, opt3, sc3, expected_arm="HB", expected_step=150,
                               expected_sha256=digest)
    train_range(m3, opt3, sc3, TrainStream(root, 32, seed=101), args=conf, device="cpu",
                amp=False, start_step=info["step"], stop_step=180)
    worst = max((ref[k].float() - v.float()).abs().max().item() for k, v in m3.state_dict().items())
    assert worst == 0.0, worst


def test_qj_lineage_validation(tmp_path):
    parent = tmp_path / "screen1250.pt"
    parent.write_bytes(b"parent-bytes")
    sha = sha256_file(parent)
    pargs = dict(data_seed=101, init_seed=101, seed=101, micro_batch=16, rank=0, steps=1526,
                 seq_len=1024, global_batch_tokens=65_536, lr=3e-3, warmup=0, decay_frac=0.15,
                 decay_start=-1, weight_decay=0.1, clip=1.0, z_loss=1e-4, head_chunk=1024)
    cargs = dict(pargs, steps=6638)
    entry = validate_screen_resume_lineage(
        parent_path=str(parent), parent_sha256=sha, parent_step=1250,
        parent_arm="BaseW", child_arm="BaseW", parent_args=pargs, child_args=cargs)
    assert entry["steps_override"] == {"from": 1526, "to": 6638}
    assert entry["parent_sha256"] == sha and entry["parent_step"] == 1250

    def bad(**over):
        kw = dict(parent_path=str(parent), parent_sha256=sha, parent_step=1250,
                  parent_arm="BaseW", child_arm="BaseW", parent_args=pargs, child_args=cargs)
        kw.update(over)
        with pytest.raises(LineageError, match="INVALID"):
            validate_screen_resume_lineage(**kw)

    bad(parent_step=1251)                       # parent strictly > 1250 forbidden
    bad(parent_step=1000)                       # not the milestone
    bad(parent_sha256="0" * 64)                 # SHA mismatch
    bad(parent_sha256="")                       # missing external SHA (no self-SHA fallback)
    bad(child_args=dict(cargs, data_seed=102))  # data seed changed
    bad(child_args=dict(cargs, init_seed=102))  # init seed changed
    bad(child_args=dict(cargs, micro_batch=8))  # micro-batch changed
    bad(child_args=dict(cargs, rank=1))         # rank changed
    bad(child_args=dict(cargs, lr=2e-3))        # LR changed
    bad(child_args=dict(cargs, seq_len=512))    # seq len changed
    bad(child_args=dict(cargs, global_batch_tokens=32_768))
    bad(parent_args=dict(pargs, steps=6638))    # parent is not the screen schedule
    bad(child_arm="Nope")                        # unknown arm
    bad(child_arm="BaseT")                      # BaseT resume from screen forbidden
    # BaseW_A/A (data=101, init=102 on both sides): seeds match, still forbidden.
    bad(parent_args=dict(pargs, data_seed=101, init_seed=102),
        child_args=dict(cargs, data_seed=101, init_seed=102))


def _payload(step):
    return {"step": step, "w": torch.tensor([float(step)])}


def test_qj_rotation_retained_set_and_milestone_protection(tmp_path):
    r = CheckpointRotator(tmp_path, milestone_step=500, keep_last=2)
    for s in (250, 500, 750):
        r.save(s, _payload(s))
    assert r.retained_steps() == [250, 500, 750]
    r.save(1000, _payload(1000))
    assert r.retained_steps() == [500, 750, 1000]        # 250 deleted after successor SHA-verified
    r.save(1250, _payload(1250))
    assert r.retained_steps() == [500, 1000, 1250]       # milestone 500 protected
    r.save(1500, _payload(1500), final=True)
    assert r.retained_steps() == [500, 1000, 1250, 1500]
    files = list(tmp_path.glob("ckpt_*.pt"))
    assert len(files) <= 4
    index = [json.loads(l) for l in r.index_path.read_text().splitlines()]
    deleted = {e["path"] for e in index if e.get("event") == "delete"}
    for e in index:
        if e.get("event") == "save":
            p = tmp_path / e["path"]
            if p.exists():
                assert e["sha256"] == sha256_file(p)
            else:
                assert e["path"] in deleted  # rotated out only after its successor was verified
    r.confirm_resume()                                    # screen milestone may now go
    r.save(1750, _payload(1750))
    assert r.retained_steps() == [1250, 1500, 1750]


def test_qj_rotation_tamper_stops_and_budget(tmp_path):
    r = CheckpointRotator(tmp_path / "a", milestone_step=999_999, keep_last=1)
    r.save(250, _payload(250))
    victim = tmp_path / "a" / "ckpt_step250.pt"
    victim.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="SHA"):
        r.save(500, _payload(500))
    assert victim.exists()                                # nothing deleted on SHA failure
    r2 = CheckpointRotator(tmp_path / "b", milestone_step=999_999, session_budget_bytes=1)
    with pytest.raises(RuntimeError, match="budget"):
        r2.save(250, _payload(250))


def test_qj_completed_armseed_repeat_refused(tmp_path):
    root = make_data(tmp_path / "data")
    out = tmp_path / "run"
    hs2_main(tiny_cli(out, data=str(root), steps=2))
    with pytest.raises(SystemExit, match="terminal ledger"):
        hs2_main(tiny_cli(out, data=str(root), steps=2))


# ------------------------------------------------------------------ §4 BaseT formula + BaseF absence
@pytest.mark.parametrize("tok_basew,tok_hb,want", [
    (100_000, 100_000, 6638),   # r = 1.0
    (100_000, 70_000, 9483),    # r = 0.7
    (100_000, 50_000, 13_276),  # r = 0.5
    (100_000, 40_000, 16_595),  # r = 0.4
])
def test_baset_formula_acceptance_points(tok_basew, tok_hb, want):
    assert steps_base_t(tok_basew, tok_hb) == want


def test_baset_direction_and_inverted_formula_rejected():
    slow = steps_base_t(100_000, 40_000)
    assert slow > 6638  # slower HB must give MORE BaseT steps (equal wall time)
    inverted = round(6638 * 40_000 / 100_000)
    assert inverted == 2655 and slow != inverted
    with pytest.raises(ValueError):
        steps_base_t(100_000, 0)
    with pytest.raises(ValueError):
        steps_base_t(-1, 100_000)


def test_basef_is_not_an_arm():
    assert "BaseF" not in HS2_ARMS
    with pytest.raises(ValueError, match="BaseF"):
        build_hs2_model("BaseF", init_seed=101)
    assert not hasattr(hs2, "steps_base_f")


# ------------------------------------------------------------------ adversarial review fixes (main-level)
@pytest.mark.parametrize("kaggle,avail,name,allow", [
    (True, True, "Tesla T4", True),
    (True, True, "Tesla P100", False),
    (False, True, "Tesla T4", False),
    (False, True, "Tesla V100", False),
    (True, False, "", False),
    (False, False, "", False),
    (True, True, "NVIDIA A10G", False),
])
def test_cuda_guard_table(kaggle, avail, name, allow):
    err = cuda_training_guard_error(kaggle_env=kaggle, cuda_available=avail, device_name=name)
    assert (err is None) == allow, (kaggle, avail, name, err)


@pytest.mark.parametrize("kaggle,avail,name", [
    (True, True, "Tesla P100"),   # Kaggle env but wrong GPU
    (False, True, "Tesla T4"),    # local T4 without Kaggle env
    (True, False, "Tesla T4"),    # Kaggle env but CUDA unavailable
])
def test_cuda_guard_main_rejects(monkeypatch, tmp_path, kaggle, avail, name):
    if kaggle:
        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Container")
    else:
        monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(hs2.torch.cuda, "is_available", lambda: avail)
    monkeypatch.setattr(hs2.torch.cuda, "get_device_name", lambda i=0: name)
    with pytest.raises(SystemExit, match="refused: CUDA|refused:.*Kaggle|CUDA unavailable"):
        hs2_main(["--arm", "BaseW", "--data", str(tmp_path), "--out", str(tmp_path / "o"),
                  "--steps", "3", "--device", "cuda"])


def test_cuda_guard_main_rejects_indexed_device(monkeypatch, tmp_path):
    # --device cuda:0 must take the CUDA guard branch (local T4, no Kaggle env).
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(hs2.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hs2.torch.cuda, "get_device_name", lambda i=0: "Tesla T4")
    with pytest.raises(SystemExit, match="Kaggle"):
        hs2_main(["--arm", "BaseW", "--data", str(tmp_path), "--out", str(tmp_path / "o"),
                  "--steps", "3", "--device", "cuda:0"])


def test_hb_main_without_journal_rejected_before_training(tmp_path):
    root = make_data(tmp_path / "data")
    out = tmp_path / "hb_nojournal"
    with pytest.raises(SystemExit, match="journal"):
        hs2_main(tiny_cli(out, arm="HB", data=str(root), steps=3))
    assert not (out / "ckpt_final.pt").exists()


def test_train_range_tok_s_excludes_on_step_fake_clock(monkeypatch):
    class FakeClock:
        def __init__(self):
            self.t = 100.0
        def __call__(self):
            return self.t
        def advance(self, dt):
            self.t += dt

    def run(expensive):
        clock = FakeClock()
        monkeypatch.setattr(hs2, "time", types.SimpleNamespace(perf_counter=clock, time=clock))

        def fake_step(model, opt, scaler, batches, *, lr, **kw):
            clock.advance(2.0)  # 2s of training work per step
            return {"loss": 1.0, "grad_norm": 1.0, "lr": lr, "skipped": 0, "scale": 1.0}

        monkeypatch.setattr(hs2, "hs2_train_step", fake_step)

        class FakeStream:
            def batch(self, step, micro, mb, rank):
                z = torch.zeros(2, 4, dtype=torch.long)
                return z, z, z, None

        def on_step(step, info):
            if expensive:
                clock.advance(100.0)  # expensive eval/monitor/checkpoint

        m = build_hs2_model("BaseW", init_seed=0, overrides=TINY)
        ns = train_ns(steps=4, micro_batch=2, global_batch_tokens=128, seq_len=64)
        return train_range(m, None, None, FakeStream(), args=ns, device="cpu", amp=False,
                           start_step=0, stop_step=4, on_step=on_step, log_every=2)

    expensive = run(True)
    cheap = run(False)
    # 256 tokens per 2-step window / 4s training = 64 tok/s either way:
    # on_step overhead never enters the training window.
    assert [r["tok_s"] for r in expensive["rows"]] == [64.0, 64.0]
    assert [r["tok_s"] for r in expensive["rows"]] == [r["tok_s"] for r in cheap["rows"]]
    assert expensive["train_elapsed_s"] == cheap["train_elapsed_s"] == 8.0
    # ...but total wall time does include it (separate accounting).
    assert expensive["total_wall_s"] == 408.0 and cheap["total_wall_s"] == 8.0
    assert expensive["rows"][0]["total_wall_s"] == 104.0
    assert expensive["rows"][0]["train_elapsed_s"] == 4.0


def _recorded_sha(run_dir: Path, name: str) -> str:
    for e in reversed(read_ledger(run_dir / "checkpoint_index.jsonl")):
        if e.get("event") == "save" and e.get("path") == name:
            return e["sha256"]
    raise AssertionError(f"no recorded sha for {name} in {run_dir}")


def _paused_parent(tmp_path, root, *, steps=6, stop=3, arm="BaseW", session_name="psession", **over):
    out = tmp_path / "parent_out"
    sess = tmp_path / session_name
    args = tiny_cli(out, arm=arm, data=str(root), steps=steps,
                    **{"--stop-at": str(stop), "--session-root": str(sess), **over})
    hs2_main(args)
    ckpt = out / f"ckpt_step{stop}.pt"
    assert ckpt.exists(), list(out.iterdir())
    return out, sess, ckpt, _recorded_sha(out, ckpt.name)


def test_resume_auto_changed_steps_without_lineage_rejected(tmp_path):
    root = make_data(tmp_path / "data")
    out, sess, ckpt, sha = _paused_parent(tmp_path, root, steps=6, stop=3)
    with pytest.raises(SystemExit, match="steps changed"):
        hs2_main(tiny_cli(out, data=str(root), steps=8,
                          **{"--resume": "auto", "--session-root": str(sess)}))
    entries = read_ledger(sess / "ledger.jsonl")
    assert any(e.get("event") == "invalid_lineage" and e.get("steps") == 8 for e in entries)


def test_resume_modes_missing_paths_rejected(tmp_path):
    root = make_data(tmp_path / "data")
    # explicit missing path
    with pytest.raises(SystemExit, match="does not exist"):
        hs2_main(tiny_cli(tmp_path / "a", data=str(root), steps=3,
                          **{"--resume": str(tmp_path / "nope.pt")}))
    # auto with no checkpoint does not silently mean fresh init
    with pytest.raises(SystemExit, match="no checkpoint"):
        hs2_main(tiny_cli(tmp_path / "b", data=str(root), steps=3, **{"--resume": "auto"}))
    # schedule-extension never accepts auto
    with pytest.raises(SystemExit, match="explicit checkpoint path"):
        hs2_main(tiny_cli(tmp_path / "c", data=str(root), steps=3,
                          **{"--resume": "auto", "--resume-mode": "schedule-extension"}))
    # arbitrary CLI parent step no longer exists as a concept
    with pytest.raises(SystemExit):
        hs2_main(tiny_cli(tmp_path / "d", data=str(root), steps=3,
                          **{"--expected-parent-step": "999"}))


def test_resume_missing_parent_sha_rejected_no_self_fallback(tmp_path):
    root = make_data(tmp_path / "data")
    out, sess, ckpt, sha = _paused_parent(tmp_path, root, steps=3, stop=1)
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    copied = isolated / ckpt.name
    copied.write_bytes(ckpt.read_bytes())  # same bytes, but NO recorded index anywhere
    child = tmp_path / "child"
    with pytest.raises(SystemExit, match="externally recorded parent SHA-256"):
        hs2_main(tiny_cli(child, data=str(root), steps=3,
                          **{"--resume": str(copied), "--session-root": str(tmp_path / "csess")}))
    assert not (child / "ckpt_final.pt").exists()
    # schedule-extension additionally demands the CLI-supplied SHA even when an
    # index record exists in the parent dir
    with pytest.raises(SystemExit, match="--parent-sha256"):
        hs2_main(tiny_cli(tmp_path / "child2", data=str(root), steps=6,
                          **{"--resume": str(ckpt), "--resume-mode": "schedule-extension",
                             "--session-root": str(tmp_path / "csess2")}))


@pytest.mark.parametrize("over,pattern", [
    ({"--data-seed": "102"}, "arm-seed changed"),
    ({"--init-seed": "103"}, "arm-seed changed"),
    ({"--micro-batch": "4"}, "micro-batch changed"),
    ({"--lr": "0.002"}, "lr changed"),
    ({"--rank": "1"}, "rank changed"),
    ({"--seq-len": "32"}, "seq_len changed"),
])
def test_same_schedule_contract_changes_rejected_main(tmp_path, over, pattern):
    root = make_data(tmp_path / "data")
    out, sess, ckpt, sha = _paused_parent(tmp_path, root, steps=3, stop=1)
    child = tmp_path / "child"
    args = tiny_cli(child, data=str(root), steps=3,
                    **{**over, "--resume": str(ckpt), "--session-root": str(tmp_path / "csess")})
    with pytest.raises(SystemExit, match="INVALID resume lineage"):
        hs2_main(args)
    assert not (child / "ckpt_final.pt").exists()


def test_resume_basew_to_baset_rejected_main(tmp_path):
    root = make_data(tmp_path / "data")
    out, sess, ckpt, sha = _paused_parent(tmp_path, root, steps=3, stop=1)
    with pytest.raises(SystemExit, match="arm label changed"):
        hs2_main(tiny_cli(tmp_path / "child", arm="BaseT", data=str(root), steps=3,
                          **{"--resume": str(ckpt),
                             "--session-root": str(tmp_path / "csess")}))


def test_aa_to_confirmatory_rejected_main_scaled(monkeypatch, tmp_path):
    # Scaled analogue (patched protocol constants, tiny steps): the rejection
    # mechanism is the production one; literal 1526/6638 is covered by the
    # validator test above.
    monkeypatch.setattr(hs2, "SCREEN_STEPS", 3)
    monkeypatch.setattr(hs2, "CONFIRMATORY_STEPS", 6)
    monkeypatch.setattr(hs2, "MILESTONE_STEP", 1)
    root = make_data(tmp_path / "data")
    out, sess, ckpt, sha = _paused_parent(
        tmp_path, root, steps=3, stop=1, **{"--data-seed": "101", "--init-seed": "102"})
    with pytest.raises(SystemExit, match="BaseW_A/A"):
        hs2_main(tiny_cli(tmp_path / "child", data=str(root), steps=6,
                          **{"--init-seed": "102", "--resume": str(ckpt),
                             "--resume-mode": "schedule-extension", "--parent-sha256": sha,
                             "--session-root": str(tmp_path / "csess")}))


def test_schedule_extension_wrong_parent_step_rejected_main_scaled(monkeypatch, tmp_path):
    monkeypatch.setattr(hs2, "SCREEN_STEPS", 6)
    monkeypatch.setattr(hs2, "CONFIRMATORY_STEPS", 10)
    monkeypatch.setattr(hs2, "MILESTONE_STEP", 3)
    root = make_data(tmp_path / "data")
    out, sess, ckpt, sha = _paused_parent(tmp_path, root, steps=6, stop=2)  # step 2 != milestone 3
    with pytest.raises(SystemExit, match="milestone"):
        hs2_main(tiny_cli(tmp_path / "child", data=str(root), steps=10,
                          **{"--resume": str(ckpt), "--resume-mode": "schedule-extension",
                             "--parent-sha256": sha,
                             "--session-root": str(tmp_path / "csess")}))


def test_schedule_extension_scaled_main_exact_and_resume_confirmed(monkeypatch, tmp_path):
    """Scaled analogue of production 1526@1250 -> 6638 (patched constants):
    proves main() integration (explicit path + external SHA + lineage +
    parent resume_confirmed), NOT the literal production step numbers."""
    monkeypatch.setattr(hs2, "SCREEN_STEPS", 6)
    monkeypatch.setattr(hs2, "CONFIRMATORY_STEPS", 10)
    monkeypatch.setattr(hs2, "MILESTONE_STEP", 3)
    root = make_data(tmp_path / "data")
    ref_out = tmp_path / "ref"
    hs2_main(tiny_cli(ref_out, data=str(root), steps=10,
                      **{"--session-root": str(tmp_path / "ref_sess")}))
    out, sess, ckpt, sha = _paused_parent(tmp_path, root, steps=6, stop=3)
    # A failed extension attempt must NOT confirm the parent milestone.
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        hs2_main(tiny_cli(tmp_path / "badchild", data=str(root), steps=10,
                          **{"--resume": str(ckpt), "--resume-mode": "schedule-extension",
                             "--parent-sha256": "0" * 64,
                             "--session-root": str(tmp_path / "bad_sess")}))
    parent_index = read_ledger(out / "checkpoint_index.jsonl")
    assert not any(e.get("event") == "resume_confirmed" for e in parent_index)
    # Valid extension in the same campaign session as the screen parent.
    child_out = tmp_path / "child"
    s = hs2_main(tiny_cli(child_out, data=str(root), steps=10,
                          **{"--resume": str(ckpt), "--resume-mode": "schedule-extension",
                             "--parent-sha256": sha, "--session-root": str(sess)}))
    assert s["status"] == "completed" and s["step"] == 10
    ref = torch.load(ref_out / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"]
    got = torch.load(child_out / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"]
    worst = max((ref[k].float() - got[k].float()).abs().max().item() for k in ref)
    assert worst == 0.0, worst
    parent_index = read_ledger(out / "checkpoint_index.jsonl")
    assert any(e.get("event") == "resume_confirmed" and e.get("parent_sha256") == sha
               for e in parent_index)
    sess_entries = read_ledger(sess / "ledger.jsonl")
    assert any(e.get("event") == "resume_lineage" for e in sess_entries)
    assert any(e.get("event") == "resume_confirmed" for e in sess_entries)


def _tiny_saved_checkpoint(tmp_path, arm="BaseW"):
    m = build_hs2_model(arm, init_seed=101, overrides=TINY)
    opt = make_optimizer(m)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    path = tmp_path / "ckpt.pt"
    digest = save_hs2_checkpoint(path, m, opt, scaler, step=3, arm=arm,
                                 args_dict=dict(steps=6, data_seed=101, init_seed=101))
    return path, digest


def _snapshot(model):
    return ({k: v.clone() for k, v in model.state_dict().items()}, torch.get_rng_state().clone())


def _assert_unchanged(model, snap):
    params, rng = snap
    for k, v in model.state_dict().items():
        assert torch.equal(v, params[k]), k
    assert torch.equal(torch.get_rng_state(), rng)


def test_load_requires_external_sha_and_exact_arm_no_mutation(tmp_path):
    path, digest = _tiny_saved_checkpoint(tmp_path, arm="BaseW")
    m2 = build_hs2_model("BaseW", init_seed=999, overrides=TINY)
    opt2 = make_optimizer(m2)
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    snap = _snapshot(m2)
    peek_hs2_checkpoint(path)  # peek must not mutate process state either
    _assert_unchanged(m2, snap)
    with pytest.raises(LineageError, match="externally recorded"):
        load_hs2_checkpoint(path, m2, opt2, scaler2, expected_arm="BaseW")
    _assert_unchanged(m2, snap)
    # BaseW checkpoint presented as BaseT: same fingerprint, wrong label.
    with pytest.raises(ValueError, match="exact arm label"):
        load_hs2_checkpoint(path, m2, opt2, scaler2, expected_arm="BaseT",
                            expected_sha256=digest)
    _assert_unchanged(m2, snap)
    info = load_hs2_checkpoint(path, m2, opt2, scaler2, expected_arm="BaseW",
                               expected_step=3, expected_sha256=digest)
    assert info["step"] == 3 and info["arm"] == "BaseW"


def test_load_device_name_and_execution_mismatch_no_mutation(tmp_path):
    path, digest = _tiny_saved_checkpoint(tmp_path, arm="BaseW")
    orig = torch.load(path, map_location="cpu", weights_only=False)

    def tampered(mutate, pattern):
        payload = {k: (dict(v) if isinstance(v, dict) else v) for k, v in orig.items()}
        payload["execution"] = dict(orig["execution"])
        mutate(payload)
        torch.save(payload, path)
        m2 = build_hs2_model("BaseW", init_seed=999, overrides=TINY)
        opt2 = make_optimizer(m2)
        scaler2 = torch.amp.GradScaler("cuda", enabled=False)
        snap = _snapshot(m2)
        with pytest.raises(ValueError, match=pattern):
            load_hs2_checkpoint(path, m2, opt2, scaler2, expected_arm="BaseW",
                                expected_sha256=sha256_file(path))
        _assert_unchanged(m2, snap)

    tampered(lambda p: p.update(device_name="Tesla P100"), "device_name")
    tampered(lambda p: p["execution"].update(torch="0.0-bogus"), "execution-version")
    tampered(lambda p: p.pop("execution"), "execution metadata missing")
    tampered(lambda p: p.update(execution="bogus"), "execution metadata missing")


def test_resume_incomplete_parent_contract_rejected_main(tmp_path):
    # Crafted checkpoint with a partial args dict (only steps/seeds): even with
    # a correct externally supplied SHA, main() must refuse it -- production
    # checkpoints carry the full training contract.
    root = make_data(tmp_path / "data")
    path, digest = _tiny_saved_checkpoint(tmp_path / "crafted", arm="BaseW")
    child = tmp_path / "child"
    with pytest.raises(SystemExit, match="training contract incomplete"):
        hs2_main(tiny_cli(child, data=str(root), steps=6,
                          **{"--resume": str(path), "--parent-sha256": digest,
                             "--session-root": str(tmp_path / "csess")}))
    assert not (child / "ckpt_final.pt").exists()


def test_session_ledger_cross_outdir_repeat_completed(tmp_path):
    root = make_data(tmp_path / "data")
    sess = tmp_path / "session"
    hs2_main(tiny_cli(tmp_path / "a" / "run1", data=str(root), steps=2,
                      **{"--session-root": str(sess)}))
    with pytest.raises(SystemExit, match="terminal ledger"):
        hs2_main(tiny_cli(tmp_path / "b" / "run2", data=str(root), steps=2,
                          **{"--session-root": str(sess)}))
    entries = read_ledger(sess / "ledger.jsonl")
    assert any(e.get("event") == "completed" for e in entries)


def test_session_ledger_repeat_after_nonfinite(monkeypatch, tmp_path):
    root = make_data(tmp_path / "data")
    sess = tmp_path / "session"
    orig_step = hs2.hs2_train_step

    def boom(*a, **k):
        raise hs2.NonFiniteError("boom")

    monkeypatch.setattr(hs2, "hs2_train_step", boom)
    summary = hs2_main(tiny_cli(tmp_path / "a" / "run1", data=str(root), steps=2,
                                **{"--session-root": str(sess)}))
    assert summary["status"] == "invalid_nonfinite"
    monkeypatch.setattr(hs2, "hs2_train_step", orig_step)
    with pytest.raises(SystemExit, match="terminal ledger"):
        hs2_main(tiny_cli(tmp_path / "b" / "run2", data=str(root), steps=2,
                          **{"--session-root": str(sess)}))


def test_paused_from_init_rejected_then_valid_recovery(tmp_path):
    root = make_data(tmp_path / "data")
    sess = tmp_path / "session"
    out = tmp_path / "run"
    hs2_main(tiny_cli(out, data=str(root), steps=3,
                      **{"--stop-at": "1", "--session-root": str(sess)}))
    with pytest.raises(SystemExit, match="paused arm-seed"):
        hs2_main(tiny_cli(tmp_path / "other", data=str(root), steps=3,
                          **{"--session-root": str(sess)}))
    s = hs2_main(tiny_cli(out, data=str(root), steps=3,
                          **{"--resume": "auto", "--session-root": str(sess)}))
    assert s["status"] == "completed" and s["step"] == 3


def test_rotator_session_budget_aggregate_across_rundirs(tmp_path):
    sess = tmp_path / "session"
    r1 = CheckpointRotator(sess / "a", milestone_step=999_999, session_root=sess)
    r1.save(1, _payload(1))
    size = r1.session_retained_bytes()
    assert size > 0 and r1.retained_bytes() == size
    r2 = CheckpointRotator(sess / "b", milestone_step=999_999,
                           session_budget_bytes=size, session_root=sess)
    with pytest.raises(RuntimeError, match="session budget"):
        r2.save(1, _payload(1))  # a(1 ckpt) + b(1 ckpt) > budget of one
    assert r2.session_retained_bytes() > size


def test_rotator_final_supersedes_rolling_same_step(tmp_path):
    r = CheckpointRotator(tmp_path, milestone_step=999_999)
    r.save(1000, _payload(1000))
    r.save(1000, _payload(1000), final=True)
    assert not (tmp_path / "ckpt_step1000.pt").exists()
    assert (tmp_path / "ckpt_final.pt").exists()
    assert r.retained_steps() == [1000]
    assert len(list(tmp_path.glob("ckpt_*.pt"))) == 1


def test_main_final_on_checkpoint_boundary_not_duplicated(tmp_path):
    root = make_data(tmp_path / "data")
    out = tmp_path / "run"
    hs2_main(tiny_cli(out, data=str(root), steps=3,
                      **{"--ckpt-every-steps": "1", "--session-root": str(tmp_path / "sess")}))
    assert (out / "ckpt_final.pt").exists()
    assert not (out / "ckpt_step3.pt").exists()
    assert len(list(out.glob("ckpt_*.pt"))) <= 4


# ------------------------------------------------------------------ supplement: ledger state machine
@pytest.mark.parametrize("kind", ["paused", "completed", "invalid"])
def test_fresh_init_rejected_after_any_steps_history(monkeypatch, tmp_path, kind):
    root = make_data(tmp_path / "data")
    sess = tmp_path / "session"
    out1 = tmp_path / "a" / "run1"
    if kind == "paused":
        hs2_main(tiny_cli(out1, data=str(root), steps=3,
                          **{"--stop-at": "1", "--session-root": str(sess)}))
        pattern = "paused arm-seed"
    elif kind == "completed":
        hs2_main(tiny_cli(out1, data=str(root), steps=3, **{"--session-root": str(sess)}))
        pattern = "terminal ledger"
    else:
        def boom(*a, **k):
            raise hs2.NonFiniteError("boom")
        monkeypatch.setattr(hs2, "hs2_train_step", boom)
        s = hs2_main(tiny_cli(out1, data=str(root), steps=3, **{"--session-root": str(sess)}))
        assert s["status"] == "invalid_nonfinite"
        pattern = "terminal ledger"
    # Fresh init with DIFFERENT steps (4) must still be refused: the arm-seed
    # history exists in this session regardless of schedule.
    with pytest.raises(SystemExit, match=pattern):
        hs2_main(tiny_cli(tmp_path / "b" / "run2", data=str(root), steps=4,
                          **{"--session-root": str(sess)}))


def test_invalid_screen_parent_extension_rejected_main_scaled(monkeypatch, tmp_path):
    monkeypatch.setattr(hs2, "SCREEN_STEPS", 3)
    monkeypatch.setattr(hs2, "CONFIRMATORY_STEPS", 6)
    monkeypatch.setattr(hs2, "MILESTONE_STEP", 1)
    root = make_data(tmp_path / "data")
    sess = tmp_path / "session"
    parent_out = tmp_path / "parent"
    orig_step = hs2.hs2_train_step
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise hs2.NonFiniteError("boom on step 2")
        return orig_step(*a, **k)

    monkeypatch.setattr(hs2, "hs2_train_step", flaky)
    s = hs2_main(tiny_cli(parent_out, data=str(root), steps=3,
                          **{"--ckpt-every-steps": "1", "--session-root": str(sess)}))
    assert s["status"] == "invalid_nonfinite"
    monkeypatch.setattr(hs2, "hs2_train_step", orig_step)
    ckpt = parent_out / "ckpt_step1.pt"  # milestone written before the failure
    assert ckpt.exists()
    sha = _recorded_sha(parent_out, ckpt.name)
    with pytest.raises(SystemExit, match="INVALID parent cannot be resurrected|invalid_nonfinite history"):
        hs2_main(tiny_cli(tmp_path / "child", data=str(root), steps=6,
                          **{"--resume": str(ckpt), "--resume-mode": "schedule-extension",
                             "--parent-sha256": sha, "--session-root": str(sess)}))


def test_completed_screen_parent_extension_accepted_main_scaled(monkeypatch, tmp_path):
    # A COMPLETED screen parent is the legitimate extension source: only its
    # confirmatory child same-schedule histories are terminal-locked.
    monkeypatch.setattr(hs2, "SCREEN_STEPS", 6)
    monkeypatch.setattr(hs2, "CONFIRMATORY_STEPS", 10)
    monkeypatch.setattr(hs2, "MILESTONE_STEP", 3)
    root = make_data(tmp_path / "data")
    ref_out = tmp_path / "ref"
    hs2_main(tiny_cli(ref_out, data=str(root), steps=10,
                      **{"--session-root": str(tmp_path / "ref_sess")}))
    sess = tmp_path / "camp"
    parent_out = tmp_path / "parent"
    hs2_main(tiny_cli(parent_out, data=str(root), steps=6,
                      **{"--ckpt-every-steps": "3", "--session-root": str(sess)}))
    ckpt = parent_out / "ckpt_step3.pt"
    assert ckpt.exists()
    sha = _recorded_sha(parent_out, ckpt.name)
    child_out = tmp_path / "child"
    s = hs2_main(tiny_cli(child_out, data=str(root), steps=10,
                          **{"--resume": str(ckpt), "--resume-mode": "schedule-extension",
                             "--parent-sha256": sha, "--session-root": str(sess)}))
    assert s["status"] == "completed" and s["step"] == 10
    ref = torch.load(ref_out / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"]
    got = torch.load(child_out / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"]
    worst = max((ref[k].float() - got[k].float()).abs().max().item() for k in ref)
    assert worst == 0.0, worst


# ------------------------------------------------------------------ supplement: dataset identity
def test_resume_dataset_root_and_content_change_rejected_main(tmp_path):
    root_a = make_data(tmp_path / "dataA")
    root_b = make_data(tmp_path / "dataB")  # identical content, different root
    out, sess, ckpt, sha = _paused_parent(tmp_path, root_a, steps=3, stop=1)
    # Different resolved root (same content/seeds): reject before training.
    with pytest.raises(SystemExit, match="data_root_resolved changed"):
        hs2_main(tiny_cli(tmp_path / "childB", data=str(root_b), steps=3,
                          **{"--resume": str(ckpt),
                             "--session-root": str(tmp_path / "csessB")}))
    # Same root but mutated bytes: manifest mismatch must reject as well.
    out2 = tmp_path / "parent2"
    hs2_main(tiny_cli(out2, data=str(root_a), steps=3,
                      **{"--stop-at": "1", "--session-root": str(tmp_path / "psess2")}))
    ckpt2 = out2 / "ckpt_step1.pt"
    victim = root_a / "web" / "train.bin"
    data = bytearray(victim.read_bytes()); data[10] ^= 0xFF; victim.write_bytes(bytes(data))
    with pytest.raises(SystemExit, match="data_manifest_sha256 changed"):
        hs2_main(tiny_cli(tmp_path / "childC", data=str(root_a), steps=3,
                          **{"--resume": str(ckpt2),
                             "--session-root": str(tmp_path / "csessC")}))
    # Valid resume with unchanged dataset identity still completes (bitwise
    # exactness of the same-dataset path is pinned by the split/resume test).
    data2 = bytearray(victim.read_bytes()); data2[10] ^= 0xFF; victim.write_bytes(bytes(data2))  # restore original byte
    s = hs2_main(tiny_cli(tmp_path / "childA", data=str(root_a), steps=3,
                          **{"--resume": str(ckpt),
                             "--session-root": str(tmp_path / "csessA")}))
    assert s["status"] == "completed" and s["step"] == 3


# ------------------------------------------------------------------ supplement: mandatory training state
@pytest.mark.parametrize("field", ["opt", "scaler", "torch_rng_state",
                                   "python_rng_state", "numpy_rng_state"])
def test_load_missing_training_state_field_no_mutation(tmp_path, field):
    path, digest = _tiny_saved_checkpoint(tmp_path, arm="BaseW")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    del payload[field]
    torch.save(payload, path)
    m2 = build_hs2_model("BaseW", init_seed=999, overrides=TINY)
    snap = _snapshot(m2)
    with pytest.raises(ValueError, match=field):
        load_hs2_checkpoint(path, m2, make_optimizer(m2),
                            torch.amp.GradScaler("cuda", enabled=False),
                            expected_arm="BaseW", expected_sha256=sha256_file(path))
    _assert_unchanged(m2, snap)


def test_load_missing_cuda_rng_state_mocked_cuda_no_mutation(monkeypatch, tmp_path):
    path, digest = _tiny_saved_checkpoint(tmp_path, arm="BaseW")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["device_class"] = "cuda"
    payload["device_name"] = "Tesla T4"
    payload["execution"] = {**payload["execution"], "device_class": "cuda",
                            "device_name": "Tesla T4"}
    payload["cuda_rng_state_all"] = None
    torch.save(payload, path)
    monkeypatch.setattr(hs2.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hs2.torch.cuda, "get_device_name", lambda i=0: "Tesla T4")
    m2 = build_hs2_model("BaseW", init_seed=999, overrides=TINY)
    snap = _snapshot(m2)
    with pytest.raises(ValueError, match="cuda_rng_state_all"):
        load_hs2_checkpoint(path, m2, make_optimizer(m2),
                            torch.amp.GradScaler("cuda", enabled=False),
                            expected_arm="BaseW", expected_sha256=sha256_file(path))
    _assert_unchanged(m2, snap)


def test_load_inference_mode_explicitly_allows_missing_state(tmp_path):
    path, digest = _tiny_saved_checkpoint(tmp_path, arm="BaseW")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    for f in ("opt", "scaler", "torch_rng_state", "python_rng_state", "numpy_rng_state"):
        payload.pop(f, None)
    torch.save(payload, path)
    m2 = build_hs2_model("BaseW", init_seed=999, overrides=TINY)
    info = load_hs2_checkpoint(path, m2, None, None, expected_arm="BaseW",
                               expected_sha256=sha256_file(path), training_resume=False)
    assert info["step"] == 3


def test_main_crafted_checkpoint_missing_state_rejected(tmp_path):
    root = make_data(tmp_path / "data")
    out, sess, ckpt, sha = _paused_parent(tmp_path, root, steps=3, stop=1)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    for f in ("opt", "scaler", "torch_rng_state", "python_rng_state", "numpy_rng_state"):
        payload.pop(f, None)
    isolated = tmp_path / "isolated"; isolated.mkdir()
    crafted = isolated / ckpt.name
    torch.save(payload, crafted)
    child = tmp_path / "child"
    with pytest.raises(SystemExit, match="missing required training-resume state"):
        hs2_main(tiny_cli(child, data=str(root), steps=3,
                          **{"--resume": str(crafted),
                             "--parent-sha256": sha256_file(crafted),
                             "--session-root": str(tmp_path / "csess")}))
    assert not (child / "ckpt_final.pt").exists()


# ------------------------------------------------------------------ supplement 2: fresh A/A guard in main()
def test_fresh_aa_confirmatory_rejected_main_no_checkpoint(monkeypatch, tmp_path):
    # Mirror of the external probe: A/A seed pair + non-screen steps must be
    # refused in main() itself (not only in resume validators), before any
    # checkpoint or completed-ledger entry exists.
    monkeypatch.setattr(hs2, "SCREEN_STEPS", 1526)
    monkeypatch.setattr(hs2, "CONFIRMATORY_STEPS", 3)
    root = make_data(tmp_path / "data")
    sess = tmp_path / "sess"
    out = tmp_path / "aa_fresh"
    with pytest.raises(SystemExit, match="BaseW_A/A.*screen-only"):
        hs2_main(tiny_cli(out, data=str(root), steps=3,
                          **{"--data-seed": "101", "--init-seed": "102",
                             "--session-root": str(sess)}))
    assert not list(out.glob("ckpt_*.pt")) if out.exists() else True
    entries = read_ledger(sess / "ledger.jsonl")
    assert not any(e.get("event") == "completed" for e in entries)


def test_fresh_aa_screen_allowed_and_paused_recovery(monkeypatch, tmp_path):
    monkeypatch.setattr(hs2, "SCREEN_STEPS", 3)
    root = make_data(tmp_path / "data")
    sess = tmp_path / "sess"
    out = tmp_path / "aa_screen"
    base_over = {"--data-seed": "101", "--init-seed": "102", "--session-root": str(sess)}
    s1 = hs2_main(tiny_cli(out, data=str(root), steps=3, **{**base_over, "--stop-at": "1"}))
    assert s1["status"] == "paused"
    s2 = hs2_main(tiny_cli(out, data=str(root), steps=3, **{**base_over, "--resume": "auto"}))
    assert s2["status"] == "completed" and s2["step"] == 3
    assert (out / "ckpt_final.pt").exists()


@pytest.mark.parametrize("seed_pair", [(101, 101), (102, 102)])
def test_fresh_normal_basew_confirmatory_not_broken(monkeypatch, tmp_path, seed_pair):
    monkeypatch.setattr(hs2, "SCREEN_STEPS", 3)
    root = make_data(tmp_path / "data")
    ds, is_ = seed_pair
    out = tmp_path / "normal"
    s = hs2_main(tiny_cli(out, data=str(root), steps=6,
                          **{"--data-seed": str(ds), "--init-seed": str(is_),
                             "--session-root": str(tmp_path / "sess")}))
    assert s["status"] == "completed" and s["step"] == 6
    assert (out / "ckpt_final.pt").exists()

# 02 — Mathematical comparison of candidate mechanisms

Sources: verified literature audit performed 2026-12-10 (arXiv abstract/HTML pages and
GitHub repo pages fetched directly; author-reported vs independent findings labelled
(A)/(I)). Full per-architecture records (papers, code, licences, checkpoints) are in
`01_EXISTING_ARCHITECTURES.md` companion notes of this audit — summarised in §3 below.
Notation: `L` layers, `d` model width, `H` heads, `dk,dv` key/value head dims,
`N` SSM state per channel, `T` sequence length, `V` vocabulary (32,000 here).

## 1. Counting rules (fixed for all comparisons, per task §10)

- **Parameters**: unique total = non-embedding trunk + tied embedding counted once
  (storage), but the vocabulary projection is charged in FLOPs every token:
  fwd logits cost `2·V·d` FLOPs/token. At Palimpsa 10M (d=384, V=32,000) that is
  24.58 MFLOPs/token forward — **more than half of Base's ≈48.174 MFLOPs/token forward**
  (project's own *matrix-FLOP proxy* for Base training: 144.521 MFLOP/target ≈3×
  forward, excluding norms/softmax/CE/recomputation —
  `docs/next_generation/08_COMPUTATIONAL_ANALYSIS.md` lines 5–13, table line 19;
  `docs/decisions.md` 2026-11-30). Any mixer that only replaces attention therefore
  fights over a minority of total FLOPs at seq 1024; embedding/head factorisation is a
  separate lever (prior art: ALBERT-style factorisation; RecursiveGPT combination noted
  in `docs/architecture_research_v2/17_FRESH_UNUSUAL_PROJECTS.md`) and must not be
  silently mixed into a mixer comparison.
- **Training FLOPs/token** ≈ 3 × forward (fwd + bwd ≈ 2× fwd) plus scan/chunk workspace
  and recomputation; report measured tok/s alongside any analytic count.
- **Decode state** = recurrent state retained per sequence (fp16 = 2 B/elem, fp32 = 4 B/elem;
  several mechanisms *require* fp32 state — see §4).
- Iso-token and iso-FLOP are separate protocols (§09); equal tokens with a 0.87× speed
  variant is not an iso-compute win (existing Palimpsa lesson, 01 §3.4).

## 2. One family portrait: everything is a controlled linear (or locally linear) state update

With `S_t` the per-layer state, nearly every audited mechanism is

```
S_t = Decay_t(S_{t-1}) + Write_t(x_t)        read: y_t = Read_t(S_t)
```

differing in state shape, what is data-dependent, and whether an erase term exists:

| Mechanism | State shape /layer | Decay | Write | Erase? | Read |
|---|---|---|---|---|---|
| RetNet | `H·dk·dv` matrix | fixed per-head γ | `k_tᵀ v_t` outer | no | `q_t S_t` |
| RWKV-6 Finch | `H·dh·dh` matrix | data-dependent diagonal `w_t` | `v_tᵀ k_t` | no | `r_t S_tᵀ` |
| mLSTM (xLSTM) | `H·(dk·dv+dk)` matrix+normaliser | exp-gate forget `f_t` | `i_t v_t k_tᵀ` | no | `C_t q_t / max‖n_tᵀq_t‖` |
| DeltaNet | `H·dk·dv` matrix | none (decay=1) | `β_t v_tᵀ k_t` | **yes**: `S(I−β k kᵀ)` replace-by-key | `S_tᵀ q_t` |
| Gated DeltaNet | `H·dk·dv` | scalar/head `w_t` | `β_t v_tᵀ k_t` | yes (same β as write) | `S_tᵀ q_t` |
| Gated DeltaNet-2 | `H·dk·dv` | channel-wise `diag(α_t)` | `k_t (w_t⊙v_t)ᵀ` | yes, **decoupled** gate `b_t` | `S_tᵀ q_t` |
| RWKV-7 Goose | `H·64·64` (released) | diagonal `w_t` | `v_tᵀ k̃_t` | yes: tuned removal key κ̂, vector LR `a_t` | `r_t ŵkv_tᵀ` |
| Mamba-1/2 SSM | `d·N` vector/channel | `exp(Δ_t A)` selective | `B̄_t x_t` | decay only | `C_t h_t` |
| Mamba-3 | `d·N` (complex A) | exp + rotation | trapezoidal β/γ mix | decay only | `C_t h_t` (+MIMO variant) |
| S5 | `d·N` MIMO vector | fixed diagonal (complex) | `B̄ u_t` | decay only | `C̄ h_t + D u_t` |
| Hyena / long conv | none (kernel length T) | — | — | — | causal FFT convolution + data gating |
| Titans | memory-MLP weights + momentum buffer | `(1−α_t)` shrink | GD step on `‖M(k)−v‖²` | via gradient | `M_t(q_t)` |
| TTT layers | fast-weight matrix/MLP `W_t` | (TTT-Linear: none/gated variants) | one GD step/token (chunked in practice) | via gradient | `W_t q_t` |

Key structural facts that decide feasibility at Palimpsa scale:

1. **Write-only matrix states (RetNet, RWKV-6, mLSTM) cannot selectively overwrite** a
   key; retrieval interference grows with writes. Delta-rule variants add exactly the
   erase-then-write term `S ← S(I − β k kᵀ) + β v kᵀ`, i.e. prediction-error correction
   `v − Sᵀk` (see 03 §H3 — this identity is why H3 is prior art, not a new mechanism).
2. **Vector SSM states (Mamba/S5) are cheaper per token than matrix states** (`d·N` vs
   `H·dk·dv`; at d=384, N=16: 6,144 elems/layer vs matrix 128×128×H) but cannot store
   key→value associations in the same way; independent evidence puts recall/copying as
   their weak point (Zoology/Based, §3).
3. **Non-recurrent convolution (Hyena) has no decode state and no forgetting**; its
   "state" is the length-T kernel. Pure-PyTorch FFT training is straightforward; the
   risk is empirical (recall), not implementational.
4. **Meta-learned states (Titans, TTT)** store a *function* (MLP weights) updated by
   gradient descent at test time. State size = inner-model parameters (+ equal momentum
   buffer for Titans), and training must backpropagate through inner updates (or chunk
   approximations) — the most expensive and least portable option here (see §4).

## 3. Per-architecture evidence record (verified 2026-12-10)

(A) = author-reported on checked pages; (I) = independent. FLOPs/token was **not reported
in any checked source** for any architecture — this gap is itself a finding (§4).

| Arch. | Paper (verified) | Code / licence (verified) | Checkpoints (verified) | Reported scale/results (A) | Independent evidence (I) |
|---|---|---|---|---|---|
| Hyena | Poli et al. 2023, arXiv:2302.10866; long-conv companion Fu et al. 2023, arXiv:2302.06646 | Official repo not verified; PyTorch impls in Zoology (Apache-2.0) | not verified | Transformer-quality on WikiText-103/Pile with 20% less training compute @2K; 2× @8K, 100× @64K vs optimised attention (speed only) | Zoology: gated-conv models trail attention by up to 2.1 PPL on Pile; 82% of gap = associative recall (arXiv:2312.04927) |
| H3 | Fu et al. 2022/23 ICLR, arXiv:2212.14052 | Zoology PyTorch (Apache-2.0); fast path FlashConv CUDA | not verified | 125M hybrid (H3+2 attn) beats Transformer by 1.0 PPL on OpenWebText; pure H3 within 0.4 PPL | Same Zoology/Based recall critique applies (fixed-size state) |
| Mamba-1 | Gu & Dao 2023, arXiv:2312.00752 | github.com/state-spaces/mamba, Apache-2.0; pure-Python core installable, fast path `selective_scan_cuda` | HF 130M–2.8B (Pile/SlimPajama) | 5× inference throughput vs Transformer; 3B ≈ 2×-size Transformer | Based: fixed-state recall struggle; Mamba-3 paper: real non-negative A cannot represent parity/rotation |
| Mamba-2 (SSD) | Dao & Gu 2024 ICML, arXiv:2405.21060 | same repo, Apache-2.0; `mamba2_simple.py` chunkwise form | HF 130M–2.7B | core layer 2–8× faster than Mamba-1 | Sacrifices expressivity vs Mamba-1 (A, via Mamba-3 paper) |
| Mamba-3 | Lahoti et al. 2026-03-16 ICLR, arXiv:2603.15569 — **verified exists** | github.com/state-spaces/mamba (`modules/mamba3.py`), Apache-2.0 | not verified on repo page 2026-12-10 | @1.5B +0.6pp avg vs GDN; MIMO +1.2pp; complex update solves state-tracking tasks Mamba-2 cannot | "Hyperscale Lottery" (arXiv:2604.07935, abstract checked): Mamba-3 edge-latency penalty +28% @880M, +48% @15M vs Mamba-1 |
| RetNet | Sun et al. 2023, arXiv:2307.08621 | Microsoft TorchScale (MIT badge verified), pure PyTorch | not stated on checked page | O(1) recurrent inference claims; no absolute throughput in abstract | Zoology suite member; fixed-decay recall caveat applies in kind |
| S4 | Gu et al. 2021/22 ICLR, arXiv:2111.00396 | github.com/state-spaces/s4, Apache-2.0; README: needs custom kernel/Pykeops for memory in PyTorch | WikiText-103 ckpt linked | 91% seq-CIFAR-10; 60× generation speed (abstract); LRA Path-X | LTI/non-selective; superseded for LM |
| S5 | Smith et al. 2022/23 ICLR Oral, arXiv:2208.04933 | github.com/lindermanlab/S5, MIT — **JAX, not PyTorch** | not stated | 87.4% avg LRA; 98.5% Path-X | — |
| RWKV-6 | Peng et al. 2024, arXiv:2404.05892 | github.com/RWKV/RWKV-LM, Apache-2.0; nanoRWKV pure-torch note in README | HF RWKV org (1.6B/3.1B Finch; Eagle 0.46–7.5B) | 1.12T-token training | Maintainer-reported loss spikes + mandatory fp32 state (README "Fixing RWKV-6 Spikes") |
| RWKV-7 | Peng & Zhang et al. 2025, arXiv:2503.14456 | github.com/RWKV/RWKV-LM, Apache-2.0; official path CUDA kernels | HF: Pile 0.1B/0.4B/1.4B, World-v3 0.1–2.9B (paper §6) | 0.19–2.9B; state 64×64/head | DAMI (arXiv:2610.41994) reports retrieval gains over random-init RWKV-7/GDN/KDA — init matters at least as much as family |
| xLSTM | Beck et al. 2024 NeurIPS, arXiv:2405.04517 | github.com/NX-AI/xlstm, Apache-2.0; sLSTM CUDA needs sm≥80 (**excludes T4**); native PyTorch backend exists | HF xLSTM-7B (separate community licence — check terms) | up to billions; 7B/2.3T tokens (later release) | none retrieved |
| Titans | Behrouz et al. (Google) 2024, arXiv:2501.00663 | **No official code found**; community reimplementation unverified | none verified | >2M context claims; needle accuracy (abstract) | "Titans Revisited" (arXiv:2510.09551): does not always beat established baselines; chunking + missing code hinder reproducibility |
| TTT layers | Sun et al. 2023 arXiv:2310.13807; LM 2024 arXiv:2407.04620 | github.com/test-time-training/ttt-lm-pytorch (MIT); repo warns pure-PyTorch training "will be slow" | none verified on repo page | 125M–1.3B; perplexity keeps dropping with context (A) | ParaTTT (arXiv:2610.38255): TTT-MLP sequential updates several× slower than chunkwise recurrences, approximate; SR-TTT (arXiv:2603.06642): exact-recall failure after eval-leak fix |
| DeltaNet | Yang et al. 2024, arXiv:2406.06484 | no official repo verified; FLA production kernels | none verified | 1.3B/100B tokens; beats Mamba/GLA PPL (abstract) | RWKV-7 comparison tables (A-side) |
| Gated DeltaNet | Yang et al. 2024 ICLR'25, arXiv:2412.06464 | github.com/NVlabs/GatedDeltaNet — **NVIDIA NC licence**; official PyTorch impl exists, FLA Triton recommended | **none** (repo FAQ) | 0.4B/15B recipe ≈4 h on 4 nodes (repo claim); beats Mamba2/DeltaNet (abstract) | Production Qwen3-Next hybrids add softmax layers + KV cache (repo) — not pure recurrent |
| Gated DeltaNet-2 | Hatamizadeh et al. 2026, arXiv:2605.22791 (NeurIPS 2026 per abstract) | github.com/NVlabs/GatedDeltaNet-2 — **NVIDIA NC licence**, Triton kernels | none stated on checked page | 1.3B/100B FineWeb-Edu; Wiki ppl 15.90 vs GDN 16.40; RULER MK-NIAH@4K 37.8 vs 27.8 (repo, A) | KDA+ (arXiv:2611.34051) & Flash-GDN2 (arXiv:2612.14177, Dec 2026): decoupled erase → non-normal amplification → training instability/divergence reports |

Cross-cutting independent anchors (all fetched): Zoology (arXiv:2312.04927): 70M
attention beats 1.4B gated-conv on associative recall; hybrids close 97.4% of the gap.
Based (arXiv:2402.18668): state-size↔recall tradeoff is fundamental for fixed-state
models. Hymba (arXiv:2411.13676): hybrid-head design exists precisely because pure SSM
heads are weak at recall. These three are the strongest independent evidence that a
pure fixed-state model at 10–30M must *prove* recall on T1/T3 (§05), not assume it.

## 4. Training-parallelism and precision constraints at Palimpsa scale

Fixed project constraints: pure PyTorch, fp16 autocast, seq 1024, micro-batch 16
(historical pairing), Kaggle T4 (sm75) ×2, local RTX 2050 (sm86) 4 GB.

| Class | Members | Pure-torch training at seq 1024? | Hard constraints found |
|---|---|---|---|
| FFT convolution | Hyena, S4D-style | Yes (`torch.fft`), no custom CUDA | Recall evidence negative (Zoology) |
| Chunkwise matmul (WY/SSD/parallel forms) | Mamba-2 SSD, DeltaNet, GDN, GDN-2, RWKV-7 (DPLR/WY claimed), mLSTM, RetNet chunkwise | Possible in principle; correct WY backward is the main engineering cost; official fast paths are Triton/CUDA (FLA) — licences vary (GDN/GDN-2 NC: reimplement from equations, do not copy code) | GDN-2 instability reports (above); chunk workspace memory at micro-batch 16×1024 must be profiled |
| Diagonal-decay cumulative form | RWKV-6 (nanoRWKV) | Yes, easiest | fp32 state mandatory (w≈1); documented LR/warmup spike fixes |
| Sequential scan only | sLSTM, TTT-MLP, Titans (practical impls), Mamba-1 pure-torch | Correct but slow: 1024 sequential steps × L layers of small kernels; TTT repo itself warns against pure-PyTorch training | sLSTM CUDA excludes T4 (sm75 < 8.0) |
| JAX-only official | S5 | Port required | — |

Precision: RWKV sources require fp32 recurrent state/decay under AMP; Mamba repo warns
SSM parameters must stay fp32 under AMP. Budget decode state and optimizer state
accordingly (state bytes ×2 vs fp16). Any candidate whose stability needs fp32 state
loses part of its nominal memory advantage — count it in §09 profiles, not after.

## 5. What the mathematics says about the three Palimpsa hypotheses (preview of 03)

- The delta rule `S ← S + β(x−ŷ)`-type correction (H3) is exactly the DeltaNet/GDN
  update with `ŷ = Sᵀk` — established prior art since fast-weight/LMS lineages
  (03 §H3 gives the full chain). Novelty cannot be claimed for the update itself.
- Data-dependent decay/write gating by token content (H1) is the selective-SSM /
  gated-linear-recurrence mechanism (Mamba Δ_t, RWKV w_t, GDN β_t/w_t, Titans surprise).
  A *predictive* (future-value) gate distinct from causal surprise would be a delta,
  but no audited source was found that learns value-of-information gating for LM
  writes — and the falsifier in §05/T3+T10 is precisely where such a gate must win.
- Per-channel multi-timescale decays (H2's linear skeleton) are standard: RetNet
  per-head γ, RWKV per-channel w, S4D/Mamba log-spaced Δ init. The *nonlinear coupled*
  version (fast→slow writes, slow→fast context with nonlinear mixing) breaks the
  associative/chunkwise parallel forms above and forces sequential training — a
  throughput cost that must be repaid by T3/T11 gains (03 §H2).

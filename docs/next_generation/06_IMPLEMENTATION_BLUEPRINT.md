# Implementation blueprint

## Modules and shapes

Create a separate proposed implementation, for example `palimpsa/cascade.py`, with a config and cache type. Keep the historical `PalimpsaLM` checkpoint format valid. Reuse `RMSNorm`, `MLP`, RoPE convention and optimizer policy where compatible. The legacy rotary helper accepts a shared row of positions; segment-local positions need per-batch gathers and the same split-half orientation. The legacy `attend` helper does not handle offset or document masks for the new path. [Current code](../../palimpsa/model.py) · [Existing attention helper](../../palimpsa/symbolic.py)

| Tensor | Shape | Contract |
|---|---|---|
| ids, targets, segments, positions, validity | `[B,L]` | Integer metadata except boolean validity; each segment is contiguous within its row |
| block input/output | `[B,L,d]` | Residual FP32 under project-style AMP; zero on pads |
| base query before head flattening | `[B,L,G,3,h]` | Head order `[probe, refine1, refine2]` inside each group |
| key and value | each `[B,G,L,h]` | Key is post-QK norm/RoPE; value unrotated |
| SDPA query heads | `[B,G,L_q,h]` or `[B,2G,L_q,h]` | Refine heads ordered by group; keys/values are shared or repeated by two only for the refine call |
| centered evidence and hidden bridge | `[B,L_q,k]`, `[B,L_q,r]` | Subtract and smooth-normalize in FP32 |
| correction | `[B,L_q,G,2,h]` | FP32 tanh and accumulation into base query, then RoPE and cast to the projection dtype |
| attention output before projection | `[B,L_q,G,3,h]` | Concatenate along the three-head axis, then flatten to `d` |
| FFN intermediate | `[B,L_q,f_l]` | Standard SwiGLU |
| logits or input to the tied projection | `[B,L_q,V]` or `[B,L_q,d]` | Expose all logits for tests and only requested rows for inference |

## Reference pseudocode

```python
def cascade_attention(a, positions, allow, cache=None):
    q = q_norm(Wq(a).reshape(B, Lq, G, 3, h))
    k_new = rope(k_norm(Wk(a).reshape(B, Lq, G, h)), positions)
    v_new = Wv(a).reshape(B, Lq, G, h)
    k, v = select_visible_bank(k_new, v_new, cache)  # [B,G,Lk,h]
    probe = sdpa(rope(q[:, :, :, 0, :], positions), k, v, allow)
    # sdpa wrapper returns [B,Lq,G,h] or [B,Lq,2G,h].
    c = (to_work_dtype(probe) - to_work_dtype(v_new)).flatten(-2)
    b = c * rsqrt(1 + c.square().mean(-1, keepdim=True))
    delta = 0.5 * to_work_dtype(W_up(W_down(b))).tanh()
    qr = to_work_dtype(q[:, :, :, 1:, :]) + delta.reshape(B, Lq, G, 2, h)
    qr = rope(qr, positions).reshape(B, Lq, 2 * G, h).to(q.dtype)
    refine = sdpa(qr, k, v, allow, repeat_kv=2).reshape(B, Lq, G, 2, h)
    joined = cat([probe.unsqueeze(-2), refine], dim=-2)
    return Wo(joined.reshape(B, Lq, d))
```

`to_work_dtype` promotes half/float32 to FP32 and preserves FP64 for numerical tests. Match this for reductions, residual Q addition and RoPE. Standard autocast may use FP16 matmuls inside the bridge. Check finite intermediate values before the tanh in the profiling harness. Both SDPA calls use scale `h**-0.5`, dropout zero, and a boolean mask with `True` allowing reads. Use the same assembly and K/V order in the unsplit ordinary block with group repetition three if necessary. Verify repeat-based reference vs native GQA on the exact build and GPU before using the latter. Do not retain expanded K/V in the persistent cache. [PyTorch SDPA semantics](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

## Packing, masks and cache

- **Train/eval windows.** Window-local position starts at zero. Consecutive documents use unique increasing segment IDs within a row. A valid EOS belongs to the document it terminates, and the next token starts a new segment. Adjacent EOS tokens create singleton segments. `ignore_index=-100` on pads, positions with unavailable targets, and positions predicting a token in the next segment. With historical `L+1` raw windows, score the last input position if its stored next token exists and stays in the same segment. Preserve an explicit valid bit since EOS and pad IDs may coincide. Task-prompts containing a BOS-like leading EOS are encoded as one explicitly declared segment, so that a leading marker can remain visible to that prompt. Never infer additional boundaries from generated data or padding when metadata is given. Scoring only uses shifted targets, never routing from those targets.
- **Padded reference.** `allow[b,0,t,u] = valid_q[t] & valid_k[u] & same_segment & (abs_index(u) <= abs_index(t))`. Each valid query has its own token as a key. For a pad row allow a dummy self/zero key to avoid all-masked kernel rows, then zero pad attention and residual outputs. Do not permit any valid query to read a dummy row. Empty input is rejected by the model API, and a standalone prefill needs a real token or caller-supplied BOS. Flag malformed segment IDs rather than masking discontinuous reuse by equality alone.
- **Fast paths.** A full single-segment square tensor uses `is_causal=True` and no explicit mask. Packed documents start with a shared boolean mask or with segment buckets that preserve exact support and scatter results back. Bucket only homogeneous length groups for the first mask-free parity test; any padding requires masks or exact length slicing. Record repacking costs, fallback and achieved backend for both calls. No new specialized kernels are a prerequisite for the prototype.
- **Prefill.** Compute K/V once per block, using the same mask and positions as training. Only final-document prefix entries are kept for continuation if a packed row ends with several segments. Return logits at the last valid token per request. If that token is a terminating EOS and the caller chooses a new document, discard the old cache and begin the new segment explicitly.
- **Decode.** Preallocate compact post-RoPE K and raw V tensors, one pair for each layer. Append the current token's K/V once before that layer's two reads, then query the valid slice of that same bank twice. For an unpadded single-token decode with keys already sliced to one document and through the current token, use `is_causal=False` with no mask. For multi-token append or padded batched decode use the explicit offset/segment mask with cached absolute indices, or an equivalent verified lower-right causal bias when the geometry permits. Standard non-square `is_causal=True` is upper-left in SDPA and would restrict queries to the wrong prefixes. With nonuniform lengths, preserve per-row lengths while compacting/bucketing; no shared padded bank read without masks. A request can fork by copying/aliasing immutable prefix slots with isolated appends. Clear logical cache lengths on reset. A terminating EOS ends generation unless the caller explicitly begins another document. An append past configured capacity is rejected; generation stops at the capacity. Sliding eviction and context extrapolation are separately specified experiments. [Offset causal bias](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial)

## Initialization, training and precision

- Draw bias-free matrices and `E` independently from `N(0,0.02²)`, except `W_O` and `W_Fdown` use `0.02/sqrt(2N)` standard deviation, and bridge `W_up=0` while `W_down` uses the normal draw. All RMS scale vectors start at one. Copy shared initial tensors only in mechanistic unit tests. Independent scratch training uses paired seeds, documented construction order and identical draws for common parameter shapes if the harness supports named initialization.
- Use FP32 model parameters, gradients and AdamW moments, CUDA FP16 autocast and `GradScaler`, or FP32/FP64 CPU reference. Keep optimizer decay groups and clipped unscaled gradients common across arms. Weight decay applies to rank-two parameters including the tied embedding; norms are exempt. Apply the WSD schedule and LR selection in the roadmap. Report attempted and successful updates, skip counts and exact data/RNG/optimizer/scaler state. Resume only with matching config, data, scheduler, packing and stage manifest.
- Start with the existing chunked reduction over full logits, with chunk rows set by the same manifest on every arm. Guard an all-ignored microbatch to avoid a zero denominator in existing `lm_loss`. Across uneven micros weight each loss by its valid target count divided by the update's total, or accumulate numerators before normalizing the gradients. An all-ignored update has no optimizer action and is logged. If memory demands tiled projection, recompute a tile's logits in backward, accumulate `dE` and `dHidden` without detaching the shared embedding lookup gradient, and validate FP32/FP64 parity. Use the same validated head implementation in every matched arm. [Existing loss and model](../../palimpsa/model.py) · [Training loop](../../palimpsa/train.py)
- For finite tests, compare manual masked attention first, gradient-check the bridge with nonzero `W_up`, then check the deliberate initialization zero-gradient on `W_down`. Use `clip_grad_norm_` after unscale. Record residual/bridge norms, relative correction, logit scale, nonfinite activations and AMP skips. Use FP32 score reductions in the reference and finite logits in both passes. Near-zero correction and very large finite probe magnitudes need targeted tests. [Acceptance tests](12_IMPLEMENTATION_HANDOFF.md)

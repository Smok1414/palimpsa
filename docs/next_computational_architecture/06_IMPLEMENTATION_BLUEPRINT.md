# Implementation blueprint

Build an isolated research module first. The current code has QK RMSNorm, RoPE, GQA replication for SDPA, independent SwiGLU blocks and chunked FP32 CE on an already materialized logits tensor. The stock sampler reruns the prefix at each step. Reuse its tokenization/masking semantics, RMSNorm, initialization conventions, the existing loss and the Base block API where possible. Add the equivalent cached Base path before measuring serving. Stock uncached generation would give an invalid speed comparison. [Model](../../palimpsa/model.py) · [Sampling](../../palimpsa/sampling.py) · [Training](../../palimpsa/train.py)

## Forward pseudocode

The CPU reproduction in the [handoff](11_IMPLEMENTATION_HANDOFF.md) is executable. This outline adds the intended training and serving interfaces.

```python
# Input to ordered block: x [batch, length, d].
z = in_proj(norm_mixer(x))
a, b, g = z.float().chunk(3, dim=-1)
a, b, g = a.tanh(), b.tanh(), g.sigmoid()
p, q = prepend_zero(torch.cat((a, b), dim=-1).cumsum(dim=1)).chunk(2, dim=-1)
r = prepend_zero((p[:, :-1] * b + sigma * q[:, :-1] * a).cumsum(dim=1))
t = arange(1, length + 1, device=x.device)
k = (t - width).clamp_min(0)
n = (t - k)[None, :, None]
pa, qb, rs = p[:, k], q[:, k], r[:, k]
a_win, b_win = p[:, 1:] - pa, q[:, 1:] - qb
m_win = r[:, 1:] - rs - pa * b_win - sigma * qb * a_win
order = m_win / n
features = torch.cat((a_win / n, b_win / n, g * (order / (1 + order.abs()))), dim=-1)
y = x + out_proj(features.to(z.dtype))
next_x = y + swiglu(norm_mlp(y))
```

Use one packed event/gate input GEMM and one output GEMM. Scan both first-order lanes together over time. Keep the scan branch outside reduced-precision accumulation. Convert its concatenated output once to the projection's desired precision. Save seed state only when requested by prefill; keep inference buffers outside autograd. Cache buffers are allocated once per request or bucket. In training never mutate a tensor saved for backward. Use ordinary autograd first. Prefix gathers can induce scatter-add overhead in backward; if this dominates, express the left prefixes as sliced and padded views of the time axis and recheck peak memory and gradients. Drop debug finiteness synchronization from steady-state profiling, retaining telemetry at matched cadence.

## Decode and SDPA

1. Embed the accepted token and use its request position. Iterate through the same layer map as training.
2. In a GQA block project the one row. Append its rotated K and unrotated V into preallocated compact banks. Read all valid rows. A one-row unpadded append can call SDPA with no mask and noncausal mode because all stored keys are eligible. A chunk uses an offset-aware mask, or the reference loops one row at a time. Repeat KV heads only in working tensors if target SDPA requires it. Record actual kernel selection and expanded allocations.
3. In a window block project the new row, evict only when full, append using FP32, and read the same concatenated feature. Write ring and summary together. An empty request prefill seeds chronological tail and summary from the vectorized formula. A model/config mismatch invalidates state. Fork operations copy or use correct copy-on-write state for every mutable bank and the ring.
4. Apply final norm and tie the output projection. Prefill emits the final valid logit per row unless the caller asks for every logit. Base uses the same positions, EOS policy, cache metadata, sample settings and head implementation.

Check first token, just before and after window width, more than one wrap, empty append behavior, short/long prefixes, same-batch row isolation, EOS within a sequence, cached chunk including a wrap, conditional mask of right padding, requests with unequal lengths, request forks and context cap. Configure a fixed amp mode and dtype policy for both paths. Compare uncached, cached, and reference over identical prefixes. Full cache request APIs, masks and device parity remain production integration work.

## Work units and integration boundary

- Preserve legacy checkpoint schema and Base loader defaults when adding a separate model config and decoder entry point in a future change. Check shape, layer map, sign, event width, vocabulary and absolute position policy on reload. Resume requires an exact recipe match including stream and optimizer state.
- Count the same scored targets, dropped/skipped steps, padded positions and stable checkpoints. AMP skips advance data exposure even when an update is skipped. Keep dropout disabled initially. Compare phase schedules and benchmark subsets identically.
- Start with single-stream equal-length CPU tensor tests. The next authorized work would measure CPU/CUDA forward, backward, bytes and cache kernels using the agreed profile protocol. Compare eager execution first. A fused scan or shared CE change is a later optimization requiring repeat parity and fair Base profiling. [Profile gates](08_EXPERIMENTAL_PROTOCOL.md)

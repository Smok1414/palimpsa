# Palimpsa Cascade

Palimpsa Cascade is an autoregressive decoder. Its repeated unit is an ordinary pre-norm GQA/SwiGLU block followed by a GQA/SwiGLU block with two dependent groups of query heads. An odd final block stays ordinary. All blocks have independent weights. The tokenizer, tied vocabulary matrix, full causal support within a document, RoPE, QK RMS normalization and residual stream follow the project baseline. [Configuration](model_configurations.json)

## Information flow

1. The block sees an input residual at each position that can already incorporate context from preceding blocks. Normalize it and write a Q vector for each head and one K/V pair for each group. Write the K/V only once, before either read.
2. In a Cascade block the first head of each group reads the entire allowed prefix including the current position. Take the difference between what the head read and the projected value at the current position. This is zero if the head can only see itself, and is invariant to a common shift of that group's values at fixed Q/K.
3. Mix the per-group differences through a bias-free, bounded low-rank projection. This lets a probe in one group influence queries in another. Add the result to each remaining head's normalized base query and rotate that sum with RoPE.
4. The remaining heads reread the same causal K/V with their adjusted queries. Concatenate all head outputs in the original order, project into the residual, then apply the FFN residual update. The uncentered probe output contributes directly alongside the refined outputs.
5. Normalize the final residual and project through the original tied embedding to obtain next-token logits. K/V are retained for subsequent input positions; both readouts and the correction are ephemeral.

```text
tokens → tied embeddings → [ordinary block → Cascade block] × floor(N/2)
        → optional ordinary block → RMSNorm → tied vocabulary head

Cascade block
  x → RMSNorm → Q_base, K, V
                   │   │  │
        probe Q ───┴───┴──┘ → causal probe read O_p ──────────┐
                               │                              │
                     Smooth(O_p − V_t) → bridge               │
                               │                              │
         base refine Q + correction → causal read of K,V → concat
                                                              │
  x ←──────────── add attention output ← output projection ──┘
  x ←──────────── add SwiGLU(RMSNorm(x))
```

The design spends an existing head budget on dependent retrieval. It tests a topological change at fixed dense matrix operations and KV cache payload. It gives a position a chance to resolve an intermediate referent within one modified block. Ordinary blocks preserve a fully parallel read elsewhere and allow the evidence assembled by Cascade to enter later K/V. Alternation is a conservative design choice, to be held fixed during confirmation. Dense FFN operations and the tied head still perform most learned transformations. A learned bridge can fail to extract semantic evidence or favor shortcuts.

The initial architecture uses no extra objectives, retrieval corpus, hard selection, test-time loops, persistent fast state or symbolic score bias. Both head groups use the same topology during training, prefill and generation. The historical SymA remains an experimental comparator. Routine controls isolate the context-dependent query change, the reference subtraction and runtime cost. [Math](05_MATHEMATICAL_SPECIFICATION.md) · [Blueprint](06_IMPLEMENTATION_BLUEPRINT.md) · [Ablations](09_EXPERIMENTAL_ROADMAP.md)

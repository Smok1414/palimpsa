# Selected architecture

Palimpsa Ordered Windows is a decoder with two block types. Use ordinary full-causal GQA at odd-numbered blocks and an ordered-window mixer at even-numbered blocks. Both types have pre-RMSNorm, two residual updates and SwiGLU. Projects use independent dense matrices per block. The tied vocabulary matrix is shared by embedding lookup and answer projection. [Geometries](configurations.json)

```mermaid
flowchart LR
    X[Token IDs] --> E[Tied embedding lookup]
    E --> A[Full causal GQA block]
    A --> U[Normalized window-block input]
    U --> W[Write bounded event pairs]
    W --> S[Rolling sums and signed pair products]
    U --> G[Current-token read gate]
    S --> O[Mix the three readout lanes]
    G --> O
    A --> D[Add mixer and SwiGLU updates]
    O --> D
    D --> F[Next block or final RMSNorm]
    F --> L[Tied vocabulary logits]
    A -. per-block rotated keys and values .-> KV[Append-only KV banks]
    W -. bounded event ring .-> S
```

The GQA stages read exact K/V over the allowed sequence prefix. Each window stage assigns two learned event coordinates per feature channel. Its first-order lanes summarize the separate event totals, while the third lane compares paired features at different positions in the window. The host residual bypass and the output gate can use the current token without altering cached event rows. Older rows in the ring are evicted when they leave the window. Later stages write their own evidence from the new residual. Within each GQA stage the KV rows remain immutable after append. There is no separate copy of the full unprojected residual in the cache. [State layout](05_MATHEMATICAL_SPECIFICATION.md)

The signed feature combines many ordered interactions in one mixer. It expresses pairwise order in a learned space, and does not resolve arbitrary variable bindings or all higher-order compositions. Further blocks can turn these features into new events and let later GQA consume them. That is a change in the available intermediate representation rather than a claim of increased depth. The commutative twin exposes the corresponding symmetric pair statistic with the same projections, scan stages, shapes and parameter count. [Counterfactuals](08_EXPERIMENTAL_PROTOCOL.md)

Use the same packed-stream EOS behavior as plain Base. There are no new labels, extra vocabulary passes, external memories, latent tokens or repeated shared blocks. The baseline objective retains the existing small log-normalizer penalty. Choose a single window size of 128 for the prototype and hold it across scale. That is a proposed engineering choice, with an explicit dilution and locality risk. [Implementation](06_IMPLEMENTATION_BLUEPRINT.md) · [Failure modes](10_FAILURE_MODES.md)

# Reserve — partially shared SwiGLU basis

The research question is whether adjacent layers can use a common subset of nonlinear feature directions while keeping layer-specific activation conditions. The input embedding, attention, RoPE, norms, document rules, cached decode and tied output use the plain Base GQA architecture and the new experimental boundary protocol. Share weights within each pair `(1,2), (3,4), ...`, with independent shared tensors in different pairs. An odd final layer is ordinary.

After a layer's attention update form `a=RMSNorm(y)`. For each pair choose `s=3f_0/8` shared channels and widened total width `f=9f_0/8`. Use these tensors:

| Matrix | Shape | Ownership |
|---|---|---|
| `U_s`, `D_s` | `[s,d]`, `[d,s]` | One parameter object each per pair |
| `G_l` | `[f,d]` | Entirely private to each layer |
| `U_l`, `D_l` | `[f−s,d]`, `[d,f−s]` | Private to each layer |

Compute `g=SiLU(G_l a)`, `u=concat(U_s a,U_l a)`, `m=g⊙u`, and `y'=y+D_s m[:s]+D_l m[s:]`. Gradients sum from both uses of `U_s,D_s` without detaching. Use standard residual-scaled output initialization for both down slices and standard normal initialization for up/gate. Check finite gradients under different activation distributions in the two layers before training. No additional loss or cache state, and no iterative convergence requirement. During cached generation both layers still execute their own FFN and use distinct attention caches. A compact resident state is distinct from an optional inference packed weight buffer created once for the frozen checkpoint.

Pair FFN storage `6df−2ds=6df_0`; matrix work executes `6df` multiplications/accumulations per token across the pair, an increase of `2ds` over the baseline pair. KV bytes and attention pair FLOPs remain at regular GQA shape. Activation storage uses widened `f` for those layers. For 10M, each pair shares 384 channels out of 1,152. The extra dense work across the three pairs is 884,736 multiply-adds per token (2 operations each in the accounting). Exact overall counts and larger shapes are in the [configuration JSON](model_configurations.json).

## Decisive experiment

Use a paired factorial of sharing (independent/partial) and width (base/widened). Base width with sharing tests compression at fixed dense work but smaller weight capacity, while `9f_0/8` with sharing restores the same parameter count. Untied widened is a width-only mechanism control with more weights. Compare end-to-end profiles and equal-time scheduled endpoints before interpreting width as a capability improvement. Sum both layers' gradient contributions in a tiny reference test, and report gradient cosine by pair on dev, channel utilization and data efficiency at several frozen token points. The design may fail through gradient interference, loss of layer specialization, redundant features, or slow split GEMMs. Inspect an ordinary dense concatenation implementation and measure the packed-weight cost in training and serving.

Cross-layer tying and shared weight bases are known. There is no priority claim for a partial up/down tie. This variant makes independent gates and exact reallocation explicit and can be tested with common dense kernels. Keep it on hold unless the lead hypothesis closes and its own profile and task-composite gates have a defensible budget. [Subformer](https://aclanthology.org/2021.findings-emnlp.344/) · [Basis Sharing](https://arxiv.org/html/2410.03765) · [Gate protocol](09_EXPERIMENTAL_ROADMAP.md)

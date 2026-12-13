# Source register and evidence boundaries

Public-source review dated 2026-12-05. Results from papers and model cards are the authors' measurements. Local readbacks are archived measurements from earlier Palimpsa runs. The new calculations and integer/reference CPU checks can be reproduced within this directory. The search covered mechanism names, author repositories, robust interval outliers, learned boxes, persistent recurrent stacks, finite-state filters and multiresolution sequence models. Priority and absence of unpublished work cannot be established by this search.

## Primary architecture references

| Source | What the report takes from it |
|---|---|
| [MIRAS, equations 24–28, §§5–6 and Table 2](https://arxiv.org/html/2504.13173v1) · [Google authors' account](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/) | Specific Moneta, Yaad and Memora updates, chunk-boundary gradient approximation, and scale of the LM comparisons |
| [StateHead paper](https://aclanthology.org/2026.babylm-main.40/) · [Release and implementation](https://huggingface.co/haybales/statehead-10m) | Direct small-model evidence, hardware and recipe, gates, total versus state size, grammar/semantics split |
| [RWKV-7](https://arxiv.org/abs/2503.14456) · [Authors' implementation](https://github.com/BlinkDL/RWKV-LM) | Input-dependent generalized delta update, finite-state construction, released scale |
| [xLSTM, including Table 7](https://arxiv.org/html/2405.04517v1) · [NX-AI implementation](https://github.com/NX-AI/xlstm) | Matrix cell, stabilization, actual sizes and kernel limitations |
| [Mamba-2 / SSD](https://arxiv.org/abs/2405.21060) · [Reference implementation](https://github.com/state-spaces/mamba) | Structured recurrence and hardware-oriented chunking, scope of kernel speed claim |
| [Fast weight programmers](https://arxiv.org/abs/2102.11174) · [Tony Plate's doctoral thesis](https://redwood.berkeley.edu/wp-content/uploads/2024/08/Tony-Plate-thesis.pdf) | Delta-style updates and distributed binding, collision and retrieval limits |
| [Titans](https://arxiv.org/html/2501.00663v1) · [MesaNet](https://arxiv.org/abs/2506.05233) | Online optimization, deep memory costs, locally optimal regression alternative |
| [Huginn](https://arxiv.org/abs/2502.05171) · [Coconut](https://arxiv.org/abs/2412.06769) | Depth reuse and latent positions, distinct supervision and serial costs |
| [Dynamic Layer Tying](https://arxiv.org/html/2401.12819v1) · [Adaptive Computation Time](https://arxiv.org/abs/1603.08983) | Training-time sharing map versus input-dependent halting |
| [DenseFormer](https://arxiv.org/abs/2402.02622) · [Key-Value Memory Networks](https://arxiv.org/abs/1606.03126) | Cross-depth communication, immutable evidence bank versus repeated reads |

## Prior art that limits the five novelty claims

| Candidate | Closest sources | Consequence |
|---|---|---|
| A | [Stack LSTM](https://aclanthology.org/P15-1033/) | Persistent state restoration already exists. The cheap affine parent forest and the LM ablation are the proposed allocation |
| B | [Robust set-membership state estimation](https://webperso.ensta.fr/jaulin/paper_sauce_automatica.pdf) · [Q-intersection algorithms](https://cdn.aaai.org/ojs/9117/9117-13-12645-1-2-20201228.pdf) · [Query2Box](https://snap.stanford.edu/query2box/) | Classical estimation tolerates bad measurements; learned boxes represent conjunction. The special-case exact theorem is insufficient for a model novelty claim |
| C | [Multiresolution convolutional memory](https://proceedings.mlr.press/v202/shi23f.html) | Wavelet-like time contrasts in sequence models already exist |
| D | [Rational recurrences](https://aclanthology.org/D18-1152/) | Training neural sequence filters through finite-state forward products has precedent |
| E | [Dilated recurrent networks](https://arxiv.org/abs/1710.02224) | Short paths at exponentially spaced lags have precedent |

## Project and provider provenance

The [local audit](02_RESEARCH_FINDINGS.md) links the distinct S2, GQA-7, Cascade and transfer artifacts behind each number. The [earlier depth bibliography](../computational_depth_research/13_SOURCES.md) and [catalog](../computational_depth_research/mechanism_catalog.json) contain additional contextual work. The [resource audit](01_RESOURCE_AUDIT.md) gives provider sources beside each offer, includes separate country/payment/expiry fields and distinguishes public policy from the owner's last balance. It uses no account evidence beyond owner statements and pre-existing local readbacks.

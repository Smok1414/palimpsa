# Cost of the five designs

## Counting convention

The labels 10M, 30M and 100M target **non-embedding** weights. Proposed (width d, layers L) are (384,6), (576,8), (768,12). Feed-forward width m rounds to the nearest multiple of 16. These are new shapes. All counts below follow the bias-free definitions in [the designs](05_NEW_ARCHITECTURES.md). Active means unique trainable weights reached in one ordinary prediction with a full-vocabulary head. Executed counts dense matrix weight applications per token, with multiplicity. Add d indexed reads for the input embedding if counting memory accesses. A tied vocabulary still executes a full matrix at output. Source IDs, indices, implicit scan operations and the repair rule have no trainable weights.

Let k=(3,4,3,5,3) and e=(3,4,3,5,7) for A through E. Trunk=L(kd²+2dm), total=active=trunk+Vd, applied=L(ed²+2dm)+Vd. Forward dense FLOPs=2·applied, approximate training dense FLOPs=6·applied for forward, weight and input gradients. One multiply-add counts twice. This estimate excludes state work itemized below, normalization, nonlinearities, CE, recomputation and optimizer work. Every row predicts the same vocabulary, once per token.

| Target M | Design | m | Non-embed | Total | Active | Executed/token | Fwd dense MF/token | Train dense MF/token | Saved MiB | Decode state MiB |
|---:|:--|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | A | 1600 | 10,027,008 | 22,315,008 | 22,315,008 | 22,315,008 | 44.63 | 133.89 | 82.5 | 0.079 |
| 10 | B | 1408 | 10,027,008 | 22,315,008 | 22,315,008 | 22,315,008 | 44.63 | 133.89 | 213.0 | 4.406 |
| 10 | C | 1600 | 10,027,008 | 22,315,008 | 22,315,008 | 22,315,008 | 44.63 | 133.89 | 100.5 | 0.571 |
| 10 | D | 1216 | 10,027,008 | 22,315,008 | 22,315,008 | 22,315,008 | 44.63 | 133.89 | 118.5 | 0.009 |
| 10 | E | 1600 | 10,027,008 | 22,315,008 | 22,315,008 | 25,853,952 | 51.71 | 155.12 | 82.5 | 0.031 |
| 30 | A | 2384 | 29,933,568 | 48,365,568 | 48,365,568 | 48,365,568 | 96.73 | 290.19 | 164.5 | 0.158 |
| 30 | B | 2096 | 29,933,568 | 48,365,568 | 48,365,568 | 48,365,568 | 96.73 | 290.19 | 425.5 | 11.109 |
| 30 | C | 2384 | 29,933,568 | 48,365,568 | 48,365,568 | 48,365,568 | 96.73 | 290.19 | 200.5 | 1.143 |
| 30 | D | 1808 | 29,933,568 | 48,365,568 | 48,365,568 | 48,365,568 | 96.73 | 290.19 | 236.5 | 0.018 |
| 30 | E | 2384 | 29,933,568 | 48,365,568 | 48,365,568 | 58,982,400 | 117.96 | 353.89 | 164.5 | 0.062 |
| 100 | A | 4272 | 99,975,168 | 124,551,168 | 124,551,168 | 124,551,168 | 249.10 | 747.31 | 380.2 | 0.316 |
| 100 | B | 3888 | 99,975,168 | 124,551,168 | 124,551,168 | 124,551,168 | 249.10 | 747.31 | 902.2 | 26.812 |
| 100 | C | 4272 | 99,975,168 | 124,551,168 | 124,551,168 | 124,551,168 | 249.10 | 747.31 | 452.2 | 2.285 |
| 100 | D | 3504 | 99,975,168 | 124,551,168 | 124,551,168 | 124,551,168 | 249.10 | 747.31 | 524.2 | 0.035 |
| 100 | E | 4272 | 99,975,168 | 124,551,168 | 124,551,168 | 152,862,720 | 305.73 | 917.18 | 380.2 | 0.123 |

## Temporal work beyond GEMMs

All expressions in this table are **per layer**, added to the dense term. B is minibatch size in the cost equations, T prompt length. Generate one token at a time. Total training work scales with B·T times the per-token arithmetic, and backward visits the temporal graph or recomputes it. Training FLOPs for comparisons and index movement would be a misleading proxy for elapsed time.

| Design | Prefill/training work | One decode step | Critical dependency / traffic |
|---|---|---|---|
| A | Binary lifting, at most ceil(log₂ T) affine compositions per position. Each costs ~3d arithmetic ops and an indirect parent read. O(BTd log T). | O(d), ~3d affine ops plus gates, one stack save/load on a marker | Precompute parent indices, then log T synchronization rounds. Eager backward can store every round |
| B | Two work-efficient scans and a merge per window give O(BTd) comparisons/selects, O(log W) span. Each merge selects 2 out of 4 for two sides per channel. Repair inspects at most two candidate projections across d coordinates | Raw ring reference O(Wd) comparisons, O(d) projection arithmetic. At the largest W this scans 2·512·d FP32 endpoints per layer per token | At 10M the B ring stores 4.406 MiB. A full-window naive decode reads about that many bytes per token before general model traffic. Recompute can erase cache advantages |
| C | O(BTd) scan and fixed gathers. Three sum operands per contrast coordinate, ~5d add/scale ops plus modulation | O(d) arithmetic, up to 3 reads per channel and 1 write | FP32 prefix cancellation, rebase latency spikes |
| D | O(BTHn³), about 2n²d FLOPs per full matrix combine plus row softmax. A parallel prefix uses O(T) combines and O(log T) depth | About 2nd FLOPs across the H=d/n vector–matrix products | Tiny matrix products may underutilize the GPU. Long products mix states |
| E | Three rounds, O(BT·3d) state ops outside the counted repeated GEMMs | Three sequential nonlinear updates, O(3d) elementwise operations | Short receptive field and repeated matrix loads. Batching helps training more than single-stream generation |

## What the memory estimate includes

Saved column uses B=1,T=1,024, **one specified retention budget**, LBT(4m+cd) bytes, c=(20,80,28,40,20). Two FP16 FFN tensors contribute 4m. Per token and layer budget four FP16 d-vectors (8d bytes) for shared input, normalization and residual intermediates. Additional planned buffers: A three FP32 affine/state vectors (12d), B two endpoint summaries each containing four FP32 values and four int32 IDs (64d) plus two FP32 projections (8d), C five FP32 prefix/band buffers (20d), D two 4d-wide FP32 transition buffers (32d), E six FP16 round buffers (12d). These are layouts for estimating a custom recompute-backed implementation. Eager autograd, temporary sort buffers, index tensors, inputs to the full head and kernels can use substantially more. Window refills, reset metadata and allocator overhead are excluded. No device peak was measured.

Decode state assumes batch one, counts the persistent **temporal** tensor payload across all layers and no KV. A uses FP32 (8 saved parents + live)·dL, B stores two FP32 endpoints per coordinate per slot with chronological IDs inferred from ring positions, C stores 65 FP32 prefix vectors per layer, D uses FP32 dL, E uses FP16 7dL. Ring controls add a few integers per layer and stream. Beam search multiplies mutable state unless a correct sharing/copy policy is implemented.

For FP32 weights+gradients+two Adam moments allow 16·total bytes before activations and temporaries. At B=1 the B candidate thus needs roughly 0.33/0.72/1.86 GiB for these four arrays at the three sizes. An unchunked FP32 [1,1024,32000] logit tensor adds 125 MiB. At B=16 the 100M B saved-tensor estimate alone exceeds 14 GiB. The RTX 2050 has 4 GB per the owner. A 10M B=1 inference or reference profile looks plausible. Claiming a fitting 100M training configuration would require measuring allocator peaks. The two T4s run independent arms and do not pool VRAM. Keep microbatch 16 for historical comparisons or designate a new paired study with the same smaller microbatch everywhere.

## Throughput and engineering cost

Historical sustained 10M Base was 36,904 tok/s on T4. Across 435,027,968 targets, worker time was 12,084.81 s (3.36 h). For GQA-7 it was 13,819.121 s (3.84 h). The observed medians differ from target count divided by worker time. [Training readback](../../runs/gqa7/t4_train_v16_readback.json)

For an explicit **sensitivity calculation**, assume effective dense throughput from 36,904 tok/s × 6 × 21.731M Base weights ≈ 4.81 TFLOP/s. At that same effective rate the B dense terms imply roughly 35.9k/16.6k/6.4k training tok/s at the three sizes. At half this effective rate the corresponding scenarios are 18.0k/8.3k/3.2k. These are arithmetic scenarios, neither bounds nor T4 forecasts. They omit the cost of scans, peak-memory changes and the difference in baseline attention work. For A/C/D the same dense arithmetic gives the same scenarios; E requires the larger train column. Actual NLL, generation accuracy and tokens/s for all five are unknown. No speedup credit enters the decision.

Implementation estimates in person-days for one engineer, assuming existing loader/CE and no custom CUDA: A 2–4 (parent builder, cache and parity), B 3–6 (witness oracle, segmented scan, eviction, gradients and profiling), C 1–2 (ring, contrasts and numerical drift), D 2–3 (batched scan, stability and parity), E 1–2 (tied causal shifts and rings). Allow an additional 1–2 days shared for matched evaluation and timing. These planning ranges count roughly half to one day per listed subsystem plus integration. Kernel engineering is outside them. The CPU discriminator in the plan is a smaller unit of work. A paid estimate becomes meaningful from measured p50/p95, free capacity and the owner's current rate. Research performed here used zero cloud hours and zero dollars.

<details><summary>Regenerate the table with standard Python</summary>

~~~python
V,T,B = 32000,1024,1
for target,d,L in [(10**7,384,6),(3*10**7,576,8),(10**8,768,12)]:
    for name,k,e in [("A",3,3),("B",4,4),("C",3,3),("D",5,5),("E",3,7)]:
        m=16*round((target/L-k*d*d)/(2*d*16))
        trunk=L*(k*d*d+2*d*m)
        total=trunk+V*d
        applied=L*(e*d*d+2*d*m)+V*d
        windows=[min(512,32*2**j) for j in range(L)]
        # FP32 recurrent arithmetic except E's hidden rings, which use FP16.
        cache={"A":4*d*L*9,"B":8*d*sum(windows),"C":4*(65)*d*L,
               "D":4*d*L,"E":2*7*d*L}[name]
        # Defined saved-tensor budget per token per layer in chapter 07.
        coeff={"A":20,"B":80,"C":28,"D":40,"E":20}[name]
        act=B*T*L*(4*m+coeff*d)
        print(f"| {target//10**6} | {name} | {m} | {trunk:,} | {total:,} | {total:,} | {applied:,} | {2*applied/1e6:.2f} | {6*applied/1e6:.2f} | {act/2**20:.1f} | {cache/2**20:.3f} |")
~~~

</details>

"""Paired summaries, accounting and integrity manifest for the depth diagnostic."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.depth_study import OUT, ROOT, MODELS, DOMAINS, get, save, sha

TASKS=("arc_easy","arc_challenge","hellaswag","piqa","mathqa","arithmark3","lambada","programming","generation")
KINDS=("native","extra","matched")


def compare(groups, seed=36191):
    """Each group is a paired item-level difference vector within a fixed stratum."""
    rng=np.random.default_rng(seed)
    result=np.zeros(4000)
    for group in groups:
        v=np.array(group,dtype=float)
        result+=v[rng.integers(len(v),size=(len(result),len(v)))].mean(1)/len(groups)
    return dict(delta=float(np.mean([np.mean(v) for v in groups])),ci=np.quantile(result,[.025,.975]).tolist())


def main():
    locked=get("locked.json")
    verify=get("verification.json")
    assert get("endpoint_complete.json")["source_unchanged"]
    report=["# Training-free depth recurrence · frozen diagnostic",
        "Four pretrained transformers served as research platforms for the non-transformer Palimpsa program. One extra-depth and one six-pass replacement schedule per model were selected exclusively by development macro NLL. All comparisons share the same held-out items, frozen weights and decoding rule.",
        "## Independent final NLL and choice accuracy",
        "NLL is the equally weighted mean over web, code and math documents. The accuracy difference averages the six multiple-choice tasks with normalized scoring. Intervals use 4,000 paired within-stratum bootstrap replicates, conditional on these tasks. There is no multiplicity adjustment.",
        "| Model | Schedule (1-based) | Depth | NLL | Δ NLL [95% interval] | Choice Δ pp [95% interval] |",
        "|---|---|---:|---:|---|---|"]
    summary={}
    detail=[]
    dynamics=[]
    billing=[]
    functions=[]
    zero=[]
    trace=[]
    for name in MODELS:
        summary[name]={}
        devrows=[json.loads(l) for l in (OUT/(name+"_dev.jsonl")).read_text().splitlines()]
        for t in (1,2,3,4,8):
            eligible=[r for r in devrows if r["kind"]==("native" if t==1 else "extra") and r["T"]==t]
            best=min(eligible,key=lambda x:x["macro"])
            dynamics.append((name,t,len(eligible),best["macro"],np.median([r["macro"] for r in eligible]),max(r["macro"] for r in eligible)))
        start=locked[name]["extra"]["start"]
        for t in (1,2,3,4,8):
            candidates=[r for r in devrows if (r["kind"]=="native" if t==1 else
                        r["kind"]=="extra" and r["start"]==start and r["width"]==1 and r["T"]==t)]
            point=candidates[0]
            z=np.array([point["hidden"][d][start+t-1] for d in DOMAINS]).mean(0)
            trace.append((name,start+1,t,*z))
        native_nll=get(name+"_native_nll.json")
        by_arm={}
        for kind in KINDS:
            prefix=f"{name}_{kind}_"
            nll=get(prefix+"nll.json")
            serve=get(prefix+"serving.json")
            results={t:get(prefix+t+".json") for t in TASKS}
            by_arm[kind]=results
            diffs={t:np.array([int(row["correct"]) for row in results[t]["records"]])-
                np.array([int(row["correct"]) for row in by_arm["native"][t]["records"]]) for t in TASKS}
            nll_ci=compare([np.array(nll["documents"][d])-native_nll["documents"][d] for d in DOMAINS])
            choice_ci=compare([diffs[t] for t in TASKS[:6]])
            choice_ci={k:(100*v if isinstance(v,float) else [100*x for x in v]) for k,v in choice_ci.items()}
            def interval(x):return f"{x['delta']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
            order=serve["order"]
            report.append(f"| {name} | {kind} {','.join(str(i+1) for i in order)} | {len(order)} | {nll['macro']:.4f} | {interval(nll_ci)} | {interval(choice_ci)} |")
            summary[name][kind]=dict(order=order,nll=nll["macro"],nll_paired=nll_ci,choice_pp_paired=choice_ci,
                tasks={t:dict(n=v["n"],correct=v["correct"],seconds=v["seconds"],seconds_per_correct=v["seconds_per_correct"],paired=compare([diffs[t]])) for t,v in results.items()},
                profile={k:v for k,v in serve.items() if k!="samples"},dispatch=verify["dispatch_counts"][name+"/"+kind])
            for t in TASKS:
                ok=results[t]["correct"]
                n=results[t]["n"]
                time=results[t]["seconds_per_correct"]
                detail.append(f"| {name} | {kind} | {t} | {ok}/{n} | {results[t]['seconds']:.2f} | "+(f"{time:.3f}" if time is not None else "undefined")+" |")
                if kind=="native" and ok==0:zero.append(name+"/"+t)
            dispatch=verify["dispatch_counts"][name+"/"+kind]
            billing.append(f"| {name} | {kind} | {serve['stored']:,} / {serve['active']:,} | {serve['depth']} | {serve['prefill_flops']/1e9:.3f} / {serve['decode_flops_prefix64']/1e6:.2f} | {dispatch['prefill']/1e9:.3f} / {dispatch['decode']/1e6:.2f} | {serve['prefill_ms']:.2f} / {serve['prefill_tokens_s']:.0f} | {serve['decode_ms_p50']:.2f} / {serve['decode_ms_p95']:.2f} / {serve['decode_tokens_s']:.1f} | {serve['max_allocated_bytes']/2**20:.1f} |")
            gen=results["generation"]
            functions.append(f"| {name} | {kind} | {results['lambada']['correct']}/128 | {results['programming']['correct']}/32 | {gen['correct']}/24 | {np.mean([r['repeated_trigram'] for r in gen['records']]):.3f} | {sum(r['early_eos'] for r in gen['records'])}/24 |")
    report+=["## Depth, stability and saturation on development","Each row covers all legal placements and widths at that T. Repeating a block eight times executes up to 27 layers. Per-domain and per-layer RMS, relative update norm and cosine are preserved in the four development JSONL files.","| Model | T | Schedules | Minimum NLL | Median NLL | Maximum NLL |","|---|---:|---:|---:|---:|---:|"]
    report += [f"| {n} | {t} | {k} | {lo:.4f} | {md:.4f} | {hi:.4f} |" for n,t,k,lo,md,hi in dynamics]
    report+=["The same single layer is tracked at all T within each checkpoint, using the start of its development-selected extra schedule. Statistics are means over the first development mini-batch of each domain at the last application of the repeated layer. A smaller relative update can coexist with growth in the residual norm and worsening NLL.",
        "| Model | Layer | T | Residual RMS | Relative change | Input–output cosine |","|---|---:|---:|---:|---:|---:|"]
    report += [f"| {n} | {l} | {t} | {r:.3f} | {u:.3f} | {c:.4f} |" for n,l,t,r,u,c in trace]
    report+=["## Functional and free output","LAMBADA requires the full final word. Python pass counts require a generated arithmetic expression that passes all five hidden inputs. These templated functions cover a small subset of programming. Prose exact match compares the first four freely generated tokens to the reference. Alternative valid prose can score zero. The JSON outputs retain the continuation and reference.","| Model | Arm | LAMBADA | Python pass@1 | Prose exact | Repeated trigrams | Early EOS |","|---|---|---:|---:|---:|---:|---:|",*functions,
        "Zero-baseline endpoints (descriptive only): "+(", ".join(zero) if zero else "none")+". Low counts and chance-level choice results limit task-level claims. The six-task macro excludes the free-generation and functional probes.",
        "## Compute and serving","Local RTX 2050, FP32, batch one. Prefill uses 64 tokens, decode adds 16 tokens per repetition. Medians and p95 exclude two warmups. Decode throughput is total tokens divided by measured time. VRAM is peak PyTorch allocation for this serving workload, including weights. Per-task evaluation timings include scoring and preprocessing after data load. The same-depth substitutions leave the skipped layer stored and inactive.",
        "| Model | Arm | Unique stored / used | Depth | Analytic prefill GF / decode MF | Dispatch prefill GF / decode MF | Prefill ms / tok/s | Decode p50 ms / p95 ms / tok/s | Peak MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",*billing,
        "Analytic FLOPs include executed linear maps, a single tied vocabulary projection and ideal causal attention pairs. Dispatch FLOPs use PyTorch operator registrations and can count dense prefill attention; neither method counts every scalar instruction. No weight gradients, LoRA, adapters or optimizer. Kaggle GPU-hours and cloud spending are zero. The current Kaggle balance was not read for local inference.",
        "## Counts and seconds per correct answer","Each task uses the same cases for all schedules. Accuracy uses normalized candidate likelihood for the six choice tasks. Raw choices and paired item-level outcomes are in each task JSON file. Elapsed seconds divided by correct answers includes failed requests. Undefined denotes zero correct.",
        "| Model | Arm | Task | Correct / evaluated | Seconds | Seconds per correct |","|---|---|---|---:|---:|---:|",*detail,
        "## Provenance and limitations",
        "Development and final use different validation documents with unique first-64-token fingerprints. No benchmark outcomes entered selection. Earlier project work evaluated these public benchmark releases; pretraining contamination has not been audited. This is a sampled diagnostic, not a full benchmark leaderboard. B/S and A2/A3 have different historical training exposures, so compare schedules within checkpoint. The time-matched interpretation is limited to the measured local hardware; identical operation counts do not ensure identical latency.",
        "Native full-forward identity was checked on each checkpoint. Future-token perturbations and incremental cache comparisons cover both selected arms and the maximum-depth triple-block stress schedule. Key/value and cumulative forget states are separately allocated for each layer occurrence. All source checkpoint hashes were rechecked after inference. Raw tables, public dataset fingerprints, sampled IDs, frozen schedule selection and test logs are in this directory."]
    stress=verify["longest_schedule_checks"]
    cache_max=max(v["cache_max"] for v in stress.values())
    future_max=max(v["future_max"] for v in stress.values())
    report.append(f"At 27 passes the largest absolute cached/full-logit difference over the four checkpoints was {cache_max:.3g}, and the largest earlier-logit change after future perturbation was {future_max:.3g}. Reference choice predictions were cross-checked on three questions per task per checkpoint. The held-out scoring and profiling invocation took {get('endpoint_complete.json')['seconds_this_invocation']:.2f} seconds, excluding development, the serving grid and verification.")
    report.append("Reproduce in a fresh output directory using the constants in scripts/depth_study.py: run depth_study.py, depth_endpoint.py, depth_verify.py and depth_report.py in that order. Start from the retained protocol and original checkpoint files, with the same PyTorch build, FP32 and local dataset bytes. The initial CPU suite found that a globally cached inference-mode causal mask could be reused by a later gradient check. The mask factory now creates ordinary boolean tensors, which preserves its values for the inference runs.")
    recurrent=[summary[m]["extra"] for m in MODELS]
    if all(r["nll_paired"]["ci"][0]>0 for r in recurrent):
        report.insert(1,"**Result. Each development-selected extra pass worsened held-out NLL, with a positive paired lower bound for the increase on all four checkpoints.** This finding applies to these frozen schedules and checkpoints.")
    efficiency=["### Fixed wall-time throughput on the six choice tasks","Aggregate scored correct answers divided by measured benchmark seconds across the six fixed, equally sized task subsets. This is observed throughput for this workload and implementation. The equal-depth substitutions provide the separate equal-FLOP comparison.",
                "| Model | Native correct/min | Extra correct/min | Matched correct/min |","|---|---:|---:|---:|"]
    for name in MODELS:
        rates=[]
        for kind in KINDS:
            results=summary[name][kind]["tasks"]
            rate=60*sum(results[t]["correct"] for t in TASKS[:6])/sum(results[t]["seconds"] for t in TASKS[:6])
            rates.append(rate)
            summary[name][kind]["choice_correct_per_min"]=rate
        efficiency.append("| "+name+" | "+" | ".join(f"{v:.1f}" for v in rates)+" |")
    report[report.index("## Provenance and limitations"):report.index("## Provenance and limitations")]=efficiency
    idx=report.index("## Counts and seconds per correct answer")
    sweep=["### Serving as T increases","The 48 additional measurements use a fixed central placement for each width and the same development prompt. They are descriptive. The locked endpoint schedules were unchanged. Each cell gives median prefill milliseconds / average decode tokens per second / peak allocated MiB.",
           "| Checkpoint | Width | T=2 | T=3 | T=4 | T=8 |","|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        grid=get(name+"_serving_grid.json")
        for width in (1,2,3):
            values=[grid[f"width{width}_T{t}"] for t in (2,3,4,8)]
            sweep.append("| "+name+" | "+str(width)+" | "+" | ".join(f"{v['prefill_ms']:.1f} / {v['decode_tokens_s']:.1f} / {v['max_allocated_bytes']/2**20:.1f}" for v in values)+" |")
    report[idx:idx]=sweep
    report.insert(report.index("## Functional and free output"),"![Development loss and residual RMS versus tied applications](depth_curves.png)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for name in MODELS:
        points=[p for p in dynamics if p[0]==name]
        axes[0].plot([p[1] for p in points],[p[3] for p in points],marker="o",label=name)
        pts=[p for p in trace if p[0]==name]
        axes[1].plot([p[2] for p in pts],[p[3] for p in pts],marker="o",label=name)
    for ax,title,y in zip(axes,("Best placement at each T","Same layer across T"),("Development NLL (nat/token)","Residual RMS after last pass")):
        ax.set(title=title,xlabel="Total applications (T)",ylabel=y,xticks=(1,2,3,4,8))
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"depth_curves.png",dpi=160)
    plt.close(fig)
    save("summary.json",dict(models=summary,development_growth=dynamics,hidden_stability=trace,zero_baselines=zero))
    (OUT/"REPORT.md").write_text("\n\n".join(report).replace("|\n\n|","|\n|")+"\n","utf8")


if __name__=="__main__":
    main()


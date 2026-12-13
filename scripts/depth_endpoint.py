"""Score the locked schedules once and persist each completed endpoint."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.depth_study import (ROOT, OUT, DEVICE, MODELS, DOMAINS, FrozenDepth, check, get,
                                 load_checkpoint, nll, save, setup, sha, tensors, weight_path)
from scripts.depth_tasks import score, test_inputs


def sync():
    if DEVICE=="cuda":
        torch.cuda.synchronize()


def clock():
    sync()
    return time.perf_counter()


def flops(reader, length, prefill):
    cfg=reader.cfg
    linear=sum(sum(m.weight.numel() for m in reader.model.blocks[i].modules()
                   if isinstance(m,torch.nn.Linear)) for i in reader.order)
    tokens=length if prefill else 1
    pairs=length*(length+1)//2 if prefill else length
    return 2*tokens*linear + 4*len(reader.order)*cfg.n_heads*cfg.head_dim*pairs + 2*cfg.d_model*cfg.vocab


def profile(reader, ids):
    timings=[]
    for i in range(7):
        if DEVICE=="cuda":
            torch.cuda.reset_peak_memory_stats()
        t=clock()
        _,state=reader.prefill(ids[:,:64],80)
        first=clock()-t
        times=[]
        for j in range(64,80):
            t=clock()
            reader.append(ids[:,j:j+1],state)
            times.append(clock()-t)
        if i>=2:
            timings.append(dict(prefill=first,decode=times,peak_bytes=torch.cuda.max_memory_allocated() if DEVICE=="cuda" else None))
        del state
    all_decode=[t for p in timings for t in p["decode"]]
    pre=float(np.median([p["prefill"] for p in timings]))
    return dict(prefill_ms=1000*pre,prefill_tokens_s=64/pre,decode_ms_p50=1000*float(np.median(all_decode)),
        decode_ms_p95=1000*float(np.quantile(all_decode,.95)), decode_tokens_s=len(all_decode)/sum(all_decode),
        max_allocated_bytes=max(p["peak_bytes"] for p in timings) if DEVICE=="cuda" else None,
        prefill_flops=flops(reader,64,True),decode_flops_prefix64=flops(reader,65,False), samples=timings)


@torch.inference_mode()
def main():
    setup()
    start=clock()
    locked=get("locked.json")
    frozen=get("freeze.json")
    assert sha(OUT/"split.json")==frozen["split_sha256"]
    assert sha(OUT/"protocol.md")==frozen["protocol_sha256"]
    tok=Tokenizer.from_file(str(ROOT/"data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens=True
    cases, provenance=test_inputs(tok)
    save("final_inputs.json", provenance)
    batches={d:tensors("final",d) for d in DOMAINS}
    for name in MODELS:
        assert sha(weight_path(name))==frozen["weights"][name]
        model=load_checkpoint(weight_path(name),DEVICE).eval().requires_grad_(False)
        for kind,config in locked[name].items():
            prefix=f"{name}_{kind}_"
            reader=FrozenDepth(model,config["order"])
            info=check(reader)
            n_params=sum(p.numel() for p in model.parameters())
            used={id(p):p.numel() for i in reader.order for p in model.blocks[i].parameters()}
            active=sum(used.values())+model.embed.weight.numel()+model.norm_f.weight.numel()
            serving_file=prefix+"serving.json"
            if not (OUT/serving_file).exists():
                save(serving_file,dict(stored=n_params,active=active,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                   depth=len(reader.order),order=reader.order,correctness=info, **profile(reader,batches["web"][:1])))
            if not (OUT/(prefix+"nll.json")).exists():
                save(prefix+"nll.json",nll(reader,batches,trace=True))
            for task,examples in cases.items():
                file=prefix+task+".json"
                if (OUT/file).exists():
                    continue
                before=clock()
                rec=score(reader,tok,task,examples)
                elapsed=clock()-before
                hits=sum(r["correct"] for r in rec)
                save(file,dict(correct=hits,n=len(rec),seconds=elapsed,seconds_per_correct=elapsed/hits if hits else None,
                    records=rec))
            print(name,kind,"completed",flush=True)
        del reader, model
        if DEVICE=="cuda":
            torch.cuda.empty_cache()
    save("endpoint_complete.json",dict(seconds_this_invocation=clock()-start,locked_sha256=sha(OUT/"locked.json"),
         source_unchanged=all(sha(weight_path(m))==frozen["weights"][m] for m in MODELS)))


if __name__=="__main__":
    main()


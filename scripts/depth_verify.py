"""Independent FLOP accounting and consistency checks for the locked diagnostic."""
import json
import sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bench_1300_short import evaluate
from scripts.depth_study import (MODELS, OUT, ROOT, DEVICE, FrozenDepth, setup, get, save,
                                 sha, tensors, weight_path, load_checkpoint, check)
from scripts.depth_tasks import CHOICES, test_inputs
from scripts.depth_endpoint import profile
from palimpsa.depth_recurrence import schedules


@torch.inference_mode()
def main():
    setup()
    locked=get("locked.json")
    inputs=tensors("development","web")[:1]
    tok=Tokenizer.from_file(str(ROOT/"data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens=True
    cases,_=test_inputs(tok)
    rows={}
    validations={}
    for name in MODELS:
        model=load_checkpoint(weight_path(name),DEVICE).eval().requires_grad_(False)
        for kind,selected in locked[name].items():
            reader=FrozenDepth(model,selected["order"])
            prefill=FlopCounterMode(display=False)
            decode=FlopCounterMode(display=False)
            with prefill:
                _,cache=reader.prefill(inputs[:,:64],65)
            with decode:
                reader.append(inputs[:,64:],cache)
            rows[name+"/"+kind]=dict(prefill=prefill.get_total_flops(),decode=decode.get_total_flops())
        # Check the longest tied schedule, including repeated suffix matches and multi-row caches.
        validations[name]=check(FrozenDepth(model,(0,1,2)*8+(3,4,5)))
        # Descriptive, development-only timing sweep; fixed center for every width/T.
        sweep_file=name+"_serving_grid.json"
        sweep=get(sweep_file) if (OUT/sweep_file).exists() else {}
        for tag,start,width,t,order in schedules(len(model.blocks)):
            if tag!="extra" or start!=(len(model.blocks)-width)//2:
                continue
            key=f"width{width}_T{t}"
            if key in sweep:
                continue
            serving_ids=torch.cat((inputs,inputs[:,1:16]),dim=1)
            measurements=profile(FrozenDepth(model,order),serving_ids)
            sweep[key]=dict(order=order,**measurements)
            save(sweep_file,sweep)
        # Cross-check normalized and raw candidate scoring against the historical implementation.
        for task in CHOICES:
            _, ref=evaluate(model,tok,task,cases[task][:3],DEVICE,batch=2)
            observed=get(f"{name}_native_{task}.json")["records"]
            assert [(r["pred_norm"],r["correct"]) for r in ref]==[(r["pred"],r["raw_correct"]) for r in observed[:3]],(name,task)
    schema={"dispatch_counts":rows,"longest_schedule_checks":validations,"reference_choice_items_per_task_per_model":3,
            "weights_rehashed":{m:sha(weight_path(m)) for m in MODELS}}
    assert schema["weights_rehashed"]==get("freeze.json")["weights"]
    save("verification.json",schema)


if __name__=="__main__":
    main()


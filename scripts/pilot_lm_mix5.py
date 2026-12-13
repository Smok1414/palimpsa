"""Run the preregistered native SymA language-model continuation pilot locally."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

import bench_binding as bench
import bench_binding_query_switch as switch
from palimpsa.eval import load_checkpoint, val_loss
from palimpsa.loader import DOMAINS, EOS_ID, TrainStream, doc_ids
from palimpsa.model import Config, PalimpsaLM, lm_loss
from palimpsa.train import param_groups

ROOT = bench.ROOT
DATA = ROOT / "data/tokens"
PARENT = ROOT / "runs/local_10m/S_1300/ckpt.pt"
OUT = ROOT / "runs/local_10m/lm_mix5_pilot"
LENGTH, WINDOWS, FULL_STEPS = 256, 20, 200
FORMS = {
    "far_statement": " The value associated with {key} in this table is",
    "far_question": " Which value belongs to {key} according to these records?",
}
TRAIN_FORMS = (" The label for {key}{gap} is", " Looking up {key}{gap} gives",
               " The entry for {key}{gap} reads", " The item for {key}{gap} equals")
GAPS = ("", " in the list", " according to the given entries")


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    tmp.replace(path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def make_train_data(tok, steps, seed):
    stream = TrainStream(DATA, LENGTH, seed=seed)
    natural, domains = [], []
    for step in range(steps):
        x, y, _, domain = stream.batch(step, 0, WINDOWS)
        assert torch.equal(x[:, 1:], y[:, :-1])
        natural.append(np.column_stack((x.numpy(), y[:, -1].numpy())))
        domains.append(domain)
    natural = np.stack(natural)
    slots = np.random.default_rng(seed + 1).integers(WINDOWS, size=steps)
    rng = np.random.default_rng(seed + 2)
    tokens = [EOS_ID]
    answers = []
    train_cells = Counter()
    while len(tokens) < steps * LENGTH + 1:
        keys = rng.choice(bench.KEYS, 8, replace=False)
        values = rng.choice(bench.VALUES, 8, replace=False)
        pos = int(rng.integers(8))
        sign = str(rng.choice(["=", ":"]))
        form, gap = int(rng.integers(len(TRAIN_FORMS))), int(rng.integers(len(GAPS)))
        records = "".join(f" {key} {sign} {value};" for key, value in zip(keys, values))
        query = TRAIN_FORMS[form].format(key=keys[pos], gap=GAPS[gap])
        prompt = tok.encode(records + query).ids
        answer = tok.encode(" " + values[pos]).ids
        assert len(answer) == 1 and tok.encode(records + query + " " + values[pos]).ids == prompt + answer
        answers.append(len(tokens) + len(prompt))
        tokens.extend(prompt + answer + [EOS_ID])
        train_cells[sign, form, gap] += 1
    seq = np.array(tokens[:steps * LENGTH + 1])
    synthetic = np.stack([seq[i*LENGTH:(i+1)*LENGTH+1] for i in range(steps)])
    mixed = natural.copy()
    mixed[np.arange(steps), slots] = synthetic
    keep = np.ones((steps, WINDOWS), dtype=bool)
    keep[np.arange(steps), slots] = False
    for offset in (0, 1):
        assert np.array_equal(natural[keep][:, offset:offset + LENGTH], mixed[keep][:, offset:offset + LENGTH])
    picked = np.array(domains)[np.arange(steps), slots]
    audit = dict(steps=steps, windows_per_update=WINDOWS, window_length=LENGTH, tokens_per_arm=steps*WINDOWS*LENGTH,
                 replaced_targets=steps*LENGTH, unchanged_windows_sha256=array_hash(natural[keep]),
                 control_sha256=array_hash(natural), mix5_sha256=array_hash(mixed),
                 replacement_slots_sha256=array_hash(slots), source_seed=seed,
                 in_stream_answer_targets=sum(1 <= p <= steps * LENGTH for p in answers),
                 sampled_windows=dict(zip(DOMAINS, np.bincount(np.ravel(domains), minlength=3).tolist())),
                 replaced_windows=dict(zip(DOMAINS, np.bincount(picked, minlength=3).tolist())),
                 train_cell_counts={str(k):v for k,v in sorted(train_cells.items())})
    answer_mask = np.zeros((steps, WINDOWS, LENGTH), dtype=bool)
    for position in answers:
        if position <= steps * LENGTH:
            step, target = divmod(position - 1, LENGTH)  # y starts at token 1
            answer_mask[step, slots[step], target] = True
    assert answer_mask.sum() == audit["in_stream_answer_targets"]
    return {"control":natural, "mix5":mixed}, audit, answer_mask


def make_holdout(tok, n, seed, manifest, forms=FORMS):
    rows, summary = {f: [] for f in forms}, {}
    for i in range(n):
        pair = bench.make_pair(seed, i)
        source = switch.make_case(pair, "statement", tok)
        records = source["prompt_a"].rsplit(";", 1)[0] + ";"
        parsed = bench.parse_records(source["prompt_a"])
        for name, template in forms.items():
            ex = source.copy()
            prefix, suffix = template.split("{key}")
            for side in "ab":
                key, value = parsed[ex[f"target_{side}"]]
                assert ex[f"gold_{side}"] == value
                before = records + prefix + key
                prompt = ex[f"prompt_{side}"] = before + suffix
                ids, key_ids = tok.encode(prompt).ids, tok.encode(before).ids
                assert ids[:len(key_ids)] == key_ids
                ex[f"distance_{side}"] = len(ids) - len(key_ids)
                assert ex[f"distance_{side}"] >= 4
            ex["prompt_control"] = ex["prompt_a"][len(records):]
            ex.update(bench.tokenize_example(tok, ex))
            rows[name].append(ex)
    lines = []
    for name, cases in rows.items():
        counts = switch.ell_counts(cases)
        assert counts == {0: 2*n}
        for side in "ab":
            assert Counter(e[f"target_{side}"] for e in cases) == {i:n//8 for i in range(8)}
        distances = Counter(e[f"distance_{s}"] for e in cases for s in "ab")
        summary[name] = dict(distances=dict(distances), final_row_ell_max=dict(counts))
        for ex in cases:
            fields = ("pair_id","candidates","cand_ids","gold_a","gold_b","prompt_a","prompt_b",
                      "target_a","target_b","distance_a","distance_b")
            lines.append(json.dumps({"form":name, **{k:ex[k] for k in fields}}, ensure_ascii=False))
    payload = ("\n".join(lines)+"\n").encode("utf8")
    if manifest.is_file():
        assert manifest.read_bytes() == payload
    else:
        manifest.write_bytes(payload)
    return rows, summary


def learning_rate(step):
    return 5e-5 * min(1., (step+1)/10., (FULL_STEPS-1-step)/20.)


def weighted_micro_loss(logits, targets, answer_rows, update_weight):
    """Contribution to the update: weight answer CE by 8, keep z-loss averaged over all targets."""
    update_tokens = WINDOWS * LENGTH
    loss = lm_loss(logits, targets, z_loss=1e-4 * update_weight / update_tokens)
    loss = loss * (targets.numel() / update_weight)
    if answer_rows.numel():
        answers = logits.flatten(0, 1).index_select(0, answer_rows)
        labels = targets.flatten().index_select(0, answer_rows)
        loss = loss + lm_loss(answers, labels, z_loss=0) * (7 * answer_rows.numel() / update_weight)
    return loss


def train_arm(raw, arm, parent_hash, data_sha, micro, path, device, *, answer_mask=None):
    mask_sha = array_hash(answer_mask) if answer_mask is not None else None
    if path.is_file():
        old = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["pilot"]
        assert (old["arm"], old["parent_sha256"], old["data_sha256"], old["steps"], old["micro"]) == (
            arm, parent_hash, data_sha, len(raw), micro)
        assert old.get("answer_mask_sha256") == mask_sha
        return old
    start = time.monotonic()
    ck = torch.load(PARENT, map_location="cpu", weights_only=True, mmap=True)
    model = PalimpsaLM(Config(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(param_groups(model, 0.1), betas=(0.9, 0.95), eps=1e-8)
    opt.load_state_dict(ck["opt"])
    # Restart the scaler on both arms, retaining all Adam moments of the parent.
    scale = torch.amp.GradScaler("cuda", init_scale=256., enabled=device == "cuda")
    model.train()
    losses, retries = [], 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step, windows in enumerate(raw):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step)
        attempts = 0
        batches = np.split(windows, WINDOWS//micro)
        if answer_mask is not None:
            update_weight = WINDOWS * LENGTH + 7 * int(answer_mask[step].sum())
            masks = np.split(answer_mask[step], len(batches))
            answer_rows = [torch.from_numpy(np.flatnonzero(mask)).to(device) for mask in masks]
        while True:
            opt.zero_grad(set_to_none=True)
            total = torch.zeros((), device=device)
            for index, batch in enumerate(batches):
                x, y = batch[:, :-1], batch[:, 1:]
                docs = torch.from_numpy(doc_ids(x)).to(device)
                x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device=="cuda"):
                    logits = model(x, docs)
                    if answer_mask is None:
                        loss = lm_loss(logits, y) * (micro/WINDOWS)
                    else:
                        loss = weighted_micro_loss(logits, y, answer_rows[index], update_weight)
                scale.scale(loss).backward()
                total += loss.detach()
                del logits, loss
            scale.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(total):
                raise FloatingPointError(f"nonfinite loss at {step}")
            if torch.isfinite(norm):
                scale.step(opt)
                scale.update()
                break
            if device != "cuda" or attempts >= 5:
                raise FloatingPointError(f"nonfinite gradients at {step}")
            scale.update(new_scale=scale.get_scale()/2)
            attempts += 1
            retries += 1
        losses.append(total.item())
        if step == 0 or (step+1)%25 == 0 or step+1 == len(raw):
            print(f"{arm} update {step+1}/{len(raw)} loss={losses[-1]:.4f} elapsed={time.monotonic()-start:.1f}s", flush=True)
    info = dict(arm=arm, steps=len(raw), micro=micro, parent_sha256=parent_hash, data_sha256=data_sha,
                train_seconds=time.monotonic()-start, losses=losses, overflow_retries=retries,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
    if answer_mask is not None:
        info.update(answer_mask_sha256=mask_sha, answer_weight=8)
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"model":model.state_dict(),"config":ck["config"],"step":ck["step"]+len(raw),
                "parent_step":ck["step"],"pilot":info}, tmp)
    tmp.replace(path)
    return info


def evaluate(path, cases, device, nval):
    model = load_checkpoint(path, device).eval()
    binding, success, scores = {}, {}, {}
    for name, rows in cases.items():
        cand = np.array([e["cand_ids"] for e in rows])
        gold = np.array([[e[f"gold_id_{s}"] for s in "ab"] for e in rows])
        logits = np.stack([bench.candidate_scores(model,[e[f"prompt_ids_{s}"] for e in rows],cand,device,batch=32)
                           for s in "ab"],axis=1)
        assert np.isfinite(logits).all()
        pred = cand[np.arange(len(rows))[:,None], logits.argmax(axis=2)]
        hits = pred == gold
        success[name] = hits.all(axis=1)
        scores[name] = logits
        binding[name] = dict(pair=success[name].mean().item(), individual=hits.mean().item(),
                             same_answer=(pred[:,0]==pred[:,1]).mean().item())
    print(f"Validating {path.parent.name}/{path.name} on {nval} windows/domain", flush=True)
    validation = val_loss(model, DATA, seq_len=1024, batch=2, max_windows=nval, device=device, amp=device=="cuda")
    return dict(binding=binding, validation=validation), success, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--micro", type=int, choices=(1,2,4,5), default=4)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.manual_seed(10493)
    torch.backends.cuda.matmul.allow_tf32 = False
    n, steps, nval, train_seed, test_seed = (16,3,2,394811,88073) if args.smoke else (1000,FULL_STEPS,256,472913,640721)
    out = OUT / ("smoke" if args.smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(ROOT/"data/tokenizer/tokenizer.json"))
    tok.encode_special_tokens = True
    parent_hash = file_hash(PARENT)
    protocol_hash = file_hash(OUT/"protocol.md")
    batches, audit, _ = make_train_data(tok,steps,train_seed)
    cases, holdout_audit = make_holdout(tok,n,test_seed,out/"heldout.jsonl")
    report = dict(smoke=args.smoke, device=device, hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                  parent_sha256=parent_hash, protocol_sha256=protocol_hash, train_data=audit, seed=test_seed,
                  pairs=n, validation_windows=nval, holdout_audit=holdout_audit,
                  holdout_sha256=file_hash(out/"heldout.jsonl"), micro=args.micro)
    write_json(out/"design.json",report)
    paths = {"native":PARENT, "control":out/"control.pt", "mix5":out/"mix5.pt"}
    report["training"] = {}
    started = time.monotonic()
    for arm, raw in batches.items():
        report["training"][arm] = train_arm(raw,arm,parent_hash,audit[arm+"_sha256"],args.micro,paths[arm],device)
    report["measurements"], success, scores = {}, {}, {}
    for arm, path in paths.items():
        m, ok, logits = evaluate(path,cases,device,nval)
        m["checkpoint_sha256"] = file_hash(path)
        report["measurements"][arm], success[arm] = m, ok
        scores.update({arm+"_"+k:v for k,v in logits.items()})
        print(arm, m["binding"], m["validation"], flush=True)
    np.savez_compressed(out/"logits.npz",**scores)
    indices = np.random.default_rng(832901).integers(n,size=(5000,n))
    differences = {f:success["mix5"][f].astype(int)-success["control"][f].astype(int) for f in FORMS}
    differences["primary"] = np.mean(list(differences.values()),axis=0)
    report["paired_gain_pp"] = {k:dict(delta=100*v.mean(), ci95=(100*np.quantile(v[indices].mean(1),[.025,.975])).tolist())
                                for k,v in differences.items()}
    measures = report["measurements"]
    report["nll_deltas"] = {ref:{d:measures["mix5"]["validation"][d]-measures[ref]["validation"][d]
                                 for d in (*DOMAINS,"macro")} for ref in ("native","control")}
    primary = report["paired_gain_pp"]["primary"]
    bind_ok = primary["delta"] >= 5 and primary["ci95"][0] > 0
    nll_ok = all(report["nll_deltas"][r][d]<=.005 for r in ("native","control") for d in DOMAINS)
    report["gate"] = dict(binding=bool(bind_ok), nll=bool(nll_ok),
                          verdict="smoke only" if args.smoke else ("GO" if bind_ok and nll_ok else "NO-GO"))
    assert parent_hash == file_hash(PARENT)
    report["run_seconds_after_setup"] = time.monotonic()-started
    write_json(out/"summary.json", report)
    print(report["gate"], flush=True)


if __name__ == "__main__":
    main()

# Reproduction

Run each Python block separately from the Palimpsa project root, for example by piping it to `C:/Python314/python.exe -B -`. The blocks emit JSON and use local files. The calibration selects the RTX 2050 when available and otherwise uses CPU. They do not perform optimization steps or use cloud services. The last two one-hop conditions were exploratory additions to the calibration. The revised fixture hash in [validation.json](validation.json) covers the inputs below.

<details>
<summary>Archive rescore</summary>

```python
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path("runs/local_10m")
rows = defaultdict(dict)
for line in (root / "1300_bench/main.jsonl").read_text(encoding="utf-8").splitlines():
    item = json.loads(line)
    key = (item["benchmark"], item["example"])
    assert item["model"] not in rows[key]
    rows[key][item["model"]] = item
metrics = json.loads((root / "1300_bench/paired_task_metrics.json").read_text(encoding="utf-8"))
summary = {}
for name, spec in metrics.items():
    field = spec["metric"]
    pairs = [(x["B_1300"], x["S_1300"]) for (task, _), x in rows.items() if task == name]
    assert all(a["gold"] == b["gold"] for a, b in pairs)
    n = len(pairs)
    counts = [sum(a[field] and not b[field] for a, b in pairs),
              sum(b[field] and not a[field] for a, b in pairs)]
    q = sum(counts) / n
    assert counts == [spec["base_only"], spec["syma_only"]] and n == spec["n_examples"]
    summary[name] = dict(n=n, metric=field, base=sum(a[field] for a, _ in pairs),
                         syma=sum(b[field] for _, b in pairs), discordant=sum(counts),
                         delta_pp=(counts[1] - counts[0]) * 100 / n,
                         mde_pp_iid_gaussian=(1.96 + .84) * 100 * math.sqrt(q / n))

binding = defaultdict(list)
seen = set()
for line in (root / "binding_bench/final1300.jsonl").read_text(encoding="utf-8").splitlines():
    item = json.loads(line)
    key = (item["mode"], item["pair_id"])
    assert key not in seen
    seen.add(key)
    a = item["candidates"].index(item["gold_a"])
    b = item["candidates"].index(item["gold_b"])
    assert a != b
    for name, pred in item["models"].items():
        sa, sb = pred["scores_a"], pred["scores_b"]
        swap = (sa[a] - sa[b] - sb[a] + sb[b]) / 2
        bias = (sa[a] - sa[b] + sb[a] - sb[b]) / 2
        binding[(item["mode"], name)].append(
            (pred["correct_a"] and pred["correct_b"], swap, abs(bias),
             sa[a] > sa[b] and sb[b] > sb[a]))
binding_result = {}
for (mode, name), v in binding.items():
    binding_result[mode + "_" + name] = dict(
        pairs=len(v), successes=sum(r[0] for r in v), positive_swap=sum(r[1] > 0 for r in v),
        median_swap=median(r[1] for r in v), median_abs_common=median(r[2] for r in v),
        both_correct_among_swapped_values=sum(r[3] for r in v))
print(json.dumps(dict(broad=summary, binding=binding_result), indent=2))
```

</details>

<details>
<summary>Local checkpoint calibration</summary>

```python
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts.generate import load_model

seed = 20261130
rng = random.Random(seed)
rooms = ("garden", "kitchen", "library", "office")
colors = ("silver", "brown", "green", "white")
conditions = ("compose", "direct_cue", "wrong_cue", "no_relation",
              "direct_question", "copy_format")
models = ("B_d435", "S_d435", "B_1300", "S_1300")
tokenizer_path = Path("data/tokenizer/tokenizer.json")
tokenizer = Tokenizer.from_file(str(tokenizer_path))
ids = [tokenizer.encode(" " + color).ids for color in colors]
assert all(len(candidate) == 1 for candidate in ids)
candidate_ids = [candidate[0] for candidate in ids]

def render(style, room1, room2, lines, cue, named, condition):
    first, second = ("Riley", "Jamie") if named else ("Morgan", "Casey")
    if style == "office_memo":
        intro = f"Room assignments. {first} is assigned to the {room1}. {second} is assigned to the {room2}."
        labels = " ".join(f"The {room} door label is {color}." for room, color in lines)
        question = "What color is the door label for Riley's room?"
    else:
        intro = f"Tour notes. {first} went to the {room1}, and {second} went to the {room2}."
        labels = " ".join(f"A {color} tag hangs on the {room} door." for room, color in lines)
        question = "Which color tag was on the door where Riley went?"
    if condition == "direct_question":
        return f"{intro}\n{labels}\nWhat color is the label on the {cue} door?\nThe color is"
    if condition == "copy_format":
        if style == "office_memo":
            return f"{intro}\n{labels}\nThe {cue} door label is"
        return f"{intro}\n{labels}\nThe tag on the {cue} door is"
    return f"{intro}\n{labels}\n{question} Hint: {cue}.\nThe color is"

fixtures = defaultdict(list)
for style in ("office_memo", "tour_notes"):
    for repeat in range(16):
        for a in range(4):
            b = (a + 1 + repeat % 3) % 4
            ordered_rooms = rng.sample(rooms, 4)
            labels = list(zip(ordered_rooms, colors))
            rng.shuffle(labels)
            left, right = ordered_rooms[a], ordered_rooms[b]
            for condition in conditions:
                named = condition != "no_relation"
                cues = {"direct_cue": (left, right), "wrong_cue": (right, left),
                        "direct_question": (left, right), "copy_format": (left, right)}
                cue_a, cue_b = cues.get(condition, ("unknown", "unknown"))
                prompt_a = render(style, left, right, labels, cue_a, named, condition)
                prompt_b = render(style, right, left, labels, cue_b, named, condition)
                fixtures[(style, condition)].append((prompt_a, prompt_b, a, b))

buck = defaultdict(list)
manifest = []
for group, pairs in fixtures.items():
    assert Counter(a for _, _, a, _ in pairs) == Counter({a: 16 for a in range(4)})
    assert Counter(b for _, _, _, b in pairs) == Counter({a: 16 for a in range(4)})
    for index, (pa, pb, a, b) in enumerate(pairs):
        manifest.append([group[0], group[1], index, pa, pb, a, b])
        for half, prompt in enumerate((pa, pb)):
            out = tokenizer.encode(prompt).ids
            for color, token_id in zip(colors, candidate_ids):
                assert tokenizer.encode(prompt + " " + color).ids == out + [token_id]
            buck[len(out)].append((group, index, half, out))

device = "cpu"
if torch.cuda.is_available() and "RTX 2050" in torch.cuda.get_device_name(0):
    device = "cuda:0"
else:
    torch.set_num_threads(min(torch.get_num_threads(), 4))
results = {}
for name in models:
    path = Path("runs/local_10m") / name / "ckpt.pt"
    model, _ = load_model(str(path), device)
    entries = {}
    with torch.inference_mode():
        for group in buck.values():
            for start in range(0, len(group), 16):
                batch = group[start:start+16]
                x = torch.tensor([item[3] for item in batch], device=device)
                logits = model(x, None, last_only=True)[:, 0].float()
                cand = logits[:, candidate_ids].cpu().tolist()
                best = logits.argmax(-1).cpu().tolist()
                for (key, index, half, _), scores, free in zip(batch, cand, best):
                    entries[(key, index, half)] = (scores, free)
    counts = {}
    for key, pairs in fixtures.items():
        tally = Counter(individual=0, both=0, same=0, free_first_token=0, swap_positive=0)
        for index, (_, _, a, b) in enumerate(pairs):
            sa, fa = entries[(key, index, 0)]
            sb, fb = entries[(key, index, 1)]
            ca, cb = max(range(4), key=sa.__getitem__), max(range(4), key=sb.__getitem__)
            tally["individual"] += (ca == a) + (cb == b)
            tally["both"] += ca == a and cb == b
            tally["same"] += ca == cb
            tally["free_first_token"] += (fa == candidate_ids[a]) + (fb == candidate_ids[b])
            tally["swap_positive"] += sa[a] - sa[b] > sb[a] - sb[b]
        counts["/".join(key)] = dict(tally)
    results[name] = dict(checkpoint_sha256=hashlib.file_digest(path.open("rb"), "sha256").hexdigest(), scores=counts)
    del model
length_spans = {}
for key, pairs in fixtures.items():
    lens = [[len(tokenizer.encode(prompt).ids) for prompt in row[:2]] for row in pairs]
    length_spans["/".join(key)] = dict(min=min(map(min, lens)), max=max(map(max,lens)),
                                       within_pair_equal=sum(a == b for a,b in lens))
print(json.dumps(dict(seed=seed, device=(torch.cuda.get_device_name(0) if device != "cpu" else device),
    torch_version=torch.__version__, fixture_sha256=hashlib.sha256(json.dumps(manifest).encode()).hexdigest(),
    tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
    cases_per_template_condition=64, token_lengths=length_spans, results=results), indent=2))
```

</details>

<details>
<summary>Projected operator checks on CPU</summary>

```python
import json
import math
import torch
from torch.nn import functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(72)
groups, head, length, rank = 2, 4, 4, 3

def smooth(c):
    m = c.abs().amax(-1, keepdim=True).clamp_min(1).detach()
    z = c / m
    return z * (m.reciprocal().square() + z.square().mean(-1, keepdim=True)).rsqrt()

def directions(q, b):
    m = q.abs().amax(-1, keepdim=True).detach()
    active = m > 0
    x = q / torch.where(active, m, 1)
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    u = x / torch.where(active, norm, 1)
    updated = u + b
    s = torch.linalg.vector_norm(updated, dim=-1, keepdim=True)
    safe_s = torch.where(active, s, 1)
    return torch.where(active, m * (norm * updated / safe_s), q), torch.where(active, s, 1)

def attention(q, k, v, mask, repeats):
    return F.scaled_dot_product_attention(q, k.repeat_interleave(repeats, dim=1),
                                          v.repeat_interleave(repeats, dim=1), attn_mask=mask)

def outputs(q, k, v, own_v, u, w, mask, mode):
    all_q = q.reshape(1, groups, 3, q.size(-2), head)
    if mode == "readout":
        orig = attention(q, k, v, mask, 3).reshape_as(all_q)
        probe = orig[:, :, 0]
    else:
        probe = attention(all_q[:, :, 0], k, v, mask, 1)
    values = (probe - own_v).transpose(1, 2).flatten(-2)
    z = (smooth(values) @ u.T) @ w.T
    patch = 0.5 * z.tanh().reshape(1, q.size(-2), groups, 2, head).permute(0, 2, 3, 1, 4)
    if mode == "readout":
        tail = orig[:, :, 1:] + patch
    else:
        queries, _ = directions(all_q[:, :, 1:], patch / math.sqrt(head))
        tail = attention(queries.flatten(1, 2), k, v, mask, 2).reshape_as(patch)
    return torch.cat((probe.unsqueeze(2), tail), dim=2).reshape_as(q)

q = torch.randn(1, groups*3, length, head, requires_grad=True)
k = torch.randn(1, groups, length, head, requires_grad=True)
v = torch.randn_like(k, requires_grad=True)
u = torch.randn(rank, groups*head, requires_grad=True)
w = torch.randn(2*groups*head, rank, requires_grad=True)
mask = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
case_results = {}
for mode in ("readout", "direction"):
    full = outputs(q, k, v, v, u, w, mask, mode)
    append = []
    for start, end in ((0, 1), (1, 3), (3, 4)):
        append.append(outputs(q[:, :, start:end], k[:, :, :end], v[:, :, :end],
                              v[:, :, start:end], u, w, mask[..., start:end, :end], mode))
    max_delta = (full - torch.cat(append, dim=-2)).abs().max().item()
    assert max_delta < 1e-12
    w_zero = torch.zeros_like(w, requires_grad=True)
    zero = outputs(q, k, v, v, u, w_zero, mask, mode)
    torch.testing.assert_close(zero, attention(q, k, v, mask, 3))
    du, dw = torch.autograd.grad(zero.square().sum(), (u, w_zero))
    assert du.count_nonzero() == 0 and dw.norm() > 0
    assert torch.autograd.gradcheck(lambda q,k,v,u,w: outputs(q,k,v,v,u,w,mask,mode),
                                    (q, k, v, u, w), fast_mode=True)
    case_results[mode] = dict(append_max_abs=max_delta, zero_up_down_grad_norm=du.norm().item(),
                              zero_up_up_grad_norm=dw.norm().item(), gradcheck=True)

a = torch.randn(100, 64)
b = 0.5 * torch.randn_like(a).tanh() / math.sqrt(a.size(-1))
d, s = directions(a, b)
temp = a * s
norm = torch.linalg.vector_norm(a, dim=-1)
direction_error = (torch.linalg.vector_norm(d, dim=-1) - norm).abs().max().item()
assert direction_error < 1e-12 and (s >= .5).all() and (s <= 1.5).all()
torch.testing.assert_close(d*s, a + norm[:,None]*b)
assert ((a @ k.flatten(0,2).repeat(1,16).T).argsort() ==
        (temp @ k.flatten(0,2).repeat(1,16).T).argsort()).all()
a0 = torch.zeros_like(a, requires_grad=True)
d0, s0 = directions(a0, b)
assert d0.count_nonzero() == 0 and (s0 == 1).all()
d0.sum().backward()
assert torch.isfinite(a0.grad).all()
c = torch.randn(64, 8, requires_grad=True)
torch.testing.assert_close(smooth(c), c/(1+c.square().mean(-1,keepdim=True)).sqrt())
assert torch.autograd.gradcheck(smooth, (c,), fast_mode=True)
extreme = torch.tensor([[3e38, -3e38, 0, 1e20]], dtype=torch.float32, requires_grad=True)
smooth_extreme = smooth(extreme)
assert torch.isfinite(smooth_extreme).all() and smooth_extreme[0,0] > 1
smooth_extreme.sum().backward()
assert torch.isfinite(extreme.grad).all()
print(json.dumps(dict(device="CPU", torch_version=torch.__version__, seed=72,
    per_operator=case_results, direction_max_norm_error=direction_error,
    scalar_factor_min=s.min().item(), scalar_factor_max=s.max().item(),
    temperature_preserves_order=True, zero_test_passed=True, smooth_gradcheck=True,
    extreme_fp32=smooth_extreme.detach().tolist()), indent=2))
```

</details>

<details>
<summary>Dense shape and parameter verification</summary>

```python
import json
import torch
from palimpsa.model import Config, PalimpsaLM
counts = {}
for name, n, ff in (("base", 6, 1024), ("gqa_7", 7, 832), ("gqa_9", 9, 568)):
    with torch.device("meta"):
        model = PalimpsaLM(Config(variant="base", d_model=384, n_layers=n,
                                 n_heads=6, n_kv_heads=2, head_dim=64, d_ff=ff))
    counts[name] = sum(p.numel() for p in model.parameters())
print(json.dumps(counts))
```

</details>

"""Frozen paired-world task generators for the CPU constraint-repair study."""
import random

FAMILIES = {"train": ("ledger", "messages"), "dev": ("ledger", "messages"),
            "endpoint": ("register", "scope")}
NAMES = {"train": ("ada", "fay", "kit", "lee"), "dev": ("ivo", "bea", "gus", "mei"),
         "endpoint": ("zed", "uma", "noa", "ria")}
SCENARIOS = ("clean", "one", "clean", "one", "ambiguous", "double", "replace", "one")


def render(family, split, name, tag, value, multi, guess, offset):
    literal = f"0{value}" if multi else str(value)
    role = "guess" if guess else "observation"
    if family == "ledger":
        if split == "train":
            return f"{tag} {role}: {name} holds {literal}."
        return f"{tag} entered {literal} for {name} ({role})."
    if family == "messages":
        if split == "train":
            return f"From {tag} [{role}]: read {literal} at {name}."
        return f"{role} by {tag}: value of {name} was {literal}."
    if family == "register":
        operand = (value - offset) % 4
        encoded = f"0{operand}" if multi else str(operand)
        return f"{tag} ({role}): {name} = ({encoded} + {offset}) mod 4."
    return (f"def {tag}():  # {role}\n"
            f"    {name} = int('{literal}')\n    return {name}")


def make_data(split, family, pairs, seed):
    rng = random.Random(seed)
    output = []
    # Balance marginal factors independently so position and truth do not encode each other.
    factors = {}
    for slot in (0, 2, 4, 5, 6, 7):
        shuffle = random.Random(seed * 101 + slot)
        for key, period in (("base",4), ("position",4), ("guess",2), ("width",2), ("offset",2)):
            values = [i % period for i in range(pairs // 8)]
            shuffle.shuffle(values)
            factors[slot,key] = values
    for idx in range(pairs):
        scenario = SCENARIOS[idx % len(SCENARIOS)]
        # Sibling clean/one instances share every nuisance variable.
        if idx % 8 in (1, 3):
            rng.setstate(clean_start)
        if idx % 8 in (0, 2):
            clean_start = rng.getstate()
        slot = {1:0,3:2}.get(idx % 8,idx % 8)
        def factor(key):
            return factors[slot,key][idx//8]
        base = factor("base")
        offset = (1,3)[factor("offset")]
        name = rng.choice(NAMES[split])
        tags = rng.sample(["A", "B", "C", "D"], 4)
        length = 2 if scenario == "ambiguous" else 4
        culprit = factor("position") % length
        guess = culprit if factor("guess") else (culprit + 1) % length
        multi = bool(factor("width"))
        marker = rng.randrange(10**6)
        for world in (0, 1):
            truth = (base + 2 * world) % 4
            alt = (truth + offset) % 4
            values = [truth] * length
            if scenario in ("one", "ambiguous", "double"):
                values[culprit] = alt
            if scenario == "double":
                values[(culprit + 1) % length] = alt
            if scenario == "replace":
                values[-1] = alt
            # The dossier ID separates unrelated instances. It is shared in paired worlds.
            header = f"File {marker}. "
            header += ("A later official revision overrides the earlier readings."
                       if scenario == "replace" else "Use the agreed reading; report ? for a tie.")
            if family == "scope":
                header += f"\n{name} = None  # outer binding"
            lines = [render(family, split, name, tags[i], val, multi, i == guess, offset)
                     for i, val in enumerate(values)]
            if scenario == "replace":
                lines[-1] = "Official revision: " + lines[-1]
            gap = ("\nKeep the records for the following audit. Read the question carefully."
                   if split == "endpoint" else "")
            prefix = header + "\n" + "\n".join(lines) + gap
            ans = ("?" if scenario in ("double","ambiguous") else
                   str(alt if scenario == "replace" else truth))
            if split == "train":
                questions = [f"Agreed value of {name}?", f"Value stated by {tags[culprit]}?"]
            elif split == "dev":
                questions = [f"What is the settled value for {name}?", f"What did {tags[culprit]} report?"]
            else:
                questions = [f"Resolve {name}. Which digit survives?", f"Recover the reading from {tags[culprit]}."]
            begin = len(header)+1 + sum(len(line)+1 for line in lines[:culprit])
            for task,(question,target) in enumerate(zip(questions,(ans,str(values[culprit])))):
                output.append(dict(family=family, pair=idx, world=world, task=task, scenario=scenario,
                                   multi=multi, culprit=culprit, source_span=[begin,begin+len(lines[culprit])],
                                   group=idx-1 if idx%8 in (1,3) else idx,
                                   text=prefix+"\n"+question+"\nAnswer:", answer=target,
                                   values=values, truth=truth))
    return output

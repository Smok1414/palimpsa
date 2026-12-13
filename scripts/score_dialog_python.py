"""Score saved Python generations with fixed tests in a WASI Python guest."""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RUNNER = '''
import contextlib, io, json
case = json.loads(CASE)
with io.StringIO() as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
    try:
        ns = {"__name__": "candidate"}
        exec(compile(case["source"], "<candidate>", "exec"), ns)
        fn = ns[case["function"]]
        got = [fn(*args) for args, _ in case["tests"]]
        result = {"executed": True, "functional": all(type(x) is type(y) and x == y for x, (_, y) in zip(got, case["tests"]))}
    except BaseException:
        result = {"executed": False, "functional": False}
print(json.dumps(result))
'''


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def score(item, spec, run_guest):
    result = {k: item[k] for k in ("suite", "id", "extracted", "syntax", "original_score")}
    result.update(executed=False, functional=False, timed_out=False)
    if not item["syntax"]:
        return result
    arity = spec.get("arity", 2)
    case = dict(source=item["source"], function=spec.get("function", "f"),
                tests=[(t[:arity], t[-1]) for t in spec["tests"]])
    run = run_guest(["-c", f"CASE = {json.dumps(case)!r}\n{RUNNER}"], deadline_s=3,
                    memory_bytes=128 * 1024 * 1024, output_bytes=4096)
    result["timed_out"] = run.trapped in ("deadline", "out of fuel")
    if run.exit_code == 0 and not run.trapped:
        try:
            verdict = json.loads(run.stdout)
            for key in ("executed", "functional"):
                result[key] = verdict.get(key) is True
        except (ValueError, AttributeError):
            pass
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("generations", type=Path)
    p.add_argument("evaluation", type=Path)
    p.add_argument("--runtime", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.runtime.resolve()))
    from wasi_python import run
    smoke = run(["-c", "import json; print(json.dumps(3+4))"], deadline_s=10)
    if smoke.exit_code != 0 or smoke.stdout.strip() != b"7":
        raise RuntimeError(f"WASI preflight failed: {smoke.stderr!r}")
    specs = {(r["suite"], r["id"]): r for r in rows(args.evaluation) if r["kind"] in ("code", "mbpp")}
    items = [r for r in rows(args.generations) if r["kind"] in ("code", "mbpp")]
    assert {(r["suite"], r["id"]) for r in items} == specs.keys() and len(items) == len(specs)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda r: score(r, specs[r["suite"], r["id"]], run), items))
    totals = {}
    for row in results:
        counts = totals.setdefault(row["suite"], Counter())
        counts["count"] += 1
        counts.update({k: int(v) for k, v in row.items() if isinstance(v, bool)})
    (args.generations.parent / "python_metrics.json").write_text(
        json.dumps({"runtime": "WASI Python", "counts": totals, "results": results}, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

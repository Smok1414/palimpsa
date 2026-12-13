"""Build the private Kaggle evaluation notebook and its benchmark-only input."""
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/kaggle"
BENCH = OUT / "gqa7-eval-benchmark-v16.zip"
TASKS = ("arc_easy", "hellaswag", "mathqa", "sciq")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = ("data/tokenizer/tokenizer.json",
             *(f"runs/local_10m/benchmark_cache/1300_{task}.parquet" for task in TASKS))
    checks = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    with ZipFile(BENCH, "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(ROOT / name, name)
    digest = hashlib.sha256(BENCH.read_bytes()).hexdigest()
    files = [*sorted((ROOT / "palimpsa").glob("*.py")),
             *(ROOT / "scripts" / f"{name}.py" for name in
               ("gqa7_pair", "gqa7_kaggle_eval", "gqa7_bench", "bench_1300_short"))]
    bundle = {f.relative_to(ROOT).as_posix(): base64.b64encode(f.read_bytes()).decode() for f in files}
    source = f'''import base64, hashlib, pathlib, subprocess, sys, tempfile, zipfile

inputs = pathlib.Path("/kaggle/input")
archives = list(inputs.rglob({BENCH.name!r}))
files = {bundle!r}
checks = {checks!r}
with tempfile.TemporaryDirectory() as directory:
    root = pathlib.Path(directory)
    if archives:
        if len(archives) != 1 or hashlib.sha256(archives[0].read_bytes()).hexdigest() != {digest!r}:
            raise RuntimeError("Benchmark archive digest mismatch")
        with zipfile.ZipFile(archives[0]) as archive:
            for rel in checks:
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(rel))
    else:
        for rel, expected in checks.items():
            matches = [p for p in inputs.rglob(pathlib.Path(rel).name)
                       if hashlib.sha256(p.read_bytes()).hexdigest() == expected]
            if not matches:
                raise RuntimeError(f"Missing pinned benchmark input: {{rel}}")
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(matches[0].read_bytes())
    for rel, encoded in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(encoded))
    subprocess.run([sys.executable, "-u", str(root / "scripts/gqa7_kaggle_eval.py"),
                    "--out", "/kaggle/working/gqa7_eval_v16"], cwd=root, timeout=45 * 60, check=True)
'''
    compile(source, "<eval notebook>", "exec")
    notebook = {"cells": [{"cell_type": "code", "id": "gqa7-eval", "execution_count": None,
                           "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 5}
    path = OUT / "gqa7_eval_v16.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    for artifact in (path, BENCH):
        print(f"{artifact}: {artifact.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

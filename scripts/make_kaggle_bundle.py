"""Pack the project code into one notebook cell for Kaggle (code never goes into the token dataset).

The cell writes the files to /kaggle/working/palimpsa_code (base64, so the editor cannot re-indent anything),
checks their sha256, then runs a script with live output. The cell never raises: any error is printed, so a
committed version always finishes and keeps its output.

Usage:
  python scripts/make_kaggle_bundle.py --session 1 --max-minutes 35         -> runs/kaggle/session1_cell.py
  python scripts/make_kaggle_bundle.py --script scripts/kaggle_s2.py \\
      --script-args "--session probe --max-hours 0.3" --name s2_probe        -> runs/kaggle/s2_probe_cell.py
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import shlex
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (sorted((ROOT / "palimpsa").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
         + [ROOT / "pyproject.toml"]
         + [ROOT / "scripts" / name for name in ("t4_gr_bench.py", "kaggle_session1.py", "kaggle_session2.py",
                                                 "plan_s2.py", "kaggle_s2.py", "p0_profile.py", "p0_t4_profile.py")])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, default=1, help="legacy sessions 1/2: scripts/kaggle_session<N>.py")
    ap.add_argument("--max-minutes", type=float, default=35.0, help="legacy sessions 1/2")
    ap.add_argument("--script", default="")
    ap.add_argument("--script-args", default="")
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    if args.script:
        script, script_args, name = args.script, shlex.split(args.script_args), args.name or Path(args.script).stem
    else:
        script = f"scripts/kaggle_session{args.session}.py"
        script_args, name = ["--max-minutes", str(args.max_minutes)], f"session{args.session}"
    parts = [f"# Palimpsa {name}: writes the project code, verifies it, runs {script} {' '.join(script_args)}.",
             "import base64, hashlib, pathlib, subprocess, sys",
             'CODE = pathlib.Path("/kaggle/working/palimpsa_code")',
             "FILES = {}"]
    files = FILES
    guarded = False
    if script == "scripts/gqa7_pair.py":
        files = sorted((ROOT / "palimpsa").glob("*.py")) + [ROOT / script]
        guarded = "--kaggle" in script_args
        if guarded:
            parts[1:1] = [
                "RUN_APPROVED = False  # Change only after action-specific approval.",
                "QUOTA_LEFT_HOURS = None  # Enter the observed remaining Kaggle quota.",
                "QUOTA_MULTIPLIER = 2  # Keep the conservative value until accounting is verified.",
                "MAX_HOURS = None  # Enter the approved session time cap.",
                "if not RUN_APPROVED or QUOTA_LEFT_HOURS is None or MAX_HOURS is None:",
                '    raise RuntimeError("Set explicitly approved GPU limits before launching the pair")',
            ]
    for path in files:
        data = path.read_bytes()
        rel = path.relative_to(ROOT).as_posix()
        b64 = "\n".join(textwrap.wrap(base64.b64encode(data).decode("ascii"), 76))
        parts.append(f'FILES["{rel}"] = ("{hashlib.sha256(data).hexdigest()}", """\n{b64}\n""")')
    parts += [
        "try:",
        "    for rel, (digest, b64) in FILES.items():",
        "        raw = base64.b64decode(b64)",
        "        assert hashlib.sha256(raw).hexdigest() == digest, rel",
        "        target = CODE / rel",
        "        target.parent.mkdir(parents=True, exist_ok=True)",
        "        target.write_bytes(raw)",
        '    print(f"wrote {len(FILES)} files to {CODE}", flush=True)',
        f"    cmd = [sys.executable, \"-u\", \"{script}\"] + {script_args!r}",
        *(['    cmd += ["--quota-left-hours", str(QUOTA_LEFT_HOURS), "--quota-multiplier", str(QUOTA_MULTIPLIER),',
           '            "--max-hours", str(MAX_HOURS)]'] if guarded else []),
        "    proc = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
        "    for line in proc.stdout:",
        '        print(line, end="", flush=True)',
        '    print("exit code", proc.wait())',
        "except Exception as exc:  # never fail the cell: the version must finish and keep its output",
        '    print("cell error:", repr(exc), flush=True)',
    ]
    out = ROOT / "runs" / "kaggle" / f"{name}_cell.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"{out}: {len(files)} files, {out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

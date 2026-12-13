"""Pack the code needed on a rented machine into runs/cloud/palimpsa_code.tar.gz (no data, no runs, no caches).

  python scripts/cloud/pack_code.py
Contents: palimpsa/, scripts/, tests/, pyproject.toml, scripts/cloud/requirements-pod.txt. Unpack on the machine with
`tar xzf palimpsa_code.tar.gz` inside the project folder.
"""
from __future__ import annotations

import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS = ("palimpsa", "scripts", "tests", "pyproject.toml")


def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if "__pycache__" in info.name or info.name.endswith((".pyc", ".tmp")) else info


def main() -> None:
    out = ROOT / "runs" / "cloud" / "palimpsa_code.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for part in PARTS:
            tar.add(ROOT / part, arcname=part, filter=keep)
    with tarfile.open(out) as tar:
        names = tar.getnames()
    print(f"{out}: {out.stat().st_size:,} bytes, {len(names)} entries")


if __name__ == "__main__":
    main()

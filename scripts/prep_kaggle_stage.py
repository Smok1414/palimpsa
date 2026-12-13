"""Stage the private Kaggle dataset folder: only train/val token files, val offsets and tokenizer.json.

Files are hard links (no extra disk space). No raw text, hashes or stats go into the folder. The folder also
holds dataset-metadata.json, which the Kaggle CLI requires (title, id, license; no data). The file list with
sizes and sha256 is written to data/kaggle_upload_manifest.json (outside the folder, so it is not uploaded).

Usage: python scripts/prep_kaggle_stage.py --username <kaggle-username>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palimpsa.data import DOMAINS, ROOT, TOKENIZER, TOKENS  # noqa: E402

STAGE = ROOT / "data" / "kaggle_upload"
MANIFEST = ROOT / "data" / "kaggle_upload_manifest.json"
SLUG = "palimpsa-tokens-v1"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", required=True)
    args = ap.parse_args()
    sources = []
    for d in DOMAINS:
        sources += [(TOKENS / d / "train.bin", f"{d}_train.bin"), (TOKENS / d / "val.bin", f"{d}_val.bin"),
                    (TOKENS / d / "val_offsets.npy", f"{d}_val_offsets.npy")]
    sources.append((TOKENIZER, "tokenizer.json"))
    raw = json.loads((ROOT / "data" / "raw" / "manifest.json").read_text(encoding="utf-8"))
    for f in raw["files"]:  # evaluation sets, flattened: the Kaggle CLI/UI drops sub-folders
        if f["repo"] == "nyu-mll/blimp":
            sources.append((ROOT / f["local"], f"blimp_{Path(f['path']).parent.name}.parquet"))
        elif f["repo"] == "EleutherAI/lambada_openai":
            sources.append((ROOT / f["local"], "lambada_openai_en.parquet"))
    STAGE.mkdir(parents=True, exist_ok=True)  # nothing is deleted: existing identical links are kept
    files = []
    for src, name in sources:
        dst = STAGE / name
        if dst.exists() and not os.path.samefile(src, dst):
            raise SystemExit(f"{dst} exists and is not a link to {src}; refusing to overwrite")
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        files.append({"name": name, "size": dst.stat().st_size, "sha256": sha256_of(dst),
                      "source": str(src.relative_to(ROOT)).replace("\\", "/")})
    metadata = {
        "title": "Palimpsa tokens v1",
        "id": f"{args.username}/{SLUG}",
        "subtitle": "Tokenized web/code/math mix (32k BPE, uint16) for a 100M LM study",
        "description": (
            "Token files only (no raw text): <domain>_train.bin / <domain>_val.bin are uint16 token streams with "
            "EOS (id 0) after every document; <domain>_val_offsets.npy are int64 document boundaries; "
            "tokenizer.json is the 32,000-token byte-level BPE. Derived from: HuggingFaceFW/fineweb-edu "
            "(ODC-By 1.0, CommonCrawl ToU), HuggingFaceTB/finemath (ODC-By 1.0, CommonCrawl ToU), "
            "allenai/olmo-mix-1124 StarCoder Python subset (ODC-By 1.0). Validation documents are deduplicated "
            "against the training data. Evaluation sets (unmodified parquet): blimp_<task>.parquet from "
            "nyu-mll/blimp (CC BY 4.0) and lambada_openai_en.parquet from EleutherAI/lambada_openai (MIT). "
            "SHA256SUMS.txt lists the sha256 of every file."),
        "licenses": [{"name": "other"}],
    }
    (STAGE / "dataset-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    sums = "".join(f"{f['sha256']}  {f['name']}\n" for f in sorted(files, key=lambda f: f["name"]))
    (STAGE / "SHA256SUMS.txt").write_text(sums, encoding="ascii", newline="\n")
    MANIFEST.write_text(json.dumps({"dataset": metadata["id"], "files": files}, indent=1), encoding="utf-8")
    allowed = {f["name"] for f in files} | {"dataset-metadata.json", "SHA256SUMS.txt"}
    present = {p.name for p in STAGE.iterdir()}
    if present - allowed or any(p.is_dir() for p in STAGE.iterdir()):
        raise SystemExit(f"unexpected entries in the upload folder: {sorted(present - allowed)}")
    total = sum(f["size"] for f in files)
    for f in files:
        if not f["name"].startswith("blimp_"):
            print(f"{f['name']:26s} {f['size']:>15,d}  {f['sha256']}")
    blimp = [f for f in files if f["name"].startswith("blimp_")]
    print(f"{'blimp_*.parquet (' + str(len(blimp)) + ')':26s} {sum(f['size'] for f in blimp):>15,d}")
    print(f"{'SHA256SUMS.txt':26s} {(STAGE / 'SHA256SUMS.txt').stat().st_size:>15,d}  (sha256 of all {len(files)} files)")
    print(f"{'dataset-metadata.json':26s} {(STAGE / 'dataset-metadata.json').stat().st_size:>15,d}  (CLI metadata)")
    print(f"total data {total:,} bytes in {len(files)} files -> {metadata['id']} (private)")


if __name__ == "__main__":
    main()

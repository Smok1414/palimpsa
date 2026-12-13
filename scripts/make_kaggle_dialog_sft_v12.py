"""Build the one private Kaggle cell for the paired v1.2 job."""
import argparse
import base64
import gzip
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "runs/local_10m/paired_dialog_sft_v12/payload"
SCRIPTS = ("kaggle_dialog_sft_v12","paired_dialog_sft","dialog_sft_data","pilot_lm_mix5",
           "bench_binding","bench_binding_query_switch","bench_binding_formats","bench_1300_short",
           "pilot_binding_format_training")
DATA = ("train.jsonl","validation.jsonl","test.jsonl","external.jsonl","design.json")
TOKEN_SHA = "cbc1e52e96a180103432fa174ba10965cdf2cdcd0d9862c8adaf0f61f4c5870a"

WRAPPER = r'''
def stage(code):
    for rel,(expected,b64) in PAYLOAD.items():
        raw = gzip.decompress(base64.b64decode(b64))
        assert hashlib.sha256(raw).hexdigest()==expected
        dst = code / rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(raw)


def mount_parents(dataset, target):
    files = {
        "palimpsa_chain.json": "palimpsa_chain.json",
        "s2/B_long_b/ckpt.pt": "palimpsa_sft_v12_base.pt",
        "s2/S_long_b/ckpt.pt": "palimpsa_sft_v12_syma.pt",
    }
    missing = [source for source in files.values() if not (dataset / source).is_file()]
    if missing:
        raise RuntimeError(f"Missing v10 parent inputs in the pinned dataset: {missing}")
    for relative, source in files.items():
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dataset / source, dest)
    return target


def run(code, inp, out):
    stage(code)
    # Match only the existing private training-token dataset by directory and original tokenizer hash.
    candidates = [p for p in inp.glob("**/tokenizer.json") if
                  "palimpsa-tokens-v1" in p.parts and (p.parent/"SHA256SUMS.txt").is_file()
                  and hashlib.sha256(p.read_bytes()).hexdigest()==TOK_SHA]
    if len(candidates)!=1:
        raise RuntimeError("Mount the existing palimpsa-tokens-v1 dataset exactly once")
    tok = candidates[0]
    for expected in ("web_val.bin","code_val.bin","math_val.bin"):
        sha = next(s.split()[0] for s in (tok.parent/"SHA256SUMS.txt").read_text().splitlines()
                   if pathlib.Path(s.split()[-1]).name.lstrip("*")==expected)
        with (tok.parent / expected).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==sha
    with tempfile.TemporaryDirectory(prefix="palimpsa_parents_") as parent_dir:
        parents = mount_parents(tok.parent, pathlib.Path(parent_dir))
        args = [sys.executable,"-u",str(code/"scripts/kaggle_dialog_sft_v12.py"),
                "--payload",str(code/"payload"),"--input-root",str(parents),"--data-root",str(tok.parent),
                "--tokenizer",str(tok),"--output",str(out),"--max-minutes","45"]
        completed = subprocess.run(args,cwd=code,check=False)
    if completed.returncode:
        for name in ("base.log", "syma.log"):
            log = out / name
            if log.is_file():
                with log.open("rb") as f:
                    f.seek(max(0, log.stat().st_size - 8192))
                    print(name, f.read().decode("utf8", errors="replace"), flush=True)
    return {"ok":completed.returncode==0,"returncode":completed.returncode}


if __name__ == "__main__":
    work = pathlib.Path("/kaggle/working")
    out = work / "sft_v12"
    out.mkdir(parents=True, exist_ok=True)
    try:
        status = run(work / "palimpsa_code", pathlib.Path("/kaggle/input"), out)
    except Exception as exc:
        status = {"ok":False,"error_type":type(exc).__name__,"error":str(exc)}
    (out/"status.json").write_text(json.dumps(status),encoding="utf8")
    print("PALIMPSA_V12_STATUS",json.dumps(status),flush=True)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--stage-dir",type=Path,help="Unpack the built cell into a new local directory")
    args = parser.parse_args()
    files = {f"palimpsa/{p.name}":p for p in sorted((ROOT/"palimpsa").glob("*.py"))}
    files.update({f"scripts/{s}.py":ROOT/"scripts"/f"{s}.py" for s in SCRIPTS})
    files.update({f"payload/{name}":PAYLOAD/name for name in DATA})
    lines = ["# Palimpsa v1.2: private notebook only.",
             "import base64, gzip, hashlib, json, pathlib, shutil, subprocess, sys, tempfile",
             f"TOK_SHA = {TOKEN_SHA!r}", "PAYLOAD = {}"]
    for name,path in files.items():
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        packed = base64.b64encode(gzip.compress(raw,mtime=0))
        assert gzip.decompress(base64.b64decode(packed))==raw
        lines.append(f"PAYLOAD[{name!r}] = ({sha!r}, (")
        lines.extend(repr(packed[i:i+100]) for i in range(0,len(packed),100))
        lines.append("))")
    cell="\n".join(lines)+WRAPPER
    dest=ROOT/"runs/kaggle/dialog_sft_v12_cell.py"
    compiled = compile(cell,str(dest),"exec")
    if args.verify_only:
        assert dest.read_bytes()==cell.encode("utf8")
    else:
        dest.write_bytes(cell.encode("utf8"))
    if args.stage_dir:
        args.stage_dir.mkdir(parents=True)
        namespace = {"__name__":"_bundle_preflight"}
        exec(compiled,namespace)
        namespace["stage"](args.stage_dir)
    print(dest,len(files),"files",len(cell.encode("utf8")),"bytes")


if __name__=="__main__":
    main()

"""Offline file integrity/readiness check; no external connection required."""
import _bootstrap
import json
from src.data.acquire import sha256

if __name__=="__main__":
    registry=json.loads((_bootstrap.ROOT/"configs/datasets.json").read_text())
    problems=[]
    for e in registry["datasets"]:
        p=_bootstrap.ROOT/e["raw_path"]
        if not p.is_file():problems.append(f"Missing raw: {e['raw_path']}")
        elif sha256(p)!=e["sha256"]:problems.append(f"Hash mismatch: {e['raw_path']}")
        for path in e["output_paths"]:
            if not (_bootstrap.ROOT/path).is_file():problems.append(f"Missing prepared: {path}")
    for folder in ["hmm","queue","smog","kepler"]:
        if not (_bootstrap.ROOT/f"artifacts/{folder}/results.json").exists():problems.append(f"Missing {folder} results")
    print(json.dumps({"status":"FAIL" if problems else "PASS", "registered_files":len(registry["datasets"]),"problems":problems},indent=2))
    raise SystemExit(bool(problems))

"""Explicit online acquisition or manual workspace-local file registration."""
import _bootstrap
import argparse
import logging
import os
from pathlib import Path
from src.data.acquire import fetch_f1, fetch_f1_archive, fetch_airport, fetch_kepler, fetch_smog, register

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=["f1","airport","smog","kepler","all"], required=True)
    parser.add_argument("--manual-path", type=Path, help="Existing raw file inside workspace")
    parser.add_argument("--source-url")
    parser.add_argument("--terms")
    parser.add_argument("--offline",action="store_true",help="Verify/reuse raw files; fail if a download would be needed")
    parser.add_argument("--f1-source", choices=["fastf1", "archive"], default="archive", help="Primary attempted; archive is the verified fallback")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.offline:os.environ["SIL_OFFLINE"]="1"
    if args.manual_path:
        path = args.manual_path.resolve()
        if not path.is_relative_to(_bootstrap.ROOT) or not path.is_file() or not args.source_url or not args.terms:
            parser.error("Manual import needs an existing workspace file, --source-url and --terms")
        register(args.module, path, args.source_url, "Manual import; inspect before preparation", args.terms)
    else:
        failed=[]
        for module in (["f1","airport","smog","kepler"] if args.module == "all" else [args.module]):
            try:
                {"f1":fetch_f1 if args.f1_source == "fastf1" else fetch_f1_archive,
                 "airport":fetch_airport,"smog":fetch_smog,"kepler":fetch_kepler}[module]()
            except Exception:
                failed.append(module)
                logging.exception("Acquisition failed for %s. Preserve raw files; consult reports/data_audit.md for manual recovery.", module)
                if args.module != "all":
                    raise
        if failed:raise SystemExit(f"Acquisition incomplete: {', '.join(failed)}; consult source access log")

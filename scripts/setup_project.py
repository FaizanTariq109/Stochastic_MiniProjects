"""Create a local environment and reproduce the public-data analyses."""
import _bootstrap
import argparse
import hashlib
import json
import subprocess
import sys
import venv

ROOT = _bootstrap.ROOT


def verify_downloaded_sources() -> None:
    """Check shipped reference hashes before fitting anything to a fresh download."""
    registry=json.loads((ROOT/"configs/datasets.json").read_text(encoding="utf-8"))
    for entry in registry["datasets"]:
        path=ROOT/entry["raw_path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry["sha256"]:
            raise RuntimeError(f"Source missing or changed: {entry['raw_path']}. Stop and inspect docs/SOURCES.md; do not treat new data as the verified original.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true", help="Open the local Streamlit server after successful setup")
    parser.add_argument("--plan", action="store_true", help="Print the setup steps without installing, fetching or fitting")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12: py -3.12 scripts/setup_project.py --launch")
    python = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    commands = [
        [str(python), "-m", "pip", "install", "-r", "requirements.txt"],
        [str(python), "-m", "pip", "check"],
        [str(python), "scripts/check_environment.py"],
        [str(python), "scripts/fetch_data.py", "--module", "all"],
        [str(python), "scripts/prepare_data.py", "--module", "all"],
        [str(python), "scripts/train_models.py", "--module", "all"],
        [str(python), "scripts/generate_reports.py"],
        [str(python), "scripts/health_check.py"],
    ]
    if args.launch:
        commands.append([str(python), "-m", "streamlit", "run", "app.py"])
    if args.plan:
        print("Project:", ROOT)
        print("Create project-local .venv if absent, then:")
        for command in commands:
            print(subprocess.list2cmdline(command))
        return 0
    print("First setup needs internet for Python dependencies and public data.", flush=True)
    print("All environments, downloads and generated output stay inside:", ROOT, flush=True)
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(ROOT / ".venv")
    for index, command in enumerate(commands, start=1):
        print(f"\n[{index}/{len(commands)}] {subprocess.list2cmdline(command)}", flush=True)
        try:
            subprocess.run(command, cwd=ROOT, check=True)
            if "scripts/fetch_data.py" in command:
                verify_downloaded_sources()
        except subprocess.CalledProcessError as exc:
            print(f"\nStopped at the failing command (exit {exc.returncode}). No source files were deleted.", file=sys.stderr)
            print("Fix the reported issue, then rerun this setup. Source recovery: docs/SOURCES.md.", file=sys.stderr)
            return exc.returncode or 1
        except RuntimeError as exc:
            print(str(exc),file=sys.stderr)
            return 1
    if not args.launch:
        print("\nReady. Launch with:")
        print(subprocess.list2cmdline([str(python), "-m", "streamlit", "run", "app.py"]))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped by the user. Rerun setup to continue.")
        raise SystemExit(130)

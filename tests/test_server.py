"""Launch the actual CLI server, probe it over loopback, then stop our process."""

import json
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from src.config import ROOT


def test_streamlit_server_launches_and_stops():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "streamlit", "run", "app.py",
               "--server.address", "127.0.0.1", "--server.port", str(port),
               "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    log_dir = ROOT / ".local" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "streamlit-launch.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 40
            while True:
                assert process.poll() is None, "Streamlit exited before becoming ready; see .local/logs"
                try:
                    with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as response:
                        health = response.read().decode()
                        assert response.status == 200 and health == "ok"
                    break
                except (URLError, TimeoutError):
                    if time.monotonic() > deadline:
                        raise AssertionError("Streamlit failed to become ready within 40 seconds")
                    time.sleep(0.2)
            with urlopen(f"http://127.0.0.1:{port}/", timeout=3) as response:
                assert response.status == 200
                assert "text/html" in response.headers["Content-Type"]
            (log_dir / "launch-smoke.json").write_text(json.dumps({
                "command": command, "health_status": 200, "health_body": health,
                "root_status": 200, "scope": "loopback CLI launch and HTTP only; page execution tested by AppTest",
            }, indent=2), encoding="utf-8")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    assert process.poll() is not None

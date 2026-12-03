"""Keep command-line caches local and enable imports when executed by filename."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key, folder in {"TEMP": "tmp", "TMP": "tmp", "XDG_CACHE_HOME": "cache",
                    "XDG_CONFIG_HOME": "config", "MPLCONFIGDIR": "matplotlib",
                    "ASTROPY_CACHE_DIR": "astropy", "PIP_CACHE_DIR": "pip-cache"}.items():
    path = ROOT / ".local" / folder
    path.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(path)
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

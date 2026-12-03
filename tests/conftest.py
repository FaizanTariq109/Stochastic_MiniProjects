"""Keep test/library caches and temporary output inside this project."""
import os
from pathlib import Path

root=Path(__file__).resolve().parents[1]
for key,folder in {"TEMP":"tmp","TMP":"tmp","MPLCONFIGDIR":"matplotlib",
                   "XDG_CACHE_HOME":"cache","XDG_CONFIG_HOME":"config"}.items():
    path=root/".local"/folder
    path.mkdir(parents=True,exist_ok=True)
    os.environ[key]=str(path)
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"]="false"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"


def pytest_addoption(parser):
    parser.addoption("--with-data",action="store_true",help="Run local real-data/model/UI integration tests after setup")


def pytest_collection_modifyitems(config,items):
    if config.getoption("--with-data"):
        return
    import pytest
    skipped=pytest.mark.skip(reason="Real-data integration: run setup, then pytest --with-data")
    for item in items:
        if item.get_closest_marker("data"):
            item.add_marker(skipped)

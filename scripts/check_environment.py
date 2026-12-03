"""Offline import/API smoke check; does not search for or download datasets."""

import _bootstrap  # Configure workspace-local caches before importing optional libraries.

import importlib
from importlib.metadata import version
import inspect
import json
import platform
import sys

PACKAGES = {
    "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
    "scikit-learn": "sklearn", "hmmlearn": "hmmlearn.hmm",
    "simpy": "simpy", "fastf1": "fastf1", "lightkurve": "lightkurve",
    "astropy": "astropy", "plotly": "plotly", "streamlit": "streamlit",
    "openpyxl": "openpyxl", "pytest": "pytest", "joblib": "joblib",
}


def check_environment() -> dict:
    if sys.version_info[:2] not in {(3, 11), (3, 12)}:
        raise RuntimeError("Use Python 3.11 or 3.12 as specified in PROJECT_PLAN.md.")
    modules = {package: importlib.import_module(module) for package, module in PACKAGES.items()}
    session = importlib.import_module("fastf1.core").Session
    gp = importlib.import_module("sklearn.gaussian_process").GaussianProcessRegressor
    hmm = modules["hmmlearn"].CategoricalHMM
    hmm(n_components=3, n_features=3, random_state=4032)
    assert {"laps", "telemetry", "weather", "messages"} <= set(inspect.signature(session.load).parameters)
    assert {"mission", "author", "exptime"} <= set(inspect.signature(modules["lightkurve"].search_lightcurve).parameters)
    assert {"alpha", "kernel", "random_state"} <= set(inspect.signature(gp).parameters)
    for api in ("page_link", "set_page_config", "cache_data", "cache_resource"):
        assert callable(getattr(modules["streamlit"], api))
    return {
        "python": platform.python_version(), "executable": sys.executable,
        "packages": {name: version(name) for name in PACKAGES},
        "api_signatures": {
            "CategoricalHMM": str(inspect.signature(hmm)),
            "Session.load": str(inspect.signature(session.load)),
            "search_lightcurve": str(inspect.signature(modules["lightkurve"].search_lightcurve)),
            "GaussianProcessRegressor": str(inspect.signature(gp)),
        },
        "status": "PASS: imports and required API signatures; no acquisition or training",
    }


if __name__ == "__main__":
    print(json.dumps(check_environment(), indent=2))

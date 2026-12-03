"""Public project metadata and repository-root paths; no I/O on import."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_TITLE = "Stochastic Mini Projects"
PROJECT_TAGLINE = "Hidden states · waiting lines · Gaussian processes"
RANDOM_SEED = 4032
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"


@dataclass(frozen=True)
class Module:
    key: str
    title: str
    page: str
    color: str
    method: str
    question: str
    limitation: str
    phase: str


MODULES = (
    Module("f1", "F1 Tyre Intelligence", "pages/01_F1_Tyre_Intelligence.py",
           "#FF5A67", "Hidden Markov Model",
           "Can lap timing reveal persistent tyre-performance regimes?",
           "Inferred pace-loss regimes are not measurements of physical tyre wear.", "P2"),
    Module("airport", "Airport Queue Lab", "pages/02_Airport_Queue_Lab.py",
           "#5CD6E8", "M/M/c queueing theory",
           "How does screening capacity affect waiting under stated assumptions?",
           "A simplified queue scenario is not an operational airport recommendation.", "P3"),
    Module("smog", "Lahore Smog", "pages/03_Lahore_Smog.py",
           "#FFC969", "Gaussian process forecasting",
           "Can historical PM2.5 support a short-horizon probabilistic forecast?",
           "Forecast uncertainty must be validated; this is not a health warning service.", "P4"),
    Module("kepler", "Kepler Transit Lab", "pages/04_Kepler_Transit_Lab.py",
           "#B9A0FF", "Gaussian process detrending",
           "Can stellar variability be estimated to reveal known transit dips?",
           "An ephemeris-informed demonstration does not independently discover a planet.", "P5"),
)

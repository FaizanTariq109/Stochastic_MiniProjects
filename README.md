# Stochastic Mini Projects

Four interactive applications for understanding uncertainty through real public
data, explicit mathematics and held-out evaluation.

![Dashboard preview](assets/previews/dashboard.jpg)

| Application | Method | What it demonstrates |
|---|---|---|
| **F1 Tyre Intelligence** | Discrete hidden Markov model | Persistent pace-loss regimes, causal filtering and retrospective sequence decoding |
| **Airport Queue Lab** | M/M/c queue and SimPy | Capacity, stability, waiting-time targets and replicated simulation under explicit assumptions |
| **Lahore Smog Intelligence** | Gaussian process forecasting | Chronological forecasts, baselines and uncertainty for CAMS estimates |
| **Kepler Transit Lab** | Gaussian process detrending | Stellar baseline reconstruction around known planetary transits |

The interface includes working controls, Plotly visualizations, probability
matrices, numerical calculation steps, dataset exploration and CSV downloads.
Custom mathematics lives separately from Streamlit presentation.

## Quick start — Windows, Python 3.12

Clone/download this repository and open PowerShell in its root folder. First
setup requires internet for pinned dependencies and public source downloads:

```powershell
py -3.12 scripts/setup_project.py --launch
```

Alternatively, double-click `START_APP.cmd` after installing Python 3.12 with
the Python launcher. Setup creates `.venv` locally, installs requirements,
checks source hashes, prepares datasets, fits the bounded CPU models, generates
reports and starts the dashboard. No activation, administrator access or
execution-policy change is needed. Keep the folder structure intact.

Open **http://127.0.0.1:8501**. After preparation, normal launches work offline:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Stop with Ctrl+C. If that port is occupied, add `--server.port 8502` and use
the corresponding URL. Do not terminate unrelated processes.

## Evidence and scope

| Application | Verified source-derived scope | Default benchmark |
|---|---|---|
| F1 | Five 2024 races; 5,837 raw laps; 4,013 model observations | 626 Abu Dhabi observations held out; HMM log-likelihood/lap −0.869807 vs −1.098491 baseline |
| Airport | 551 observed arrival intervals; 805 total numeric workbook samples | Assumed default: analytic Wq 0.079270 min vs simulated mean 0.081626 min |
| Lahore | 1,295 valid daily-indexed CAMS estimates | 259 fixed-origin targets: MAE 19.9404, RMSE 28.1231 µg/m³; interval coverage 92.28% |
| Kepler | Q5 observed flux; 810 points in default 20-day window | 34 OOT holdout points: GP RMSE 288.342 ppm vs interpolation 402.664 ppm |

These summarize one deterministic verified run. The fixed-origin Lahore block
is a long-range stress test, separate from the rolling 1–7 day evaluation.
Detailed parameters, seed stability, baseline comparisons and interval widths
are in [results](reports/results.md). The [mathematics walkthrough](reports/mathematics.md)
shows actual numerical steps.

## Reproduce each stage

```powershell
.venv\Scripts\python.exe scripts/fetch_data.py --module all
.venv\Scripts\python.exe scripts/prepare_data.py --module all
.venv\Scripts\python.exe scripts/train_models.py --module all
.venv\Scripts\python.exe scripts/generate_reports.py
.venv\Scripts\python.exe scripts/health_check.py
```

Fetch, prepare and train commands accept `--module f1|airport|smog|kepler|all`.
Fetch is bounded and idempotent; `--offline` refuses to download missing files.
F1 defaults to the verified archive fallback. Source checksums, terms and URLs
are in `configs/datasets.json`; changed sources must be investigated before
being treated as the verified originals.

Data and model binaries are **not bundled**. They are generated under ignored
`data/` and `artifacts/` directories. No page downloads data at startup.
Default GP outputs are precomputed by setup; custom settings use forms and
caches keyed by data/settings. Exact GPs are capped at 800/900 training points;
optimization and queue simulations have explicit CPU/event budgets.

## Tests

After installing dependencies, self-contained mathematical/schema/security tests
can run without downloading datasets:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

After full setup, run all real-data, model, page and interaction checks:

```powershell
.venv\Scripts\python.exe -m pytest -q --with-data
```

The `data` marker is explicitly skipped in the first command. Tiny artificial
fixtures are labelled **synthetic TEST ONLY**. Core checks compare HMM recursion
to exhaustive enumeration/hmmlearn, queues to closed forms and simulation, and
the custom Cholesky GP posterior to scikit-learn. Integration tests include
source hashes, chronology, transit masking, future-target perturbation checks,
page controls with outbound sockets blocked and a real Streamlit CLI launch.
Release evidence is recorded in [VALIDATION.md](docs/VALIDATION.md).

## Interpretation matters

- F1 hidden states are inferred pace-loss regimes, **not physical tyre wear**.
  Fuel, traffic and management confound timing. Full-segment Viterbi uses future
  laps; causal filtering does not.
- Airport source documentation does not establish native units, clocks or an
  equivalent resource stage. Units/service are explicit **scenario assumptions**;
  simulated/analytic waits are not validated real airport waits.
- Lahore uses the approved **CAMS model-estimate fallback, not ground sensors**.
  Daily aggregation/completeness are unspecified; rolling evaluation has only
  eight origins per horizon. Nominal intervals can be wide or miscalibrated.
- Kepler uses a **known ephemeris**, not independent discovery. Its published
  BJD-UTC epoch is converted to TDB before BKJD alignment. Mask/kernel choices,
  missing cadence and approximate uncertainty propagation affect conclusions.

## Data sources and repository layout

[Source records and terms](docs/SOURCES.md) retain independent researcher and
provider attribution. Dataset licenses are separate from repository code;
public access does not imply unrestricted redistribution.

`src/{hmm,queue,gp}` contains the mathematics and model pipelines; `src/data`
handles explicit acquisition/audits; `src/ui`, `app.py` and `pages` present the
analyses. `scripts` provides setup/reproduction commands; `tests` verifies them.
See [methodology](docs/METHODOLOGY.md) and the [demo/recovery guide](docs/DEMO_GUIDE.md).

# Demonstration and recovery

## Run

First setup: Python 3.12, `python scripts/setup_project.py --launch`.
Later: `.venv\Scripts\python.exe -m streamlit run app.py` from repository root.
Open http://127.0.0.1:8501. Data/models must be prepared before offline use.

## Suggested six-minute walkthrough

1. Home: identify observed F1/Kepler, modelled CAMS and assumed queue scenarios.
2. F1: choose a driver/stint; move replay one lap. Contrast causal probabilities
   with retrospective Viterbi, show A/B and a numerical recurrence, then the
   whole-race held-out likelihood and wear limitations.
3. Queue: state the unit/service assumptions, change demand and submit. Compare
   stability, target optimizer, Erlang C and replicated simulation.
4. Lahore: say CAMS estimates explicitly; adjust horizon/kernel and submit.
   Compare fixed-origin and rolling evaluations, baselines and uncertainty width.
5. Kepler: inspect observed flux, GP baseline and transit mask; switch to phase
   folding. Show held-out OOT blocks, baseline comparisons and UTC→TDB correction.
6. Methodology: inspect source terms/local readiness and download an analysis CSV.

## Recover

- If the port is occupied, use `--server.port 8502` rather than terminating
  unrelated processes.
- Check `python scripts/health_check.py` using the local environment.
- Missing prepared files: `python scripts/prepare_data.py --module all`.
- Missing models: `python scripts/train_models.py --module all`.
- Missing raw data: explicit `python scripts/fetch_data.py --module all`.
  `--offline` fails if originals are missing. Never download during page load.
- Regenerate numerical documentation: `python scripts/generate_reports.py`.
- Run self-contained tests with `python -m pytest -q`; after setup use
  `python -m pytest -q --with-data` for real-data/model/UI checks.

Bound warnings and small-sample uncertainty are limitations, not permission to
hide diagnostics. Use default settings for a timed presentation. See SOURCES.md
for source access/recovery and reports/mathematics.md for numerical steps.

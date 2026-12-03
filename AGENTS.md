# Public repository instructions

This is Stochastic Mini Projects, a local reproducible research demonstration
of categorical HMMs, M/M/c queues and Gaussian processes. Keep interface and
generated documentation free of personal, course and institutional attribution.
Retain independent dataset/research citations and license notices.

- Never invent measurements, schemas, fitted results or evaluation metrics.
- Distinguish observed timing/flux, modelled CAMS values, inferred regimes,
  assumptions and simulated queue outcomes.
- Keep pure mathematics separate from Streamlit presentation. Preserve
  group/chronological holdouts, causal preprocessing and explicit transit masks.
- Downloads are explicit commands; app startup must work offline after setup.
- All local environments, raw/prepared data, models and caches are ignored.
  Do not commit them or secrets. Preserve immutable raw files.
- Run `python -m pytest -q` for self-contained tests and
  `python -m pytest -q --with-data` after full preparation. Document actual
  verification evidence in docs/VALIDATION.md.
- Keep setup usable on Windows with Python 3.12 and no activation or
  execution-policy changes. Do not add live network calls to page loads.

# Release verification

Verified on 3 December 2026 with Python 3.12.16 on Windows and the existing
verified local environment represented by the 102 pinned packages in
requirements.txt. This release was not verified by installing a third fresh
environment. No continuous-integration run is claimed.

## Reproduction and tests

The following commands ran from this repository using that Python interpreter:

```powershell
python scripts/fetch_data.py --module all --offline
python scripts/prepare_data.py --module all
python scripts/train_models.py --module all
python scripts/generate_reports.py
python scripts/health_check.py
python -m pytest -q
python -m pytest -q --with-data
```

- All four preparation and training pipelines completed successfully. The
  offline acquisition command reused genuine previously downloaded sources;
  it did not download replacement observations. All 15 registered original
  files passed SHA256 checks.
- Self-contained suite: **13 passed, 20 explicitly skipped in 29.35 s**.
  Skips are the real-data checks, enabled with `--with-data`.
- Full suite: **33 passed in 73.50 s**. This covers mathematical reference
  comparisons, source/processed-data validation, held-out splits, future-target
  perturbations, public profile checks, generated reports, all six pages and
  functional interactions with outbound sockets blocked. It also launches an
  actual Streamlit CLI subprocess and checks its health and HTML endpoints.
- After the final documentation-reference fixes, the affected page/profile
  checks passed again: **11 passed in 30.26 s**. `pip check` found no broken
  requirements; the environment import/API check and setup `--plan` passed.
- Model results and numerical walkthroughs were regenerated from local
  artifacts by the public report generator. Results are in
  [results.md](../reports/results.md) and
  [mathematics.md](../reports/mathematics.md).
  All four regenerated result JSONs exactly matched the verified reference run.

## Browser review

Started `python -m streamlit run app.py --server.port 8502 --server.address
127.0.0.1` and inspected the actual public homepage and F1 lab in a browser.
The neutral title/sidebar appeared correctly and charts rendered. Changing
the replay slider from lap 36 to 35 changed the displayed pace loss from
+0.922 s to +0.735 s and truncated the causal charts at lap 35. Full-segment
Viterbi remained explicitly labelled retrospective.

Fresh public-copy screenshots:

- [Homepage](../assets/previews/dashboard.jpg)
- [F1 replay](../assets/previews/f1-replay.jpg)

The public tree excludes downloaded data, model binaries, environments, caches,
private working records and earlier screenshots. Source researcher/provider
citations remain. Public setup retrieves sources explicitly, verifies their
reference hashes and reconstructs local outputs; app startup requires no
internet after preparation.

## Limits

Live source availability can change. The published setup reports failures and
requires inspection if a reference hash changes. Airport units/service remain
assumptions; Lahore uses CAMS estimates rather than monitors; F1 regimes are
not physical wear measurements; Kepler is a known-transit demonstration.
See [sources](SOURCES.md) and [methodology](METHODOLOGY.md).

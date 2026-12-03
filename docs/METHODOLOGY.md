# Methodology

## Evidence and reproducibility

Acquisition is explicit and bounded; raw files are immutable, checksummed and
ignored. Preparation validates actual source fields and records missingness,
duplicates, units, exclusions and local sample rows. Reference metadata excludes
raw samples. No network calls occur at Streamlit startup. Fixed seeds, bounded
CPU workloads and local caches support repeatable demonstration.

## Discrete HMM

Use strict accurate dry green-flag laps, excluding pits, first race laps,
deleted/generated timings and missing fields. Every race/driver/stint is split
again at invalid-lap gaps; no transition crosses a boundary. Eligible runs have
at least six valid laps. The first three initialize a causal median pace baseline
and are not decoded. Training-only pace-loss quantiles produce three symbols.
Four deterministic Baum–Welch fits compete on training likelihood; state labels
are ordered by expected emission rank. Abu Dhabi is held out as a whole race.

Scaled Forward computes causal probabilities and sequence likelihood; log-space
Viterbi returns the retrospective joint-best path. Both are tested against
enumeration and hmmlearn. Occupancy/seed stability and held-out likelihood vs a
one-state baseline are informative; wear accuracy has no ground-truth labels.

## Queueing scenario

The observed workbook supports arrival-interval shape, not a verified airport
resource boundary or time unit. Those assumptions and service μ are visible.
For FCFS identical parallel resources with exponential arrivals/service,
Erlang C is normalized in log space. Stability requires ρ=λ/(cμ)<1. The optimizer
finds the smallest stable resource count meeting Wq target or reports infeasible.

SimPy uses independent deterministic replicate seeds, warm-up, observation-time
queue/busy integration and post-horizon cohort draining. Empirical mode resamples
observed arrival shape; service remains assumed exponential. Confidence intervals
over replicate means measure simulation noise, not real-world model validity.
Extreme expected event counts stop with a budget message.

## CAMS GP forecasting

Reject missing/nonfinite/negative concentrations, preserve gaps and localize the
daily index to Asia/Karachi as a display convention. Native aggregation is not
verified. No target interpolation or future normalization is permitted.
The original chronological cutoff precedes all held-out dates; use <=800 recent
training values. Compare Matérn/RBF/seasonal kernels with persistence and seasonal
naive. The default seasonal structure is selected before holdout assessment.

Eight rolling origins per 1–7 day horizon use only past values; hyperparameters
are frozen from the original training period. This differs from the long
fixed-origin stress test. WhiteKernel produces noisy-observation uncertainty;
nominal coverage, width and errors are assessed without clipping negative bounds.
Bound warnings remain visible. The custom small GP uses Cholesky solves and
matches scikit-learn for fixed covariance/noise.

## Kepler GP baseline

Use PDCSAP flux/errors with quality exactly zero and finite positive values;
sort unique BKJD times and preserve dips. Convert the NASA BJD-UTC epoch to TDB,
then to BKJD. Mask known transits plus an explicit margin. Hold out two contiguous
out-of-transit time blocks before fitting/normalization; cap training at 900
time-index-selected points. Only training points normalize the target and
measurement variances. A single alpha noise term avoids WhiteKernel double count.

Predict the latent stellar baseline through transit masks and held-out gaps,
divide observed flux by it and propagate errors approximately. Gap coverage
adds measurement variance to latent uncertainty; transit residuals are not
baseline prediction errors. Compare gaps with interpolation/median, record
cadence-based complete-transit coverage and robust depth. Mask/kernel choices
can suppress signals; this is a known-planet demonstration.

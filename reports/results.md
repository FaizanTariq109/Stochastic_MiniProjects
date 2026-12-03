# Stochastic Mini Projects — measured results

Generated from local source-derived artifacts. Raw data and model binaries are not distributed in this repository. See [source terms](../docs/SOURCES.md) and [methods](../docs/METHODOLOGY.md).

## F1: whole-race holdout

Five observed 2024 timing exports: 5837 raw laps; 5161 strict-clean laps; 302 independent valid segments; 4013 model observations after causal baseline initialization. Four training races (3387 observations); entire Abu Dhabi race held out (626). Training-only cutoffs: [-0.15099999999999625, 0.43633333333333696] seconds.

| Model | Held-out log-likelihood/lap |
|---|---|
| 3-state categorical HMM | -0.869807 |
| One-state categorical baseline | -1.098491 |

Higher is better; this is sequence likelihood, not wear-state classification accuracy. Hidden states have no ground-truth labels. Held-out occupancy: [0.33706070287539935, 0.5654952076677316, 0.09744408945686901].

| seed | training_log_likelihood | iterations | converged | hit_iteration_cap | heldout_ranked_path_agreement |
|---|---|---|---|---|---|
| 4035 | -2448.035707 | 66 | True | False | 1.000000 |
| 4034 | -2448.035709 | 63 | True | False | 1.000000 |
| 4032 | -2448.035711 | 62 | True | False | 1.000000 |
| 4033 | -2448.035714 | 69 | True | False | 1.000000 |

Learned parameters, ordered by expected emission rank:

```json
{
  "pi": [
    0.30238604190535073,
    0.5921398620573959,
    0.10547409603725323
  ],
  "A": [
    [
      0.9108846038614974,
      0.0889511751349003,
      0.00016422100360216263
    ],
    [
      0.06939470179065531,
      0.8402819231408752,
      0.09032337506846946
    ],
    [
      0.0009871106183994478,
      0.03807485496783952,
      0.9609380344137611
    ]
  ],
  "B": [
    [
      0.9190005889701016,
      0.057656798043497805,
      0.023342612986400557
    ],
    [
      0.07374295631248304,
      0.7602981261816644,
      0.16595891750585257
    ],
    [
      9.945278472351182e-05,
      0.08270221145535951,
      0.9171983357599169
    ]
  ]
}
```

Pace is confounded by fuel, traffic and management. Filtering is causal after the first three valid baseline laps; full-segment Viterbi is retrospective. Gaps and tyre changes break sequences. These regimes do not measure physical tyre wear.

## Airport: an explicitly assumed queue scenario

551 observed numeric arrival intervals; mean 3.270599 native units; CV 0.926350; fitted exponential KS statistic 0.037282. No exact fitted-parameter KS p-value or independence claim. **ASSUMPTIONS:** 1 native unit = 1 second; service μ=4.0/minute/resource; default c=6; λ=18.345264/minute. The source workbook does not verify units or resource-stage definitions.

| Quantity | Value |
|---|---|
| Analytic mean Wq (minutes) | 0.079270 |
| Replicated exponential simulation mean Wq | 0.081626 |
| 95% t interval over replicate means | [0.07446229822408124, 0.08878886043609524] |
| Smallest c meeting 1-minute target | 5 |

12 replications; 120 minute warm-up and 600 minute observation window. Arrival cohorts drain after the horizon; queue/utilization time integrals stop at the horizon. Analytic agreement validates the shared exponential scenario implementation, not real airport waiting times or staffing improvements.

## Lahore: forecasts of CAMS estimates

1295 valid daily-indexed values, ['2022-08-04 00:00:00+05:00', '2026-02-18 00:00:00+05:00']. These are CAMS global model estimates via Open-Meteo, not ground sensor observations. Native daily aggregation/completeness are unspecified. Training uses the latest 800 available dates through 2025-06-04 00:00:00+05:00; 259 subsequent dates form the fixed-origin stress test.

| Method | n | MAE | RMSE | coverage95 | mean_interval_width |
|---|---|---|---|---|---|
| Matern | 259 | 34.825780 | 49.361519 | 0.857143 | 149.419990 |
| RBF | 259 | 34.884733 | 49.393867 | 0.853282 | 147.719418 |
| Seasonal | 259 | 19.940359 | 28.123087 | 0.922780 | 109.011967 |
| Persistence | 259 | 42.179665 | 61.257491 | — | — |
| Seasonal naive | 259 | 33.703925 | 45.443879 | — | — |

MAE/RMSE/interval width are in µg/m³ CAMS estimates; coverage is a fraction. Seasonal structure was chosen before assessing the holdout. The fixed-origin block is a long-range stress test; the separate rolling assessment uses 8 origins per horizon, training-only hyperparameters and only available past observations:

| Days | GP MAE | Persistence MAE | GP RMSE | Persistence RMSE | Coverage95 |
|---|---|---|---|---|---|
| 1 | 13.725861 | 16.421875 | 16.343557 | 19.346812 | 1.000000 |
| 2 | 20.106483 | 21.658854 | 23.043073 | 25.813997 | 1.000000 |
| 3 | 16.686151 | 16.867188 | 25.153220 | 24.216757 | 1.000000 |
| 4 | 8.900138 | 12.830208 | 11.664426 | 16.116398 | 1.000000 |
| 5 | 11.448607 | 16.071354 | 13.644935 | 20.449998 | 1.000000 |
| 6 | 14.229484 | 15.287500 | 14.909365 | 19.388403 | 1.000000 |
| 7 | 12.653909 | 13.483854 | 13.638281 | 17.872033 | 1.000000 |

Some RMSE comparisons are worse than persistence. Eight origins are a small evaluation; wide intervals can inflate coverage. Nominal 95% intervals are not guarantees. Negative interval bounds are retained. Kernel: `0.637**2 * Matern(length_scale=2, nu=1.5) + 0.767**2 * ExpSineSquared(length_scale=0.379, periodicity=365) * RBF(length_scale=3e+03) + WhiteKernel(noise_level=0.0133)`. Diagnostics: The optimal value found for dimension 0 of parameter k1__k1__k2__length_scale is close to the specified lower bound 2.0. Decreasing the bound and calling fit again may find a better value.; The optimal value found for dimension 0 of parameter k1__k2__k2__length_scale is close to the specified upper bound 3000.0. Increasing the bound and calling fit again may find a better value.. No health-warning or measured-sensor forecast claim.

## Kepler: known-transit detrending

Observed Kepler-17 Q5 release 25: 4,634 FITS rows; 1673 quality-zero valid rows. Default BKJD 510.0–530.0: 810 points, 697 train, 79 transit-mask and 34 out-of-transit holdout points. 6 complete transits under the recorded cadence rule.

NASA default Désert et al. 2011 solution: period 1.4857108 days; original epoch 2455185.678035 **BJD-UTC**. Astropy adds 66.183548 seconds to convert to TDB, giving 2455185.678801013 BJD-TDB / 352.678801013 BKJD after subtracting 2454833. Duration 2.2764 hours /24 = 0.09485 days.

| Method | n | MAE | RMSE | coverage95 | mean_interval_width |
|---|---|---|---|---|---|
| GP | 34 | 0.000231 | 0.000288 | 0.941176 | 0.001124 |
| Linear interpolation | 34 | 0.000325 | 0.000403 | — | — |
| Training median | 34 | 0.001818 | 0.001988 | — | — |

Flux metrics are relative flux (multiply by 10⁶ for ppm). Median detrended depth 0.01847694, or 18476.940 ppm. Kernel: `1.92**2 * Matern(length_scale=5.05, nu=1.5)`. The known ephemeris informs the mask; this is not independent discovery. Quality filtering, incomplete cadence, mask/kernel choices and approximate error propagation remain limitations. Baseline bands are latent; gap coverage adds measurement-error variance.

## Reproduction

Run `python scripts/setup_project.py` with Python 3.12, then `python -m pytest -q --with-data`. Exact release checks are in [VALIDATION.md](../docs/VALIDATION.md). Source hashes/URLs are in configs/datasets.json; full row-level local audit remains ignored.

# Stochastic Mini Projects — mathematics walkthrough

These numerical steps are computed from actual source-derived artifacts.

## Hidden Markov model

A gives state transitions; B gives symbol probabilities conditional on state; π initializes an independent segment. Forward sums all paths, normalizing each step; log likelihood is the sum of log scaling factors. Viterbi replaces the sum with a max and saves backpointers. Filtering sees past/current symbols; full-sequence Viterbi also sees the future.

Actual example: Abu Dhabi, ALB, stint 1, model laps [7, 8], symbols [np.int64(1), np.int64(1)]. c₁=0.47636038, c₂=0.62100929.

| State | alpha1 | predicted prior2 | emission2 | product | alpha2 | delta2 log | max predecessor |
|---|---|---|---|---|---|---|---|
| 0 | 0.036600 | 0.098940 | 0.057657 | 0.005705 | 0.009186 | -6.319249 | 1 |
| 1 | 0.945089 | 0.798094 | 0.760298 | 0.606789 | 0.977102 | -1.246120 | 1 |
| 2 | 0.018312 | 0.102966 | 0.082702 | 0.008516 | 0.013712 | -5.694925 | 1 |

An observation category is not a hidden state. Whole-race holdout prevents adjacent-lap leakage; training-only cutoffs and causal baseline initialization prevent future preprocessing leakage. For fixed irreducible A, stationary p solves pA=p and sum p=1; it is not the same as π or a physical tyre equilibrium.

## M/M/c queue

Birth rate λ; death rate min(n,c)μ. Detailed balance gives Pn; normalize the finite head and geometric tail. With a=λ/μ, ρ=a/c<1, Erlang C yields Pwait; Lq=Pwait·ρ/(1−ρ), Wq=Lq/λ, W=Wq+1/μ and L=λW. Zero arrivals means no queue but hypothetical service time remains; ρ≥1 means no finite steady state.

Default assumed scenario: λ=18.345264/min, μ=4.0/min, c=6; a=4.586316, ρ=0.764386, P₀=0.00817087, Pwait=0.44824832; Wq=0.07926954min. Independent reference case λ=4/hour, μ=5/hour, c=2 gives P₀=3/7 and Wq=2.285714min. Simulation replication checks numerical agreement under assumptions, not real operational validity.

## Gaussian process posterior

A kernel encodes covariance. RBF is very smooth; Matérn permits rougher functions; the seasonal component imposes periodic structure. For centered targets, Ky=K(X,X)+σn²I, m*=K*ᵀKy⁻¹y, Σ*=K**−K*ᵀKy⁻¹K*. Use Cholesky solves, not an explicit inverse. Latent uncertainty concerns the underlying function; future noisy observations add noise variance. Training normalization must also be applied to measurement variances.

Ten actual training CAMS values, standardized; time rescaled [0,5]; RBF length=1, variance=1, noise variance=.05: Ky[0,0]=1.050000, Ky[0,1]=0.859307. At grid[40]=2.537975, mean=-1.078781, latent variance=0.025817. This teaching calculation is distinct from production forecast metrics.

## Known-transit masking and detrending

Phase=((t−t₀+P/2) mod P)−P/2; mask |phase|≤wD/2 before fitting. Use BJD-TDB consistently, convert the published UTC epoch before subtracting the FITS reference. Hold out contiguous OOT blocks before normalization/fitting. Never clip away real transit dips.

At actual BKJD 522.039403908, phase=-0.010428d; relative flux=0.96862881; GP baseline=0.98952976; division gives flattened flux=0.97887790. Approximate variance=(σf/m)²+(fσm/m²)², ignoring covariance. The known ephemeris and explicit mask prevent a discovery claim.

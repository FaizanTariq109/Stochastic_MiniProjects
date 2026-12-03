"""Generate public results and numerical walkthroughs from actual local artifacts."""
import _bootstrap
import json
import numpy as np
import pandas as pd
from src.config import ROOT,PROJECT_TITLE
from src.hmm.algorithms import forward,viterbi
from src.gp.core import posterior,rbf


def table(rows):
    columns=list(dict.fromkeys(key for row in rows for key in row))
    def cell(value):
        if isinstance(value,(float,np.floating)):return f"{value:.6f}"
        return str(value).replace("|","/").replace("\n"," ")
    return "| "+" | ".join(columns)+" |\n|"+"|".join("---" for _ in columns)+"|\n"+"\n".join("| "+" | ".join(cell(row.get(key,"—")) for key in columns)+" |" for row in rows)+"\n\n"


def main():
    result={name:json.loads((ROOT/f"artifacts/{directory}/results.json").read_text()) for name,directory in [("f1","hmm"),("queue","queue"),("smog","smog"),("kepler","kepler")]}
    f,q,s,k=[result[name] for name in ["f1","queue","smog","kepler"]]
    audits=json.loads((ROOT/"reports/data_audit.json").read_text())
    text=f"# {PROJECT_TITLE} — measured results\n\nGenerated from local source-derived artifacts. Raw data and model binaries are not distributed in this repository. See [source terms](../docs/SOURCES.md) and [methods](../docs/METHODOLOGY.md).\n\n"
    text+="## F1: whole-race holdout\n\n"
    text+=f"Five observed 2024 timing exports: {f['audit']['raw_laps']} raw laps; {f['audit']['strict_clean_laps']} strict-clean laps; {f['audit']['segments']} independent valid segments; {f['audit']['model_observations']} model observations after causal baseline initialization. Four training races ({f['train_laps']} observations); entire Abu Dhabi race held out ({f['test_laps']}). Training-only cutoffs: {f['cutoffs_seconds']} seconds.\n\n"
    text+=table([{"Model":"3-state categorical HMM","Held-out log-likelihood/lap":f['heldout_log_likelihood_per_lap']},{"Model":"One-state categorical baseline","Held-out log-likelihood/lap":f['baseline_log_likelihood_per_lap']}])
    text+="Higher is better; this is sequence likelihood, not wear-state classification accuracy. Hidden states have no ground-truth labels. Held-out occupancy: "+str(f['heldout_state_occupancy'])+".\n\n"+table(f['seed_stability'])
    text+="Learned parameters, ordered by expected emission rank:\n\n```json\n"+json.dumps({key:f[key] for key in ['pi','A','B']},indent=2)+"\n```\n\n"
    text+="Pace is confounded by fuel, traffic and management. Filtering is causal after the first three valid baseline laps; full-segment Viterbi is retrospective. Gaps and tyre changes break sequences. These regimes do not measure physical tyre wear.\n\n"
    text+="## Airport: an explicitly assumed queue scenario\n\n"
    text+=f"{q['observed_intervals']} observed numeric arrival intervals; mean {q['mean_native_interval']:.6f} native units; CV {q['arrival_cv']:.6f}; fitted exponential KS statistic {q['arrival_exponential_ks_statistic']:.6f}. No exact fitted-parameter KS p-value or independence claim. **ASSUMPTIONS:** 1 native unit = 1 second; service μ={q['mu_per_minute_ASSUMED']}/minute/resource; default c={q['servers']}; λ={q['lambda_per_minute_scenario']:.6f}/minute. The source workbook does not verify units or resource-stage definitions.\n\n"
    text+=table([{"Quantity":"Analytic mean Wq (minutes)","Value":q['analytic']['Wq']},{"Quantity":"Replicated exponential simulation mean Wq","Value":q['simulation_exponential']['mean_wait']},{"Quantity":"95% t interval over replicate means","Value":q['simulation_exponential']['wait_ci95']},{"Quantity":"Smallest c meeting 1-minute target","Value":q['smallest_c_for_target']}])
    text+=f"{q['simulation_exponential']['replications']} replications; {q['simulation_exponential']['warmup']} minute warm-up and {q['simulation_exponential']['horizon']} minute observation window. Arrival cohorts drain after the horizon; queue/utilization time integrals stop at the horizon. Analytic agreement validates the shared exponential scenario implementation, not real airport waiting times or staffing improvements.\n\n"
    text+="## Lahore: forecasts of CAMS estimates\n\n"
    text+=f"{audits['smog']['retained']['rows']} valid daily-indexed values, {audits['smog']['coverage']}. These are CAMS global model estimates via Open-Meteo, not ground sensor observations. Native daily aggregation/completeness are unspecified. Training uses the latest {s['default']['training_n']} available dates through {s['default']['cutoff']}; {s['default']['holdout_n']} subsequent dates form the fixed-origin stress test.\n\n"
    rows=[{"Method":name,**r['fixed_origin_holdout']} for name,r in s['kernel_comparison'].items()]
    rows.extend({"Method":name,**s['default'][key]} for name,key in [('Persistence','persistence'),('Seasonal naive','seasonal_naive_365d')])
    text+=table(rows)
    text+="MAE/RMSE/interval width are in µg/m³ CAMS estimates; coverage is a fraction. Seasonal structure was chosen before assessing the holdout. The fixed-origin block is a long-range stress test; the separate rolling assessment uses 8 origins per horizon, training-only hyperparameters and only available past observations:\n\n"
    text+=table([{"Days":int(h),"GP MAE":r['GP']['MAE'],"Persistence MAE":r['persistence']['MAE'],"GP RMSE":r['GP']['RMSE'],"Persistence RMSE":r['persistence']['RMSE'],"Coverage95":r['GP']['coverage95']} for h,r in s['rolling_by_horizon'].items()])
    text+="Some RMSE comparisons are worse than persistence. Eight origins are a small evaluation; wide intervals can inflate coverage. Nominal 95% intervals are not guarantees. Negative interval bounds are retained. Kernel: `"+s['default']['optimized_kernel']+"`. Diagnostics: "+"; ".join(s['default']['warnings'])+". No health-warning or measured-sensor forecast claim.\n\n"
    e=k['ephemeris']
    text+="## Kepler: known-transit detrending\n\n"
    text+=f"Observed Kepler-17 Q5 release 25: 4,634 FITS rows; {audits['kepler']['retained']['rows']} quality-zero valid rows. Default BKJD {k['window_start_bkjd']}–{k['window_start_bkjd']+k['window_days']}: {k['window_points']} points, {k['training_points']} train, {k['masked_points']} transit-mask and {k['heldout_oot_points']} out-of-transit holdout points. {k['complete_transits_by_cadence_rule']} complete transits under the recorded cadence rule.\n\n"
    text+=f"NASA default Désert et al. 2011 solution: period {e['pl_orbper']} days; original epoch {e['pl_tranmid']} **BJD-UTC**. Astropy adds {e['time_scale_correction_seconds']:.6f} seconds to convert to TDB, giving {e['epoch_bjd_tdb']:.9f} BJD-TDB / {e['epoch_bkjd']:.9f} BKJD after subtracting 2454833. Duration {e['pl_trandur']} hours /24 = {e['duration_days']} days.\n\n"
    text+=table([{"Method":"GP",**k['heldout_GP']},{"Method":"Linear interpolation",**k['heldout_linear']},{"Method":"Training median",**k['heldout_median']}])
    text+=f"Flux metrics are relative flux (multiply by 10⁶ for ppm). Median detrended depth {k['transit_depth_fraction']:.8f}, or {k['transit_depth_ppm']:.3f} ppm. Kernel: `{k['optimized_kernel']}`. The known ephemeris informs the mask; this is not independent discovery. Quality filtering, incomplete cadence, mask/kernel choices and approximate error propagation remain limitations. Baseline bands are latent; gap coverage adds measurement-error variance.\n\n"
    text+="## Reproduction\n\nRun `python scripts/setup_project.py` with Python 3.12, then `python -m pytest -q --with-data`. Exact release checks are in [VALIDATION.md](../docs/VALIDATION.md). Source hashes/URLs are in configs/datasets.json; full row-level local audit remains ignored.\n"
    (ROOT/'reports/results.md').write_text(text,encoding='utf-8')

    replay=pd.read_parquet(ROOT/'artifacts/hmm/replay.parquet');g=next(iter(replay.groupby('Segment',sort=False)))[1]
    pi,a,b=map(np.array,[f['pi'],f['A'],f['B']]);o=g.Symbol.to_numpy(dtype=int)
    _,alpha,scales=forward(o,pi,a,b);_,_,delta=viterbi(o,pi,a,b)
    prior=alpha[0]@a;product=prior*b[:,o[1]]
    walk=f"# {PROJECT_TITLE} — mathematics walkthrough\n\nThese numerical steps are computed from actual source-derived artifacts.\n\n## Hidden Markov model\n\nA gives state transitions; B gives symbol probabilities conditional on state; π initializes an independent segment. Forward sums all paths, normalizing each step; log likelihood is the sum of log scaling factors. Viterbi replaces the sum with a max and saves backpointers. Filtering sees past/current symbols; full-sequence Viterbi also sees the future.\n\n"
    walk+=f"Actual example: {g.Race.iloc[0]}, {g.Driver.iloc[0]}, stint {g.Stint.iloc[0]}, model laps {list(g.LapNumber.iloc[:2])}, symbols {list(o[:2])}. c₁={scales[0]:.8f}, c₂={scales[1]:.8f}.\n\n"
    walk+=table([{"State":i,"alpha1":alpha[0,i],"predicted prior2":prior[i],"emission2":b[i,o[1]],"product":product[i],"alpha2":alpha[1,i],"delta2 log":delta[1,i],"max predecessor":int(np.argmax(delta[0]+np.log(a[:,i])))} for i in range(3)])
    walk+="An observation category is not a hidden state. Whole-race holdout prevents adjacent-lap leakage; training-only cutoffs and causal baseline initialization prevent future preprocessing leakage. For fixed irreducible A, stationary p solves pA=p and sum p=1; it is not the same as π or a physical tyre equilibrium.\n\n## M/M/c queue\n\nBirth rate λ; death rate min(n,c)μ. Detailed balance gives Pn; normalize the finite head and geometric tail. With a=λ/μ, ρ=a/c<1, Erlang C yields Pwait; Lq=Pwait·ρ/(1−ρ), Wq=Lq/λ, W=Wq+1/μ and L=λW. Zero arrivals means no queue but hypothetical service time remains; ρ≥1 means no finite steady state.\n\n"
    walk+=f"Default assumed scenario: λ={q['lambda_per_minute_scenario']:.6f}/min, μ={q['mu_per_minute_ASSUMED']}/min, c={q['servers']}; a={q['analytic']['Ls']:.6f}, ρ={q['analytic']['rho']:.6f}, P₀={q['analytic']['P0']:.8f}, Pwait={q['analytic']['Pwait']:.8f}; Wq={q['analytic']['Wq']:.8f}min. Independent reference case λ=4/hour, μ=5/hour, c=2 gives P₀=3/7 and Wq=2.285714min. Simulation replication checks numerical agreement under assumptions, not real operational validity.\n\n"
    d=pd.read_parquet(ROOT/'data/processed/smog_daily.parquet');d=d[d.date<=pd.Timestamp(s['default']['cutoff'])].tail(800)
    idx=np.linspace(0,len(d)-1,10,dtype=int);x=(d.date-d.date.min()).dt.days.to_numpy()[idx].astype(float);x=(x-x.min())/np.ptp(x)*5
    y=d.pm2_5.to_numpy()[idx];y=(y-y.mean())/y.std();grid=np.linspace(-.5,5.5,80)
    mean,cov=posterior(x,y,grid,noise_variance=.05);ky=rbf(x,x)+.05*np.eye(len(x))
    walk+="## Gaussian process posterior\n\nA kernel encodes covariance. RBF is very smooth; Matérn permits rougher functions; the seasonal component imposes periodic structure. For centered targets, Ky=K(X,X)+σn²I, m*=K*ᵀKy⁻¹y, Σ*=K**−K*ᵀKy⁻¹K*. Use Cholesky solves, not an explicit inverse. Latent uncertainty concerns the underlying function; future noisy observations add noise variance. Training normalization must also be applied to measurement variances.\n\n"
    walk+=f"Ten actual training CAMS values, standardized; time rescaled [0,5]; RBF length=1, variance=1, noise variance=.05: Ky[0,0]={ky[0,0]:.6f}, Ky[0,1]={ky[0,1]:.6f}. At grid[40]={grid[40]:.6f}, mean={mean[40]:.6f}, latent variance={cov[40,40]:.6f}. This teaching calculation is distinct from production forecast metrics.\n\n"
    d=pd.read_parquet(ROOT/'artifacts/kepler/analysis.parquet');row=d.loc[d.flattened.idxmin()]
    walk+="## Known-transit masking and detrending\n\nPhase=((t−t₀+P/2) mod P)−P/2; mask |phase|≤wD/2 before fitting. Use BJD-TDB consistently, convert the published UTC epoch before subtracting the FITS reference. Hold out contiguous OOT blocks before normalization/fitting. Never clip away real transit dips.\n\n"
    walk+=f"At actual BKJD {row.TIME:.9f}, phase={row.phase_days:.6f}d; relative flux={row.relative_flux:.8f}; GP baseline={row.baseline:.8f}; division gives flattened flux={row.flattened:.8f}. Approximate variance=(σf/m)²+(fσm/m²)², ignoring covariance. The known ephemeris and explicit mask prevent a discovery claim.\n"
    (ROOT/'reports/mathematics.md').write_text(walk,encoding='utf-8')
    print('Generated public numerical results and mathematics walkthrough from local artifacts.')


if __name__=='__main__':main()

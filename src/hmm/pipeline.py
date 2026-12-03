"""Race-held-out categorical pace-regime modelling, never physical wear labels."""
import json
import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import CategoricalHMM
from src.config import ROOT
from src.hmm.algorithms import forward, viterbi, validate

STATES=["Low pace loss","Moderate pace loss","High pace loss"]


def segments(raw: pd.DataFrame) -> tuple[pd.DataFrame,dict]:
    valid=(raw.TrackStatus.astype(str)=="1") & (raw.IsAccurate==True)
    valid &= (raw.Deleted==False) & (raw.FastF1Generated==False)
    valid &= raw.PitInTime.isna() & raw.PitOutTime.isna() & (raw.LapNumber>1)
    valid &= raw.Compound.isin(["SOFT","MEDIUM","HARD"]) & (raw.Rainfall==False)
    valid &= np.isfinite(raw.LapSeconds) & raw.TyreLife.notna() & raw.Stint.notna()
    clean=raw[valid].sort_values(["Race","Driver","Stint","LapNumber"]).copy()
    frames=[]
    count=0
    for _,stint in clean.groupby(["Race","Driver","Stint"],sort=True):
        runs=(stint.LapNumber.diff()!=1).cumsum()
        for _,run in stint.groupby(runs):
            if len(run)<6:continue
            # First 3 clean contiguous laps initialize a causal baseline; never decode them.
            baseline=float(run.LapSeconds.iloc[:3].median())
            observed=run.iloc[3:].copy()
            observed["BaselineSeconds"]=baseline
            observed["PaceLoss"]=observed.LapSeconds-baseline
            observed["Segment"]=count
            frames.append(observed)
            count+=1
    if not frames:raise ValueError("No eligible contiguous dry segments")
    data=pd.concat(frames,ignore_index=True)
    return data,{"raw_laps":len(raw),"strict_clean_laps":len(clean),
                 "excluded_quality_pit_wet_or_missing":int((~valid).sum()),
                 "segments":count,"model_observations":len(data),
                 "policy":"No additional pace outlier deletion; strict metadata filtering; minimum six contiguous valid laps, first three initialize baseline. Reset after every invalid gap/stint. Baseline laps are not observations."}


def sequence_arrays(d):
    groups=[g.Symbol.to_numpy(dtype=int) for _,g in d.groupby("Segment",sort=False)]
    return np.concatenate(groups).reshape(-1,1),[len(g) for g in groups]


def train() -> dict:
    raw=pd.read_parquet(ROOT/"data/processed/f1_laps.parquet")
    d,audit=segments(raw)
    train=d[d.Race!="Abu Dhabi"].copy()
    test=d[d.Race=="Abu Dhabi"].copy()
    cut=np.quantile(train.PaceLoss,[1/3,2/3])
    for frame in (d,train,test):frame["Symbol"]=np.digitize(frame.PaceLoss,cut).astype(int)
    x,lengths=sequence_arrays(train)
    xt,lt=sequence_arrays(test)
    models=[]
    for seed in (4032,4033,4034,4035):
        m=CategoricalHMM(n_components=3,n_features=3,n_iter=200,tol=1e-5,
                         random_state=seed,init_params="se",startprob_prior=1.05,
                         transmat_prior=1.05,emissionprob_prior=1.05)
        m.transmat_=np.full((3,3),0.04)+np.eye(3)*0.88
        m.fit(x,lengths)
        order=np.argsort(m.emissionprob_@np.arange(3))
        m.startprob_=m.startprob_[order]
        m.transmat_=m.transmat_[order][:,order]
        m.emissionprob_=m.emissionprob_[order]
        models.append((m.score(x,lengths),seed,m))
    models.sort(key=lambda v:v[0],reverse=True)
    _,seed,m=models[0]
    validate(m.startprob_,m.transmat_,m.emissionprob_)
    freq=(np.bincount(x.ravel(),minlength=3)+1)/(len(x)+3)
    ll=m.score(xt,lt)
    base=float(np.log(freq[xt.ravel()]).sum())
    decoded=[]
    for _,g in d.groupby("Segment",sort=False):
        g=g.copy();o=g.Symbol.to_numpy(dtype=int)
        _,alpha,_=forward(o,m.startprob_,m.transmat_,m.emissionprob_)
        _,path,_=viterbi(o,m.startprob_,m.transmat_,m.emissionprob_)
        g["ViterbiState"]=path
        for i in range(3):g[f"Filtered_{i}"]=alpha[:,i]
        decoded.append(g)
    decoded=pd.concat(decoded,ignore_index=True)
    winner=m.predict(xt,lt)
    stability=[]
    for score,s,model in models:
        stability.append({"seed":s,"training_log_likelihood":float(score),
                          "iterations":model.monitor_.iter,"converged":bool(model.monitor_.converged),
                          "hit_iteration_cap":model.monitor_.iter>=model.n_iter,
                          "heldout_ranked_path_agreement":float(np.mean(model.predict(xt,lt)==winner))})
    result={"audit":audit,"heldout_race":"Abu Dhabi","train_laps":len(x),"test_laps":len(xt),
            "cutoffs_seconds":cut.tolist(),"selected_seed":seed,
            "heldout_log_likelihood_per_lap":ll/len(xt),"baseline_log_likelihood_per_lap":base/len(xt),
            "heldout_state_occupancy":np.bincount(winner,minlength=3).astype(float).__truediv__(len(winner)).tolist(),
            "pi":m.startprob_.tolist(),"A":m.transmat_.tolist(),"B":m.emissionprob_.tolist(),
            "seed_stability":stability,
            "state_distributions":json.loads(decoded.groupby("ViterbiState")[["PaceLoss","TyreLife"]].agg(["mean","median","count"]).to_json()),
            "limitations":"Association with pace only. No wear ground truth or accuracy score. Fuel/traffic/management confound pace; state order reflects emission rank, recovery allowed. Filtering causal after baseline initialization; full-segment Viterbi retrospective."}
    target=ROOT/"artifacts/hmm"
    decoded.to_parquet(target/"replay.parquet",index=False)
    joblib.dump(m,target/"model.joblib")
    (target/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

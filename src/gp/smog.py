"""Chronological CAMS estimate forecasting; no monitored/health claims."""
import json
import joblib
import numpy as np
import pandas as pd
from src.config import ROOT
from src.gp.core import fit_gp,smog_kernel,metrics


def forecast(data,cutoff,kind="Seasonal",horizon=7,max_points=800):
    cutoff=pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:cutoff=cutoff.tz_localize("Asia/Karachi")
    train=data[data.date<=cutoff].tail(max_points).copy()
    test=data[data.date>cutoff].copy()
    if len(train)<60:raise ValueError("Need at least 60 training dates")
    origin=train.date.min()
    x=((train.date-origin).dt.total_seconds()/86400).to_numpy()
    gp,warnings=fit_gp(x,train.pm2_5.to_numpy(),smog_kernel(kind))
    future=pd.date_range(cutoff+pd.Timedelta(days=1),periods=horizon)
    evaluation=pd.DatetimeIndex(test.date).union(future).sort_values()
    xx=np.asarray((evaluation-origin).total_seconds()/86400)
    mean,sd=gp.predict(xx[:,None],return_std=True)
    result=pd.DataFrame({"date":evaluation,"mean":mean,"sd":sd}).merge(data,on="date",how="left")
    actual=result[result.pm2_5.notna()]
    report={"kind":kind,"training_start":str(train.date.min()),"cutoff":str(cutoff),
            "training_n":len(train),"holdout_n":len(actual),"optimized_kernel":str(gp.kernel_),
            "warnings":warnings,"interval":"Noisy-observation predictive mean ±1.96 sd (WhiteKernel), nominal 95%; not guaranteed",
            "source_label":"CAMS global model estimates, not monitored PM2.5", "negative_predictions":int((mean<0).sum())}
    if len(actual):
        report["fixed_origin_holdout"]=metrics(actual.pm2_5,actual["mean"],actual.sd)
        report["persistence"]=metrics(actual.pm2_5,np.repeat(train.pm2_5.iloc[-1],len(actual)))
        lookup=data[data.date<=cutoff].set_index("date").pm2_5
        seasonal=lookup.reindex(pd.DatetimeIndex(actual.date)-pd.Timedelta(days=365)).to_numpy()
        ok=np.isfinite(seasonal)
        if ok.any():report["seasonal_naive_365d"]=metrics(actual.pm2_5.to_numpy()[ok],seasonal[ok])
    return result,report,gp,origin


def train():
    data=pd.read_parquet(ROOT/"data/processed/smog_daily.parquet")
    split=int(len(data)*.8)
    cutoff=data.date.iloc[split-1]
    comparisons={};predictions={};models={}
    for kind in ["Matern","RBF","Seasonal"]:
        output,report,gp,origin=forecast(data,cutoff,kind)
        comparisons[kind]=report;predictions[kind]=output;models[kind]=(gp,origin)
    # Kernel selected by planned seasonal structure, not by held-out score.
    kind="Seasonal";gp,origin=models[kind]
    rolling=[]
    for end in np.linspace(split,len(data)-8,8,dtype=int):
        past=data.iloc[:end].tail(800)
        held=data.iloc[end:end+7]
        xx=((past.date-origin).dt.total_seconds()/86400).to_numpy()
        model,_=fit_gp(xx,past.pm2_5.to_numpy(),gp.kernel_,optimize=False)
        xx=((held.date-origin).dt.total_seconds()/86400).to_numpy()
        mean,sd=model.predict(xx[:,None],return_std=True)
        for i,(_,row) in enumerate(held.iterrows()):
            rolling.append({"origin":past.date.iloc[-1],"date":row.date,
                            "horizon_days":(row.date-past.date.iloc[-1]).days,"actual":row.pm2_5,
                            "mean":mean[i],"sd":sd[i],"persistence":past.pm2_5.iloc[-1]})
    rolling=pd.DataFrame(rolling)
    by_horizon={str(h):{"GP":metrics(g.actual,g["mean"],g.sd),"persistence":metrics(g.actual,g.persistence)} for h,g in rolling.groupby("horizon_days")}
    report={"default":comparisons[kind],"kernel_comparison":comparisons,"rolling_by_horizon":by_horizon,
            "rolling_design":"8 origins within holdout; only available past values added. Hyperparameters frozen from original chronological training period; no future targets imputed.",
            "limitations":"CAMS estimates only. Fixed-origin 20% block is a long-range stress test, distinct from rolling 1–7 day evaluation. Negative means/interval bounds not clipped. Nominal uncertainty may be miscalibrated; no health alerts."}
    predictions[kind].to_parquet(ROOT/"artifacts/smog/forecast.parquet",index=False)
    rolling.to_parquet(ROOT/"artifacts/smog/rolling.parquet",index=False)
    joblib.dump({"model":gp,"origin":origin},ROOT/"artifacts/smog/model.joblib")
    (ROOT/"artifacts/smog/results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

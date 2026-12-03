"""Ephemeris-informed GP baseline; block-held-out out-of-transit validation."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,RBF
from src.config import ROOT
from src.gp.core import fit_gp,metrics


def phase(time,period,epoch):
    if period<=0:raise ValueError("Period must be positive")
    return (np.asarray(time)-epoch+period/2)%period-period/2


def transit_mask(time,ephemeris,width=1.5):
    if width<1:raise ValueError("Mask width must cover the known duration")
    return np.abs(phase(time,ephemeris["pl_orbper"],ephemeris["epoch_bkjd"]))<=ephemeris["duration_days"]*width/2


def analyze(data,ephemeris,start=510.,duration=20.,kind="Matern",mask_width=1.5,max_points=900):
    d=data[(data.TIME>=start)&(data.TIME<=start+duration)].copy()
    if len(d)<100:raise ValueError("Window has fewer than 100 quality-zero points; select a denser window")
    t=d.TIME.to_numpy()
    mask=transit_mask(t,ephemeris,mask_width)
    # Held-out blocks chosen by time, before inspecting target flux.
    block=np.zeros(len(d),dtype=bool)
    for fraction in (.3,.7):
        center=start+duration*fraction
        block|=(t>=center-.25)&(t<=center+.25)
    held=block & ~mask
    train=~mask & ~held
    if train.sum()<60 or held.sum()<5:raise ValueError("Insufficient training or held-out out-of-transit points")
    # Deterministic thinning is based only on time index, never on flux.
    idx=np.flatnonzero(train)
    if len(idx)>max_points:
        idx=idx[np.linspace(0,len(idx)-1,max_points,dtype=int)]
    normalization=float(np.median(d.PDCSAP_FLUX.to_numpy()[idx]))
    y=d.PDCSAP_FLUX.to_numpy()/normalization
    err=d.PDCSAP_FLUX_ERR.to_numpy()/normalization
    target_scale=max(float(np.std(y[idx])),1e-10)
    lower=max(ephemeris["duration_days"]*3,.3)
    local=RBF(2.,(lower,10.)) if kind=="RBF" else Matern(2.,(lower,10.),nu=1.5)
    kernel=ConstantKernel(1.,(.01,100.))*local
    # sklearn normalizes y; scale alpha into that same standardized target system.
    gp,warnings=fit_gp(t[idx]-start,y[idx],kernel,alpha=(err[idx]/target_scale)**2+1e-8)
    mean,latent_sd=gp.predict((t-start)[:,None],return_std=True)
    observation_sd=np.sqrt(latent_sd**2+err**2)
    if np.any(mean<=0):raise ValueError("Nonpositive GP baseline cannot divide flux safely")
    flat=y/mean
    flaterr=np.sqrt((err/mean)**2+(y*latent_sd/mean**2)**2)
    intr=np.abs(phase(t,ephemeris["pl_orbper"],ephemeris["epoch_bkjd"]))<=ephemeris["duration_days"]/2
    if intr.sum()<3:raise ValueError("Too few known in-transit samples in this window")
    depth=float(np.median(flat[~mask])-np.median(flat[intr]))
    cycles=np.round((t[intr]-ephemeris["epoch_bkjd"])/ephemeris["pl_orbper"]).astype(int)
    cadence=float(np.median(np.diff(t)))
    complete=[]
    for cycle in np.unique(cycles):
        center=ephemeris["epoch_bkjd"]+cycle*ephemeris["pl_orbper"]
        sample=t[intr][cycles==cycle]
        if len(sample)>=4 and sample[0]<=center-ephemeris["duration_days"]/2+1.2*cadence and sample[-1]>=center+ephemeris["duration_days"]/2-1.2*cadence and np.diff(sample).max()<=1.5*cadence:
            complete.append(int(cycle))
    linear=np.interp(t[held],t[idx],y[idx])
    result={"window_start_bkjd":start,"window_days":duration,"kind":kind,"mask_width":mask_width,
            "window_points":len(d),"training_points":len(idx),"masked_points":int(mask.sum()),
            "heldout_oot_points":int(held.sum()),"transit_sample_cycles":int(len(np.unique(cycles))),
            "complete_transits_by_cadence_rule":len(complete),"complete_cycle_ids":complete,
            "complete_rule":"At least 4 in-duration samples, both duration edges reached within 1.2 median cadences, no within-transit gap >1.5 cadences",
            "in_transit_samples":int(intr.sum()),"normalizer_training_median":normalization,
            "optimized_kernel":str(gp.kernel_),"warnings":warnings,"ephemeris":ephemeris,
            "heldout_GP":metrics(y[held],mean[held],observation_sd[held]),
            "heldout_linear":metrics(y[held],linear),
            "heldout_median":metrics(y[held],np.repeat(np.median(y[idx]),held.sum())),
            "transit_depth_fraction":depth,"transit_depth_ppm":depth*1e6,
            "uncertainty":"Baseline bands latent; gap coverage adds known flux-error variance. Division error propagation neglects covariance between source flux and fitted baseline.",
            "limitations":"Known ephemeris informs transit mask; this is not discovery. Quality-zero mask conservative. Some transits may be incomplete across missing cadence; cycle count is sampled cycles, not complete transits. Mask/kernel can suppress astrophysical signals. Held-out OOT points remain excluded from the displayed fitted baseline."}
    d["relative_flux"]=y;d["relative_error"]=err;d["baseline"]=mean;d["baseline_sd"]=latent_sd
    d["flattened"]=flat;d["flattened_error"]=flaterr;d["phase_days"]=phase(t,ephemeris["pl_orbper"],ephemeris["epoch_bkjd"])
    d["transit_mask"]=mask;d["heldout_oot"]=held;d["training"]=False
    d.iloc[idx,d.columns.get_loc("training")]=True
    return d,result,gp


def train():
    data=pd.read_parquet(ROOT/"data/processed/kepler.parquet")
    e=json.loads((ROOT/"data/processed/ephemeris.json").read_text())
    d,result,gp=analyze(data,e)
    d.to_parquet(ROOT/"artifacts/kepler/analysis.parquet",index=False)
    joblib.dump(gp,ROOT/"artifacts/kepler/model.joblib")
    (ROOT/"artifacts/kepler/results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

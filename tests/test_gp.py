import numpy as np
import pandas as pd
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,ConstantKernel
from src.gp.core import posterior,metrics
from src.gp.smog import forecast


def test_synthetic_test_only_gp_matches_sklearn():
    x=np.linspace(0,4,8);y=np.sin(x);test=np.linspace(-1,5,15)
    mean,cov=posterior(x,y,test,length_scale=1.3,variance=1.7,noise_variance=.04)
    gp=GaussianProcessRegressor(kernel=ConstantKernel(1.7,"fixed")*RBF(1.3,"fixed"),alpha=.04,optimizer=None)
    gp.fit(x[:,None],y)
    lm,lc=gp.predict(test[:,None],return_cov=True)
    assert np.allclose(mean,lm) and np.allclose(cov,lc)
    assert np.allclose(cov,cov.T) and np.linalg.eigvalsh(cov).min()>-1e-10
    assert (cov.diagonal()>=-1e-10).all()


def test_synthetic_test_only_cutoff_prevents_target_leakage():
    dates=pd.date_range("2022-01-01",periods=90,tz="Asia/Karachi")
    d=pd.DataFrame({"date":dates,"pm2_5":np.sin(np.arange(90)/10)+10})
    p,r,_,_=forecast(d,dates[69],"Matern",max_points=60)
    altered=d.copy();altered.loc[70:,"pm2_5"]+=1000
    q,s,_,_=forecast(altered,dates[69],"Matern",max_points=60)
    assert np.allclose(p["mean"],q["mean"]) and np.allclose(p.sd,q.sd)
    assert r["training_n"]==60 and r["holdout_n"]==20
    assert r["cutoff"]<str(dates[70])


def test_metrics_actual_values():
    r=metrics([1,2],[2,4],[1,1])
    assert r["MAE"]==1.5 and r["RMSE"]==pytest.approx(np.sqrt(2.5))
    assert r["coverage95"]==.5

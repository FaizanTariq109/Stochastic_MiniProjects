"""Cholesky teaching posterior, shared GP fitting and honest interval metrics."""
import warnings
import numpy as np
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,RBF,WhiteKernel,ExpSineSquared
from threadpoolctl import threadpool_limits


def rbf(x,y,length_scale=1.,variance=1.):
    if length_scale<=0 or variance<=0:raise ValueError("Kernel scale and variance must be positive")
    x=np.asarray(x).reshape(-1,1);y=np.asarray(y).reshape(-1,1)
    return variance*np.exp(-.5*((x-y.T)/length_scale)**2)


def posterior(x,y,xstar,length_scale=1.,variance=1.,noise_variance=.01):
    """Zero-mean latent GP. noise_variance is variance, not standard deviation."""
    x,y,xstar=map(np.asarray,(x,y,xstar))
    if len(x)!=len(y) or noise_variance<0:raise ValueError("Incompatible data or negative noise")
    k=rbf(x,x,length_scale,variance)+noise_variance*np.eye(len(x))
    l=np.linalg.cholesky(k)
    cross=rbf(x,xstar,length_scale,variance)
    alpha=cho_solve((l,True),y)
    v=solve_triangular(l,cross,lower=True)
    mean=cross.T@alpha
    covariance=rbf(xstar,xstar,length_scale,variance)-v.T@v
    return mean,(covariance+covariance.T)/2


def metrics(actual,mean,sd=None):
    actual,mean=np.asarray(actual),np.asarray(mean)
    result={"n":len(actual),"MAE":float(np.mean(np.abs(actual-mean))),
            "RMSE":float(np.sqrt(np.mean((actual-mean)**2)))}
    if sd is not None:
        result.update(coverage95=float(np.mean(np.abs(actual-mean)<=1.96*np.asarray(sd))),
                      mean_interval_width=float(np.mean(3.92*np.asarray(sd))))
    return result


def bounded_optimizer(objective,initial,bounds):
    result=minimize(objective,initial,jac=True,bounds=bounds,method="L-BFGS-B",options={"maxiter":40,"ftol":1e-7})
    if not result.success:
        warnings.warn(f"Bounded GP optimizer: {result.message}; inspect validation before interpretation",RuntimeWarning)
    return result.x,result.fun


def smog_kernel(kind):
    local=RBF(20.,(2.,180.)) if kind=="RBF" else Matern(20.,(2.,180.),nu=1.5)
    k=ConstantKernel(1.,(.05,10.))*local
    if kind=="Seasonal":
        k+=ConstantKernel(.5,(.01,10.))*ExpSineSquared(1.,365.25,length_scale_bounds=(.2,5.),periodicity_bounds="fixed")*RBF(800.,(180.,3000.))
    return k+WhiteKernel(.1,(.001,3.))


def fit_gp(x,y,kernel,alpha=1e-6,optimize=True):
    gp=GaussianProcessRegressor(kernel=kernel,alpha=alpha,normalize_y=True,
                               optimizer=bounded_optimizer if optimize else None,
                               n_restarts_optimizer=0,random_state=4032)
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp.fit(np.asarray(x).reshape(-1,1),y)
    return gp,[str(w.message) for w in caught]

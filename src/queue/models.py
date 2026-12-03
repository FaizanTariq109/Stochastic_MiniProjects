"""M/M/c Erlang C in consistent rate/time units, robust in log space."""
import math
import numpy as np
from scipy.special import gammaln,logsumexp


def mmc(arrival: float, service: float, servers: int) -> dict:
    if not math.isfinite(arrival) or arrival<0 or not math.isfinite(service) or service<=0:
        raise ValueError("Arrival must be finite >=0; service finite >0")
    if isinstance(servers,bool) or not isinstance(servers,(int,np.integer)) or servers<1:
        raise ValueError("Servers must be a positive integer")
    a=arrival/service;rho=a/servers
    if rho>=1:return {"stable":False,"rho":rho,"Wq":None,"W":None,"Lq":None,"L":None,"P0":None,"Pwait":None,"Ws":1/service,"Ls":a}
    if arrival==0:return {"stable":True,"rho":0.,"P0":1.,"Pwait":0.,"Lq":0.,"Wq":0.,"Ws":1/service,"W":1/service,"Ls":0.,"L":0.}
    n=np.arange(servers)
    terms=n*np.log(a)-gammaln(n+1)
    tail=servers*np.log(a)-gammaln(servers+1)-np.log1p(-rho)
    log_normalizer=logsumexp(np.r_[terms,tail])
    p0=float(np.exp(-log_normalizer));pw=float(np.exp(tail-log_normalizer))
    lq=pw*rho/(1-rho);wq=lq/arrival
    return {"stable":True,"rho":rho,"P0":p0,"Pwait":pw,"Lq":lq,"Wq":wq,"Ws":1/service,"W":wq+1/service,"Ls":a,"L":lq+a}


def state_probabilities(arrival,service,servers,maximum=30):
    result=mmc(arrival,service,servers)
    if not result["stable"]:raise ValueError("No stationary distribution when rho >=1")
    if arrival==0:return np.r_[1.,np.zeros(maximum)]
    a=arrival/service
    # Normalize with the full infinite tail, never the truncated display sum.
    logp0=-logsumexp(np.r_[np.arange(servers)*np.log(a)-gammaln(np.arange(servers)+1),
                            servers*np.log(a)-gammaln(servers+1)-np.log1p(-result["rho"])])
    return np.array([np.exp(logp0+n*np.log(a)-gammaln(n+1)) if n<servers else
                     np.exp(logp0+n*np.log(a)-gammaln(servers+1)-(n-servers)*np.log(servers)) for n in range(maximum+1)])


def optimize(arrival,service,target,max_servers=10):
    if not math.isfinite(target) or target<0:raise ValueError("Target must be finite and nonnegative")
    for c in range(1,max_servers+1):
        r=mmc(arrival,service,c)
        if r["stable"] and r["Wq"]<=target:return c
    return None

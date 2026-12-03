"""Discrete HMM teaching algorithms: scaled Forward and log-space Viterbi."""
import numpy as np


def validate(pi, transition, emission):
    pi,a,b = (np.asarray(v,dtype=float) for v in (pi,transition,emission))
    n=len(pi)
    if pi.shape!=(n,) or a.shape!=(n,n) or b.ndim!=2 or b.shape[0]!=n:
        raise ValueError("Incompatible HMM dimensions")
    if any((~np.isfinite(v)).any() or (v<0).any() for v in (pi,a,b)):
        raise ValueError("Probabilities must be finite and nonnegative")
    if not (np.isclose(pi.sum(),1) and np.allclose(a.sum(axis=1),1) and np.allclose(b.sum(axis=1),1)):
        raise ValueError("pi and all A/B rows must sum to one")
    return pi,a,b


def _observations(obs,b):
    o=np.asarray(obs)
    if o.ndim!=1 or len(o)==0 or not np.issubdtype(o.dtype,np.integer) or np.any((o<0)|(o>=b.shape[1])):
        raise ValueError("Need a nonempty sequence of valid integer symbols")
    return o


def forward(obs,pi,transition,emission):
    """Return log P(observations), causal filtered probabilities, scaling factors."""
    pi,a,b=validate(pi,transition,emission)
    o=_observations(obs,b)
    alpha=np.zeros((len(o),len(pi)))
    scales=np.zeros(len(o))
    for t,symbol in enumerate(o):
        # Before normalization this is the discrete HMM forward recurrence.
        alpha[t]=(pi if t==0 else alpha[t-1]@a)*b[:,symbol]
        scales[t]=alpha[t].sum()
        if scales[t]<=0:
            raise ValueError("Observation sequence has zero likelihood")
        alpha[t]/=scales[t]
    return float(np.log(scales).sum()),alpha,scales


def viterbi(obs,pi,transition,emission):
    """Return max joint log probability, retrospective path and delta table."""
    pi,a,b=validate(pi,transition,emission)
    o=_observations(obs,b)
    with np.errstate(divide="ignore"):
        lp,la,lb=np.log(pi),np.log(a),np.log(b)
    delta=np.full((len(o),len(pi)),-np.inf)
    back=np.zeros((len(o),len(pi)),dtype=int)
    delta[0]=lp+lb[:,o[0]]
    for t in range(1,len(o)):
        candidates=delta[t-1,:,None]+la
        back[t]=candidates.argmax(axis=0)
        delta[t]=candidates.max(axis=0)+lb[:,o[t]]
    path=np.empty(len(o),dtype=int)
    path[-1]=delta[-1].argmax()
    if not np.isfinite(delta[-1,path[-1]]):
        raise ValueError("Observation sequence has zero likelihood")
    for t in range(len(o)-2,-1,-1):path[t]=back[t+1,path[t+1]]
    return float(delta[-1,path[-1]]),path,delta

"""Tiny fixtures are synthetic TEST ONLY, never production data."""
import itertools
import numpy as np
import pytest
from hmmlearn.hmm import CategoricalHMM
from src.hmm.algorithms import forward,viterbi
from src.hmm.pipeline import segments
from src.config import ROOT
import pandas as pd


def test_forward_viterbi_exhaustive_and_library():
    pi=np.array([.6,.4]);a=np.array([[.8,.2],[.3,.7]]);b=np.array([[.7,.3],[.2,.8]])
    obs=np.array([0,1,1,0])
    joints=[]
    for path in itertools.product(range(2),repeat=len(obs)):
        p=pi[path[0]]*b[path[0],obs[0]]
        for t in range(1,len(obs)):p*=a[path[t-1],path[t]]*b[path[t],obs[t]]
        joints.append((p,path))
    ll,alpha,_=forward(obs,pi,a,b)
    score,path,_=viterbi(obs,pi,a,b)
    assert ll==pytest.approx(np.log(sum(p for p,_ in joints)))
    assert score==pytest.approx(np.log(max(joints)[0]))
    assert tuple(path)==max(joints)[1]
    model=CategoricalHMM(n_components=2,n_features=2,init_params="")
    model.startprob_,model.transmat_,model.emissionprob_=pi,a,b
    assert ll==pytest.approx(model.score(obs[:,None]))
    lib_score,lib_path=model.decode(obs[:,None],algorithm="viterbi")
    assert score==pytest.approx(lib_score) and np.array_equal(path,lib_path)
    assert np.allclose(alpha.sum(axis=1),1)
    assert np.allclose(forward(obs[:2],pi,a,b)[1],alpha[:2])
    assert np.isfinite(forward(np.tile(obs,3000),pi,a,b)[0])


def test_invalid_hmm_and_zero_likelihood():
    with pytest.raises(ValueError):forward([0],[1],[[.5]],[[1]])
    with pytest.raises(ValueError):forward(np.array([1]),[1],[[1]],[[1,0]])


@pytest.mark.data
def test_real_segments_never_cross_gaps_or_races():
    data,_=segments(pd.read_parquet(ROOT/"data/processed/f1_laps.parquet"))
    for _,g in data.groupby("Segment"):
        assert g.Race.nunique()==g.Driver.nunique()==g.Stint.nunique()==1
        assert (g.LapNumber.diff().dropna()==1).all()
    training=data[data.Race!="Abu Dhabi"]
    assert "Abu Dhabi" not in training.Race.unique()

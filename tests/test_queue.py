import numpy as np
import pytest
from src.queue.models import mmc,optimize,state_probabilities
from src.queue.simulation import simulate,replicate


def test_class_example_and_mm1_little():
    r=mmc(4/60,5/60,2)
    assert r["rho"]==pytest.approx(.4)
    assert r["P0"]==pytest.approx(3/7)
    assert r["Wq"]==pytest.approx(2.285714285714)
    r=mmc(4,5,1)
    assert r["Lq"]==pytest.approx(.8**2/.2)
    assert r["Wq"]==pytest.approx(.8/(5-4))
    assert r["L"]==pytest.approx(4*r["W"])
    assert r["Lq"]==pytest.approx(4*r["Wq"])
    assert state_probabilities(4,5,2,200).sum()==pytest.approx(1)
    assert np.isfinite(mmc(9900,10,1000)["Wq"])


def test_edge_cases_and_optimizer():
    assert not mmc(5,5,1)["stable"]
    r=mmc(0,5,1);assert r["Wq"]==0 and r["W"]==.2
    assert optimize(4,5,.1)==2
    assert optimize(1000,1,.01) is None
    for args in [(-1,2,1),(1,0,1),(1,2,0),(1,2,1.2),(np.nan,1,1)]:
        with pytest.raises(ValueError):mmc(*args)


def test_simulation_reproducibility_draining_and_analytic_agreement():
    first=simulate(4,5,2,horizon=30,warmup=5)
    again=simulate(4,5,2,horizon=30,warmup=5)
    assert first["customers"].equals(again["customers"])
    d=first["customers"]
    assert np.allclose(d.system,d.wait+d.service) and (d.wait>=0).all()
    assert d.arrival.max()<30 and d.end.notna().all()
    assert 0<=first["utilization"]<=1
    r=replicate(4,5,2,replications=8,horizon=3000,warmup=200)
    analytic=mmc(4,5,2)
    assert abs(r["mean_wait"]-analytic["Wq"])<.006
    assert abs(r["Lq_time_average"]-analytic["Lq"])<.025
    assert abs(r["utilization"]-.4)<.02
    assert simulate(0,5,2)["mean_wait"]==0
    assert simulate(8,2,1,horizon=5,warmup=0)["unfinished_at_horizon_all_arrivals"]>0
    with pytest.raises(ValueError,match="budget"):
        replicate(1000,5,2,replications=20,horizon=600,warmup=60)

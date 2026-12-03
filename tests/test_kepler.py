import json
import numpy as np
import pandas as pd
import pytest
from src.config import ROOT
from src.gp.kepler import phase,transit_mask,analyze


def test_synthetic_test_only_phase_units_and_transit_mask():
    e={"pl_orbper":2.,"epoch_bkjd":5.,"duration_days":.1}
    t=np.array([5,5.02,5.2,7,9.02])
    assert np.allclose(phase(t,2,5),[0,.02,.2,0,.02])
    assert np.array_equal(transit_mask(t,e),[True,True,False,True,True])
    with pytest.raises(ValueError):phase(t,0,5)


@pytest.mark.data
def test_real_kepler_holdout_and_transit_exclusion_no_leakage():
    d=pd.read_parquet(ROOT/"data/processed/kepler.parquet")
    e=json.loads((ROOT/"data/processed/ephemeris.json").read_text())
    first,r,_=analyze(d,e)
    assert not (first.training & first.transit_mask).any()
    assert not (first.training & first.heldout_oot).any()
    assert r["training_points"]<=900 and r["transit_sample_cycles"]>=3
    changed=d.copy()
    holdtimes=first[first.heldout_oot].TIME
    changed.loc[changed.TIME.isin(holdtimes),"PDCSAP_FLUX"]*=1.2
    second,_,_=analyze(changed,e)
    assert np.allclose(first.baseline,second.baseline)
    assert np.allclose(first.baseline_sd,second.baseline_sd)
    assert r["ephemeris"]["epoch_bkjd"]==pytest.approx(r["ephemeris"]["epoch_bjd_tdb"]-2454833)

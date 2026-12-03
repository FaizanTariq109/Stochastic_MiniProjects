"""Integration checks on actual data, fitted models, reports and held-out records."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from src.config import ROOT
from src.hmm.algorithms import forward,viterbi,validate
from src.hmm.pipeline import segments


def test_real_hmm_library_and_training_only_thresholds():
    r=json.loads((ROOT/"artifacts/hmm/results.json").read_text())
    m=joblib.load(ROOT/"artifacts/hmm/model.joblib")
    validate(r["pi"],r["A"],r["B"])
    d=pd.read_parquet(ROOT/"artifacts/hmm/replay.parquet")
    train=d[d.Race!="Abu Dhabi"]
    assert np.allclose(np.quantile(train.PaceLoss,[1/3,2/3]),r["cutoffs_seconds"])
    assert len(d[d.Race=="Abu Dhabi"])==r["test_laps"]
    for _,g in d[d.Race=="Abu Dhabi"].groupby("Segment"):
        o=g.Symbol.to_numpy(dtype=int)
        ll,alpha,_=forward(o,m.startprob_,m.transmat_,m.emissionprob_)
        assert ll==pytest.approx(m.score(o[:,None]))
        score,path,_=viterbi(o,m.startprob_,m.transmat_,m.emissionprob_)
        libscore,libpath=m.decode(o[:,None],algorithm="viterbi")
        assert score==pytest.approx(libscore) and np.array_equal(path,libpath)
        assert np.allclose(alpha,g[[f"Filtered_{i}" for i in range(3)]])


def test_real_smog_origins_and_kepler_correct_time_scale():
    rolling=pd.read_parquet(ROOT/"artifacts/smog/rolling.parquet")
    assert (rolling.date>rolling.origin).all()
    assert set(rolling.horizon_days)==set(range(1,8))
    assert np.isfinite(rolling[["actual","mean","sd"]]).all().all()
    e=json.loads((ROOT/"data/processed/ephemeris.json").read_text())
    assert e["pl_tsystemref"]=="BJD-UTC"
    assert e["epoch_bjd_tdb"]>e["pl_tranmid"]
    k=json.loads((ROOT/"artifacts/kepler/results.json").read_text())
    assert k["ephemeris"]==e and k["complete_transits_by_cadence_rule"]>=3
    a=pd.read_parquet(ROOT/"artifacts/kepler/analysis.parquet")
    assert (a[a.training].SAP_QUALITY==0).all()


def test_generated_reports_have_actual_results():
    for filename in ["reports/data_audit.md","reports/results.md","reports/mathematics.md"]:
        text=(ROOT/filename).read_text(encoding="utf-8")
        assert "TODO" not in text and "TBD" not in text
    text=(ROOT/"reports/results.md").read_text(encoding="utf-8")
    assert "BJD-UTC" in text and "CAMS" in text and "ASSUMPTIONS" in text

pytestmark = pytest.mark.data

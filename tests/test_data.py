"""Real local artifacts plus explicitly synthetic schema/security fixtures."""
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
from src.config import ROOT
from src.data.acquire import sha256, safe_extract
from src.data.prepare import require_columns


@pytest.mark.data
def test_manifest_checksums_and_four_local_datasets():
    entries=json.loads((ROOT/"configs/datasets.json").read_text())["datasets"]
    assert {e["module"] for e in entries}=={"f1","airport","smog","kepler"}
    for e in entries:
        assert sha256(ROOT/e["raw_path"])==e["sha256"]
        assert (ROOT/e["output_paths"][0]).is_file()


@pytest.mark.data
def test_prepared_data_units_chronology_and_masks():
    f=pd.read_parquet(ROOT/"data/processed/f1_laps.parquet")
    assert f.Race.nunique()==5 and f.Driver.nunique()>=20
    s=pd.read_parquet(ROOT/"data/processed/smog_daily.parquet")
    assert s.date.is_monotonic_increasing and not s.date.duplicated().any()
    assert str(s.date.dt.tz)=="Asia/Karachi" and (s.pm2_5>=0).all()
    k=pd.read_parquet(ROOT/"data/processed/kepler.parquet")
    assert (k.SAP_QUALITY==0).all() and k.TIME.is_monotonic_increasing
    e=json.loads((ROOT/"data/processed/ephemeris.json").read_text())
    assert e["epoch_bkjd"]==pytest.approx(e["epoch_bjd_tdb"]-2454833)
    assert 60<e["time_scale_correction_seconds"]<70
    assert e["duration_days"]==pytest.approx(e["pl_trandur"]/24)


def test_synthetic_test_only_missing_schema_and_zip_traversal(tmp_path):
    with pytest.raises(ValueError,match="Missing required"):
        require_columns(pd.DataFrame({"TEST_ONLY":[1]}),["date"])
    p=tmp_path/"test_only.zip"
    with zipfile.ZipFile(p,"w") as z:z.writestr("../escape.txt","TEST ONLY")
    with pytest.raises(ValueError,match="Unsafe"):
        safe_extract(p,tmp_path/"safe")

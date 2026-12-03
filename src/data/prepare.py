"""Offline, schema-checked transformations with machine-readable audits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from src.config import ROOT
from src.data.acquire import sha256

OUT = ROOT / "data/processed"


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def describe(d: pd.DataFrame) -> dict:
    return {"rows":len(d), "columns":{c:str(t) for c,t in d.dtypes.items()},
            "missing":{c:int(n) for c,n in d.isna().sum().items()},
            "duplicate_rows":int(d.duplicated().sum()),
            "sample_actual_rows":json.loads(d.head(3).to_json(orient="records",date_format="iso"))}


def prepare_f1() -> dict:
    frames = []
    mapping = {"time":"LapSeconds","lap":"LapNumber","compound":"Compound","stint":"Stint",
               "life":"TyreLife","status":"TrackStatus","drv":"Driver","team":"Team",
               "pin":"PitInTime","pout":"PitOutTime","del":"Deleted","ff1G":"FastF1Generated",
               "iacc":"IsAccurate","wR":"Rainfall"}
    audit = {}
    for p in sorted((ROOT/"data/raw/f1").glob("*_session_laptimes.json")):
        raw = pd.DataFrame(json.loads(p.read_text()))
        require_columns(raw, list(mapping))
        d = raw[list(mapping)].rename(columns=mapping)
        d = d.mask(d.eq("None")).infer_objects(copy=False)
        d["Race"] = p.name.split("_session")[0]
        d["Season"] = 2024
        d["TrackStatus"] = d.TrackStatus.astype(str)
        audit[d.Race.iloc[0]] = describe(d)
        frames.append(d)
    if len(frames) != 5:
        raise FileNotFoundError("Need five race JSON files. Run scripts/fetch_data.py --module f1")
    d = pd.concat(frames,ignore_index=True)
    d.to_parquet(OUT/"f1_laps.parquet",index=False)
    return {"source_type":"observed", "raw":describe(d), "races":audit,
            "units":{"LapSeconds":"seconds","TyreLife":"laps","LapNumber":"lap index"},
            "coverage":"2024 Bahrain, Spanish, Hungarian, Italian, Abu Dhabi races",
            "cleaning":"Schema mapping only at P1; P2 applies strict lap/segment filtering. No imputed timing.",
            "limitations":"Archive export verified against LapTimes.py. Formula 1 rights retained. Physical tyre wear/fuel/intent unobserved.",
            "output":"data/processed/f1_laps.parquet"}


def prepare_airport() -> dict:
    p = ROOT/"data/raw/airport/Collected real data from Shenyang Taoxian International Airport.xlsx"
    x = pd.ExcelFile(p)
    audit, rows = {}, []
    for s in x.sheet_names:
        # Workbook stores numeric values without a header; first numeric row is data.
        d = pd.read_excel(x,s,header=None)
        audit[s] = describe(d.rename(columns={c:f"column_{c}" for c in d.columns}))
        values = pd.to_numeric(d.iloc[:,0], errors="coerce")
        for value in values[values.notna() & (values>0)]:
            rows.append({"series":s, "value_native":float(value)})
    d = pd.DataFrame(rows)
    d.to_parquet(OUT/"airport_samples.parquet",index=False)
    return {"source_type":"observed", "sheets":audit,"retained":describe(d),
            "units":"Workbook omits units and session/stage definitions. Values retained in native units.",
            "cleaning":"No header consumed: first row numeric. Retain finite positive first-column values per sheet; no joining unrelated sheets.",
            "mapping":"arrival time interval supplies observed interval SHAPE only. UI explicitly assumes seconds per native unit. Service rate is a scenario assumption; labelled service samples are NOT used as resource occupancy without verified stage documentation.",
            "limitations":"No clocks, lane/session IDs, censoring records or matched observed waits. Scenario mode only; cannot validate real waiting-time predictions. Simulation workbook excluded.",
            "output":"data/processed/airport_samples.parquet"}


def prepare_smog() -> dict:
    raw = pd.read_csv(ROOT/"data/raw/smog/unpacked/air_quality_historical.csv")
    require_columns(raw,["date","pm2_5"])
    d = raw[["date","pm2_5"]].copy()
    d["date"] = pd.to_datetime(d.date,errors="raise").dt.tz_localize("Asia/Karachi")
    d = d[d.pm2_5.notna() & np.isfinite(d.pm2_5) & (d.pm2_5>=0)]
    if d.date.duplicated().any():
        raise ValueError("Duplicate smog dates require explicit source review")
    d = d.sort_values("date")
    d.to_parquet(OUT/"smog_daily.parquet",index=False)
    return {"source_type":"modelled", "label":"CAMS global estimates via Open-Meteo; NOT ground measurements",
            "raw":describe(raw),"retained":describe(d),"excluded":len(raw)-len(d),
            "coverage":[str(d.date.min()),str(d.date.max())],
            "units":"PM2.5 µg/m³; source dictionary concentration units; Asia/Karachi date index",
            "missing_days":int(len(pd.date_range(d.date.min(),d.date.max()))-len(d)),
            "cleaning":"Drop missing/nonfinite/negative concentration; no imputation. Native daily-indexed values; source does not specify aggregation/hour completeness. No claim of verified daily sensor mean.",
            "limitations":"Approved fallback after OpenAQ 401; EPA historical station endpoint unavailable and measured backup Count column is AQI with no verified concentration conversion. CAMS forecasts assess CAMS values only.",
            "output":"data/processed/smog_daily.parquet"}


def prepare_kepler() -> dict:
    p = ROOT/"data/raw/kepler/kplr010619192-2010174085026_llc.fits"
    with fits.open(p) as hdus:
        h,d = hdus[0].header, hdus[1].data
        raw = pd.DataFrame({c:np.asarray(d[c],dtype=float) for c in ["TIME","PDCSAP_FLUX","PDCSAP_FLUX_ERR","SAP_QUALITY"]})
        details = {"quarter":h["QUARTER"],"data_release":h["DATA_REL"],
                   "bjdref":hdus[1].header["BJDREFI"]+hdus[1].header["BJDREFF"],
                   "time_system":hdus[1].header["TIMESYS"]}
    valid = np.isfinite(raw).all(axis=1) & (raw.SAP_QUALITY==0) & (raw.PDCSAP_FLUX>0) & (raw.PDCSAP_FLUX_ERR>0)
    clean = raw[valid].sort_values("TIME").drop_duplicates("TIME").copy()
    normalizer = float(clean.PDCSAP_FLUX.median())
    clean["flux"] = clean.PDCSAP_FLUX/normalizer
    clean["flux_error"] = clean.PDCSAP_FLUX_ERR/normalizer
    clean.to_parquet(OUT/"kepler.parquet",index=False)
    from astropy.time import Time
    from astropy.utils import iers
    iers.conf.auto_download=False
    e = json.loads((p.parent/"time_reference.json").read_text())[0]
    original=json.loads((p.parent/"ephemeris.json").read_text())[0]
    if any(e[key]!=original[key] for key in ["pl_orbper","pl_tranmid","pl_trandur"]):
        raise ValueError("Time reference is not the same ephemeris solution")
    if e["pl_tsystemref"]!="BJD-UTC":raise ValueError("Review unrecognized ephemeris time system")
    epoch_tdb=float(Time(e["pl_tranmid"],format="jd",scale="utc").tdb.jd)
    e.update(epoch_bjd_tdb=epoch_tdb,epoch_bkjd=epoch_tdb-details["bjdref"],
             time_scale_correction_seconds=(epoch_tdb-e["pl_tranmid"])*86400,
             duration_days=e["pl_trandur"]/24)
    (OUT/"ephemeris.json").write_text(json.dumps(e,indent=2),encoding="utf-8")
    return {"source_type":"observed","raw":describe(raw),"retained":describe(clean),
            "excluded":int((~valid).sum()),"fits":details,"ephemeris":e,
            "units":"TIME: BKJD = BJD_TDB - 2454833 days; relative PDCSAP flux; source flux electrons/s",
            "coverage":[float(clean.TIME.min()),float(clean.TIME.max())],
            "normalization_median":normalizer,
            "cleaning":"SAP_QUALITY exactly zero (conservative), finite positive flux/errors; sorted unique times; median normalization; no dip clipping.",
            "limitations":"Known-transit demonstration; mask uses NASA default Désert et al. 2011 solution. Its BJD-UTC epoch is converted to TDB with Astropy before subtracting 2454833; no online IERS lookup. Full-quarter scale is display normalization only; GP windows re-normalize using training points.",
            "output":"data/processed/kepler.parquet"}


def prepare(modules: list[str]) -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    audit_path = ROOT/"reports/data_audit.json"
    audits = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    for module in modules:
        audits[module] = {"f1":prepare_f1,"airport":prepare_airport,"smog":prepare_smog,"kepler":prepare_kepler}[module]()
        print(module, "prepared", audits[module].get("output"))
    audit_path.write_text(json.dumps(audits,indent=2,default=str),encoding="utf-8")
    registry_path = ROOT/"configs/datasets.json"
    registry = json.loads(registry_path.read_text())
    for entry in registry["datasets"]:
        a = audits.get(entry["module"])
        if a:
            entry["audit_path"] = "reports/data_audit.json"
            entry["output_paths"] = [a["output"]]
            # Raw file schema must describe THIS file, not the module's prepared frame.
            path=ROOT/entry["raw_path"]
            if path.suffix==".json":
                content=json.loads(path.read_text())
                try:entry["schema"]=describe(pd.DataFrame(content))
                except ValueError:entry["schema"]={"json_keys":list(content)}
            elif path.suffix==".xlsx":
                workbook=pd.ExcelFile(path)
                entry["schema"]={sheet:describe(pd.read_excel(workbook,sheet,header=None).rename(columns=lambda c:f"column_{c}")) for sheet in workbook.sheet_names}
            elif path.suffix==".fits":entry["schema"]=a["raw"]
            else:
                import zipfile
                with zipfile.ZipFile(path) as archive:
                    entry["schema"]={"archive_members":archive.namelist(),"data_csv":a["raw"]}
            entry["units"] = a["units"]
            if path.name in ("ephemeris.json","time_reference.json"):
                entry["units"]={"pl_orbper":"days","pl_tranmid":"BJD-UTC days, confirmed by time_reference.json","pl_trandur":"hours"}
            if path.name.endswith("_weather.json"):
                entry["units"]="Source weather export: field mapping in TracingInsights LapTimes.py; wR is rainfall Boolean used by filtering. Remaining weather fields retained for audit, not modelling; their units must be verified before any new use."
            entry["transformations"] = a["cleaning"]
            entry["coverage"] = a.get("coverage","Workbook has no session dates/clocks")
            entry["retained_sample_count"] = a.get("retained",a.get("raw",{})).get("rows")
            entry["limitations"] = a["limitations"]
            entry["raw_sample_count"] = entry["schema"].get("rows",{k:v.get("rows") for k,v in entry["schema"].items() if isinstance(v,dict)})
    registry["status"] = "Prepared locally; full audits in reports/data_audit.json"
    def metadata_only(value):
        if isinstance(value,dict):
            return {key:metadata_only(item) for key,item in value.items() if key not in {"sample_actual_rows","raw_metadata"}}
        if isinstance(value,list):return [metadata_only(item) for item in value]
        return value
    registry_path.write_text(json.dumps(metadata_only(registry),indent=2),encoding="utf-8")
    text = "# Data audit\n\n"
    text += "Downloaded 3 December 2026. Detailed schemas, missingness, duplicates and actual sample rows: `data_audit.json`. URLs, UTC timestamps, sizes and SHA256: `../configs/datasets.json`.\n\n"
    for k,a in audits.items():
        text += f"## {k}\n\n```json\n{json.dumps({key:value for key,value in a.items() if key not in ['raw','retained','races','sheets']},indent=2,ensure_ascii=False)}\n```\n\n"
    (ROOT/"reports/data_audit.md").write_text(text,encoding="utf-8")

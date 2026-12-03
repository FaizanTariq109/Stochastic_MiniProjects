import pandas as pd
import streamlit as st
from src.config import ROOT
from src.ui.layout import configure_page
from src.ui.components import artifact

configure_page("Data and Methodology")
st.caption("05 / EVIDENCE REGISTER · METHODS & LIMITS")
st.title("Data and Methodology")
st.info("Offline evidence registry. No page performs a live download. Model outputs, source observations, CAMS estimates and queue simulations have different meanings.")
audits=artifact("reports/data_audit.json")
registry=artifact("configs/datasets.json")
st.subheader("Four sources, explicit boundaries")
rows=[{"lab":m,"source_type":a["source_type"],"prepared_artifact":a["output"],"interpretation_limit":a["limitations"]} for m,a in audits.items()]
st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
st.subheader("Offline readiness")
paths=[ROOT/e["raw_path"] for e in registry["datasets"]]+[ROOT/a["output"] for a in audits.values()]
missing=[str(p.relative_to(ROOT)) for p in paths if not p.exists()]
if missing:st.error("Missing files: "+", ".join(missing))
else:st.success(f"All {len(paths)} registered raw/prepared paths are present. Run scripts/health_check.py for full SHA256 verification.")
st.subheader("Evidence before inference")
st.write("Training-only preprocessing, whole-race HMM holdout, chronological GP forecasting and contiguous out-of-transit gap reconstruction prevent random-split leakage. Source hashes and actual sample rows are recorded alongside cleaning decisions.")
for module,a in audits.items():
    with st.expander(f"{module.upper()} · schema, sample rows and cleaning"):
        st.json(a)
st.subheader("Reproduce and inspect")
st.write("Run scripts/health_check.py and python -m pytest -q using the local Python. See README for exact PowerShell commands.")
st.download_button("Download source manifest",(ROOT/"configs/datasets.json").read_bytes(),"datasets.json","application/json")
st.download_button("Download complete data audit",(ROOT/"reports/data_audit.json").read_bytes(),"data_audit.json","application/json")
st.caption("Local reports/results.md, reports/mathematics.md and docs/DEMO_GUIDE.md explain the calculations and demonstration. Access failures/fallback decisions: docs/SOURCES.md.")

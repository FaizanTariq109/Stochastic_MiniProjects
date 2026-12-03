"""Local-only cached artifact readers and common scientific chart presentation."""
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.config import ROOT

COLORS=["#5CD6E8","#FFC969","#FF5A67"]


@st.cache_data(show_spinner=False)
def _frame(path: str, version: int):
    return pd.read_parquet(path)


def frame(relative: str):
    p=ROOT/relative
    if not p.exists():
        st.error(f"Missing {relative}. From project root run .venv\\Scripts\\python.exe scripts/prepare_data.py --module all, then scripts/train_models.py --module all.")
        st.stop()
    return _frame(str(p),p.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def _json(path: str, version: int):
    return json.loads(open(path,encoding="utf-8").read())


def artifact(relative: str):
    p=ROOT/relative
    if not p.exists():
        st.error(f"Missing {relative}; run scripts/train_models.py --module all with the local Python.")
        st.stop()
    return _json(str(p),p.stat().st_mtime_ns)


def chart(fig, height=360):
    fig.update_layout(template="plotly_dark",height=height,paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="#111A26",font=dict(family="Segoe UI, Arial",color="#DDE6F2"),
                      margin=dict(l=20,r=20,t=42,b=35),legend=dict(orientation="h",y=-.25))
    st.plotly_chart(fig,use_container_width=True)


def interval_plot(x,y,mean,sd,title,ylabel):
    f=go.Figure()
    f.add_trace(go.Scatter(x=x,y=mean+1.96*sd,line=dict(width=0),showlegend=False,hoverinfo="skip"))
    f.add_trace(go.Scatter(x=x,y=mean-1.96*sd,fill="tonexty",fillcolor="rgba(92,214,232,.16)",line=dict(width=0),name="Nominal 95% predictive interval"))
    f.add_trace(go.Scatter(x=x,y=y,mode="lines",name="Observed / source values",line=dict(color="#B9A0FF",width=1)))
    f.add_trace(go.Scatter(x=x,y=mean,name="GP prediction",line=dict(color=COLORS[0],width=2)))
    f.update_layout(title=title,xaxis_title="Time",yaxis_title=ylabel)
    return f


def provenance(module):
    with st.expander("Source, cleaning and interpretation",expanded=False):
        a=artifact("reports/data_audit.json")[module]
        st.write(a.get("label",a["source_type"]))
        st.write(a["units"])
        st.write(a["cleaning"])
        st.warning(a["limitations"])
        entries=artifact("configs/datasets.json")["datasets"]
        for entry in [e for e in entries if e["module"]==module]:
            st.markdown(f"[{entry['original_filename']}]({entry['url']}) · {entry['license_or_terms']}")
        st.caption("File hashes, dates and sample counts are recorded in the local data audit.")


def download_data(d,name):
    st.download_button("Download displayed analysis CSV",d.to_csv(index=False).encode("utf-8"),name,"text/csv")

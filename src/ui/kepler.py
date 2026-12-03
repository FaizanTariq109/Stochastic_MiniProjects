import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.gp.kepler import analyze
from src.ui.components import frame,artifact,chart,provenance,download_data
from src.ui.gp_teaching import teaching
from src.ui.layout import configure_page


@st.cache_data(show_spinner="Fitting out-of-transit stellar baseline…")
def run(data,e,start,days,kind,width,version):
    d,r,_=analyze(data,e,start,days,kind,width)
    return d,r


def render():
    configure_page("Kepler Transit Lab")
    st.caption("04 / ASTRONOMY · GAUSSIAN PROCESS DETRENDING")
    st.title("Kepler Transit Lab")
    st.write("Model the star. Preserve the transit. Separate slow stellar variability from the known Kepler-17 b signal.")
    source=frame("data/processed/kepler.parquet")
    e=artifact("data/processed/ephemeris.json")
    saved=artifact("artifacts/kepler/results.json")
    st.info("OBSERVED KEPLER Q5 · Quality-zero PDCSAP flux. Known NASA ephemeris masks transits before fitting. This is an ephemeris-informed illustration, not a new planet discovery.")
    with st.form("kepler_controls"):
        c=st.columns(4)
        c[0].selectbox("Cached quarter",["Kepler Q5 · release 25"])
        window=c[1].selectbox("Cached analysis window (BKJD)",["510–530","500–520","515–535"])
        kind=c[2].selectbox("Stellar baseline kernel",["Matern","RBF"])
        width=c[3].slider("Transit mask width × known duration",1.,2.5,1.5,.1)
        st.form_submit_button("Analyze known transit",use_container_width=True)
    start=float(window.split("–")[0])
    if start==510 and kind=="Matern" and width==1.5:
        d=frame("artifacts/kepler/analysis.parquet");r=saved
    else:
        try:d,r=run(source,e,start,20.,kind,width,artifact("reports/data_audit.json")["kepler"]["retained"]["rows"])
        except ValueError as exc:st.warning(str(exc));st.stop()
    c=st.columns(4)
    c[0].metric("Known orbital period",f"{e['pl_orbper']:.7f} days")
    c[1].metric("Measured transit depth",f"{r['transit_depth_ppm']:.0f} ppm")
    c[2].metric("Training points",r["training_points"])
    c[3].metric("Held-out OOT RMSE",f"{r['heldout_GP']['RMSE']*1e6:.0f} ppm")
    tabs=st.tabs(["Light curve","Gap reconstruction","Mathematics & ephemeris","Explore FITS data"])
    with tabs[0]:
        display=st.radio("Light-curve view",["Original + GP baseline","Detrended","Phase folded"],horizontal=True)
        if display=="Original + GP baseline":
            f=go.Figure()
            f.add_trace(go.Scatter(x=d.TIME,y=d.baseline+1.96*d.baseline_sd,line=dict(width=0),showlegend=False))
            f.add_trace(go.Scatter(x=d.TIME,y=d.baseline-1.96*d.baseline_sd,line=dict(width=0),fill="tonexty",fillcolor="rgba(185,160,255,.2)",name="Latent baseline nominal 95%"))
            f.add_trace(go.Scatter(x=d.TIME,y=d.relative_flux,mode="markers",marker=dict(size=3,color="#849BB8"),name="Observed relative flux"))
            f.add_trace(go.Scatter(x=d.TIME,y=d.baseline,name="Out-of-transit GP baseline",line=dict(color="#B9A0FF",width=2)))
            masked=d[d.transit_mask]
            f.add_trace(go.Scatter(x=masked.TIME,y=masked.relative_flux,mode="markers",marker=dict(size=5,color="#FFC969"),name="Known-transit mask · excluded"))
            f.update_layout(xaxis_title="BKJD (BJD TDB − 2454833 days)",yaxis_title="Relative PDCSAP flux")
        elif display=="Detrended":
            f=px.scatter(d,x="TIME",y="flattened",color="transit_mask",color_discrete_map={True:"#FFC969",False:"#B9A0FF"},title="Observed flux divided by GP baseline",labels={"TIME":"BKJD","flattened":"Detrended relative flux"})
            f.add_hline(y=1,line_dash="dot")
        else:
            f=px.scatter(d.sort_values("phase_days"),x="phase_days",y="flattened",color="transit_mask",color_discrete_map={True:"#FFC969",False:"#B9A0FF"},labels={"phase_days":"Phase offset from known transit (days)","flattened":"Detrended relative flux"})
            for x in [-e["duration_days"]/2,e["duration_days"]/2]:f.add_vline(x=x,line_dash="dot")
        chart(f,470)
        st.caption(f"{r['window_points']} valid points; {r['masked_points']} masked; {r['in_transit_samples']} samples within known duration across {r['transit_sample_cycles']} sampled orbital cycles. Missing cadences mean cycle count is not a complete-transit count.")
        st.caption(f"Complete transits by the recorded cadence-coverage rule: {r['complete_transits_by_cadence_rule']}. {r['complete_rule']}.")
        st.write("Optimized kernel:",r["optimized_kernel"])
        if r["warnings"]:st.warning("Fit diagnostics: "+"; ".join(r["warnings"]))
        download_data(d,"kepler_known_transit_analysis.csv")
    with tabs[1]:
        held=d[d.heldout_oot]
        f=go.Figure()
        f.add_trace(go.Scatter(x=d.TIME,y=d.baseline,name="GP reconstruction",line=dict(color="#B9A0FF")))
        f.add_trace(go.Scatter(x=held.TIME,y=held.relative_flux,name="Held-out OOT observations",mode="markers",marker=dict(color="#5CD6E8",symbol="diamond",size=7)))
        f.update_layout(title="Two time blocks withheld before fitting",xaxis_title="BKJD",yaxis_title="Relative PDCSAP flux");chart(f)
        st.dataframe(pd.DataFrame([{"method":"GP",**r["heldout_GP"]},{"method":"Linear interpolation",**r["heldout_linear"]},{"method":"Training median",**r["heldout_median"]}]),hide_index=True,use_container_width=True)
        st.write("Only out-of-transit samples within the preselected blocks are evaluation targets. Transit dips are not baseline prediction errors. Training normalization excludes held-out points; time-based thinning never uses flux.")
        st.caption(r["uncertainty"])
    with tabs[2]:
        st.latex(r"\phi(t)=((t-t_0+P/2)\bmod P)-P/2,\qquad |\phi|\leq wD/2\Rightarrow\mathrm{masked}")
        st.write(f"NASA default Désert et al. 2011 solution: P={e['pl_orbper']} days; original t₀={e['pl_tranmid']} BJD-UTC. Astropy converts to {e['epoch_bjd_tdb']:.9f} BJD-TDB (+{e['time_scale_correction_seconds']:.3f} s), then subtracts 2454833 to give {e['epoch_bkjd']:.9f} BKJD. Duration={e['pl_trandur']} hours = {e['duration_days']:.8f} days.")
        st.markdown("[NASA Exoplanet Archive — Kepler-17](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-17)")
        st.latex(r"f_{flat}=f/m_{GP},\qquad \sigma_{flat}^2\approx (\sigma_f/m)^2+(f\sigma_m/m^2)^2")
        st.write("Measurement variances form diagonal alpha in the same standardized target system as sklearn. There is no second WhiteKernel noise term. Kernel length scale is bounded above three known transit durations to reduce dip absorption; the explicit mask remains essential.")
        teaching(d.TIME.to_numpy(),d.relative_flux.to_numpy(),"Kepler observed flux")
        st.warning(r["limitations"])
    with tabs[3]:
        st.write("Full quality-zero Q5 coverage, with gaps retained:")
        chart(px.scatter(source,x="TIME",y="flux",labels={"TIME":"BKJD","flux":"Relative PDCSAP flux"},title="Observed Kepler Q5 · quality-zero source points"))
        st.dataframe(d.head(100),hide_index=True,use_container_width=True)
    provenance("kepler")

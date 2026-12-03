import pandas as pd
import plotly.express as px
import streamlit as st
from src.gp.smog import forecast
from src.ui.components import frame,artifact,chart,interval_plot,provenance,download_data
from src.ui.gp_teaching import teaching
from src.ui.layout import configure_page


@st.cache_data(show_spinner="Fitting bounded CPU GP on historical CAMS estimates…")
def run(data,cutoff,kind,horizon,version):
    output,report,_,_=forecast(data,cutoff,kind,horizon)
    return output,report


def render():
    configure_page("Lahore Smog Intelligence")
    st.caption("03 / ENVIRONMENT · PROBABILISTIC TIME-SERIES FORECASTING")
    st.title("Lahore Smog Intelligence")
    st.write("Explore what a Gaussian process can—and cannot—forecast from a historical air-quality series.")
    saved=artifact("artifacts/smog/results.json")
    data=frame("data/processed/smog_daily.parquet")
    default_cutoff=pd.Timestamp(saved["default"]["cutoff"])
    st.info("CAMS ESTIMATES · This is the approved Open-Meteo CAMS global-model fallback, NOT ground sensor measurements. Values have a daily date index; source aggregation completeness is unspecified. No health alerts or verified smog forecast service.")
    with st.form("smog_controls"):
        dates=st.date_input("Source date range",(data.date.min().date(),data.date.max().date()),min_value=data.date.min().date(),max_value=data.date.max().date())
        c=st.columns(3)
        cutoff=c[0].date_input("Training cutoff (last available training date)",default_cutoff.date(),min_value=data.date.iloc[59].date(),max_value=data.date.iloc[-2].date())
        kind=c[1].selectbox("Forecast kernel",["Seasonal","Matern","RBF"])
        horizon=c[2].slider("Exploration forecast horizon (days)",1,14,7)
        st.form_submit_button("Run GP forecast",use_container_width=True)
    if len(dates)!=2:
        st.warning("Select both ends of the date range.");st.stop()
    subset=data[(data.date.dt.date>=dates[0])&(data.date.dt.date<=dates[1])]
    if len(subset[subset.date.dt.date<=cutoff])<60 or cutoff>=dates[1]:
        st.warning("Choose at least 60 source dates before the cutoff and an end date after it.");st.stop()
    if dates==(data.date.min().date(),data.date.max().date()) and cutoff==default_cutoff.date() and kind=="Seasonal":
        output=frame("artifacts/smog/forecast.parquet")
        report=saved["default"]
    else:output,report=run(subset,str(cutoff),kind,horizon,artifact("configs/datasets.json")["datasets"][-1]["sha256"])
    c=st.columns(4)
    c[0].metric("Training points",report["training_n"],help="Most recent available training dates, capped at 800 points")
    for col,key in zip(c[1:],["MAE","RMSE","coverage95"]):
        value=report["fixed_origin_holdout"][key]
        col.metric("Fixed-origin "+key,f"{value:.1%}" if key=="coverage95" else f"{value:.2f} µg/m³")
    tabs=st.tabs(["Forecast","Chronological evaluation","GP mathematics","Source exploration"])
    with tabs[0]:
        end=pd.Timestamp(cutoff,tz="Asia/Karachi")+pd.Timedelta(days=horizon)
        show=output[output.date<=end]
        f=interval_plot(show.date,show.pm2_5,show["mean"],show.sd,"CAMS estimates · selected short-horizon forecast","PM2.5 CAMS estimate (µg/m³)")
        chart(f,420)
        st.write("Optimized kernel:",report["optimized_kernel"])
        st.caption(report["interval"]+". Negative predictions and interval bounds are retained, not silently clipped.")
        if report["warnings"]:st.warning("Fit diagnostics: "+"; ".join(report["warnings"]))
        if kind=="Seasonal" and report["training_n"]<365:st.warning("Less than a full annual cycle: annual structure is an imposed exploratory assumption.")
        download_data(show,"cams_forecast.csv")
    with tabs[1]:
        st.write("The fixed-origin remaining 20% block is a long-horizon stress test; it is distinct from the rolling 1–7 day assessment below. UI setting metrics above correspond to the selected cutoff; the benchmark below always refers to the saved default split.")
        chart(interval_plot(output.date,output.pm2_5,output["mean"],output.sd,"CAMS estimates · full fixed-origin holdout","PM2.5 CAMS estimate (µg/m³)"),400)
        rows=[]
        for name,r in saved["kernel_comparison"].items():
            rows.append({"method":name,**r["fixed_origin_holdout"]})
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.write("Selected-cutoff persistence:",report.get("persistence"))
        st.write("Selected-cutoff seasonal naive (available training values only):",report.get("seasonal_naive_365d"))
        rows=[{"horizon_days":int(h),"GP_MAE":r["GP"]["MAE"],"persistence_MAE":r["persistence"]["MAE"],"coverage95":r["GP"]["coverage95"]} for h,r in saved["rolling_by_horizon"].items()]
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.caption(saved["rolling_design"])
        st.warning(saved["limitations"])
    with tabs[2]:
        training=subset[subset.date.dt.date<=cutoff].tail(800)
        teaching((training.date-training.date.min()).dt.days.to_numpy(),training.pm2_5.to_numpy(),"CAMS estimates")
        st.write("The production seasonal kernel adds fixed 365.25-day periodic structure, a locally varying component and WhiteKernel observation noise. Hyperparameters optimize training log marginal likelihood; held-out outcomes do not select them.")
    with tabs[3]:
        chart(px.line(subset,x="date",y="pm2_5",title="Source CAMS estimates · historical daily index",labels={"pm2_5":"PM2.5 CAMS estimate (µg/m³)"}))
        st.dataframe(subset.tail(100),hide_index=True,use_container_width=True)
        st.write("Missing dates are not interpolated; three initial missing concentration values were excluded. No hourly completeness test is possible from this daily-indexed source.")
    provenance("smog")

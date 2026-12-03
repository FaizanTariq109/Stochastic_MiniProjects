import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.queue.models import mmc,optimize,state_probabilities
from src.queue.simulation import replicate
from src.ui.components import frame,artifact,chart,provenance,download_data
from src.ui.layout import configure_page


@st.cache_data(show_spinner="Running deterministic queue replications…")
def run_scenario(lam,mu,c,reps,horizon,mode,intervals,version):
    return replicate(lam,mu,c,replications=reps,horizon=horizon,warmup=60,
                     intervals=np.array(intervals) if mode=="Resampled observed arrival shape" else None)


def render():
    configure_page("Airport Queue Lab")
    st.caption("02 / CAPACITY & FLOW · BIRTH–DEATH PROCESS")
    st.title("Airport Queue Lab")
    st.write("Explore the smallest parallel-resource capacity that meets a waiting-time target under explicit scenario assumptions.")
    r=artifact("artifacts/queue/results.json")
    data=frame("data/processed/airport_samples.parquet")
    observed=data[data.series=="arrival time interval"].value_native.to_numpy()
    st.info("SCENARIO MODE · Arrival-interval shape is observed. Seconds per native unit and service rate are ASSUMED because the workbook lacks verified unit/stage definitions. All waits below are analytic or simulated, not observed airport waits.")
    with st.form("queue_controls"):
        c=st.columns(3)
        demand=c[0].slider("Demand multiplier",.2,2.0,1.0,.1)
        unit=c[1].number_input("ASSUMED seconds per native arrival unit",.1,60.,1.,.1)
        mu=c[2].number_input("ASSUMED service rate / resource / minute",.1,30.,4.,.1)
        c=st.columns(3)
        servers=c[0].slider("Parallel resources",1,10,6)
        target=c[1].number_input("Target mean wait (minutes)",.01,30.,1.,.1)
        mode=c[2].selectbox("Arrival simulation mode",["Exponential scenario","Resampled observed arrival shape"])
        c=st.columns(2)
        reps=c[0].slider("Replications",4,20,8)
        horizon=c[1].slider("Observation horizon (minutes)",60,600,240,60)
        st.form_submit_button("Run capacity scenario",use_container_width=True)
    lam=float(60/(observed.mean()*unit)*demand)
    analytic=mmc(lam,mu,servers)
    best=optimize(lam,mu,target)
    c=st.columns(4)
    c[0].metric("Scenario arrival λ",f"{lam:.2f} / min")
    c[1].metric("Utilization ρ",f"{analytic['rho']:.1%}")
    c[2].metric("Analytic mean queue wait",f"{analytic['Wq']:.3f} min" if analytic["stable"] else "No steady state")
    c[3].metric("Smallest feasible c ≤ 10",str(best) if best else "Infeasible")
    if not analytic["stable"]:st.warning("ρ ≥ 1: no finite steady-state mean. The simulation is a finite-horizon scenario and will drain all arrivals after the observation window.")
    try:
        simulation=run_scenario(lam,mu,servers,reps,horizon,mode,tuple(observed*unit/(60*demand)),r["mean_native_interval"])
    except ValueError as exc:
        st.warning(str(exc));st.stop()
    tabs=st.tabs(["Capacity & simulation","Observed samples & assumptions","Mathematics"])
    with tabs[0]:
        rows=[]
        for n in range(1,11):
            a=mmc(lam,mu,n);rows.append({"resources":n,"mean_wait_min":a["Wq"],"utilization":a["rho"],"stable":a["stable"]})
        comparison=pd.DataFrame(rows)
        f=px.line(comparison,x="resources",y="mean_wait_min",markers=True,title="Erlang C capacity curve · stable cases only")
        f.add_hline(y=target,line_dash="dot",annotation_text="Scenario target")
        f.update_yaxes(title="Analytic mean queue wait (min)");chart(f)
        c=st.columns(3)
        c[0].metric("Simulated mean wait",f"{simulation['mean_wait']:.3f} min")
        c[1].metric("Simulated utilization",f"{simulation['utilization']:.1%}")
        c[2].metric("Simulated time-average queue",f"{simulation['Lq_time_average']:.2f}")
        st.write(f"95% t interval across {reps} independent replicate mean waits: {simulation['wait_ci95'][0]:.4f} to {simulation['wait_ci95'][1]:.4f} min. This quantifies simulation sampling, not model realism.")
        first=simulation["first_run"]
        events=first["events"]
        if not events.empty:
            chart(px.line(events.iloc[::max(1,len(events)//1500)],x="time",y=["queue","busy"],line_shape="hv",title="First replicate · simulated queue and busy resources"))
        st.caption(f"Warm-up 60 min; observation {horizon} min. {first['cohort_size']} post-warm-up arrivals in first run; {first['unfinished_at_horizon_all_arrivals']} customers unfinished at horizon (including warm-up arrivals). Cohort waits are drained; utilization/queue integration stops at horizon.")
        st.dataframe(comparison,hide_index=True,use_container_width=True)
        download_data(first["customers"],"simulated_queue_events.csv")
    with tabs[1]:
        c=st.columns(2)
        with c[0]:chart(px.histogram(data,x="value_native",color="series",barmode="overlay",nbins=40,title="Observed workbook sheets · native units"))
        with c[1]:
            st.metric("Observed arrival intervals",len(observed))
            st.metric("Arrival coefficient of variation",f"{r['arrival_cv']:.3f}")
            st.write("Exponential reference CV = 1.")
            st.write("Fitted exponential KS statistic:",r["arrival_exponential_ks_statistic"])
            st.caption("No exact fitted-parameter KS p-value is claimed. No timestamps exist to assess changing arrival rates, independence or comparable observation sessions.")
        st.warning("Service-time sheets are retained for exploration only. Their resource/stage definitions are unverified, so no observed service rate or empirical service simulation is claimed. The service slider is explicitly assumed; a full airport network is not an M/M/c resource.")
        st.dataframe(data.head(100),hide_index=True,use_container_width=True)
    with tabs[2]:
        st.latex(r"a=\lambda/\mu,\quad \rho=a/c<1,\quad P_0=\left[\sum_{n=0}^{c-1}\frac{a^n}{n!}+\frac{a^c}{c!(1-\rho)}\right]^{-1}")
        st.latex(r"P_{wait}=\frac{P_0a^c}{c!(1-\rho)},\quad L_q=P_{wait}\frac{\rho}{1-\rho},\quad W_q=L_q/\lambda,\quad W=W_q+1/\mu")
        st.latex(r"n\xrightarrow{\lambda}n+1,\qquad n\xrightarrow{\min(n,c)\mu}n-1")
        st.write("FCFS, independent Poisson arrivals, independent exponential service, identical resources and infinite capacity/population. Little's law L=λW and Lq=λWq hold for stable steady state.")
        if analytic["stable"]:
            st.json(analytic)
            probabilities=state_probabilities(lam,mu,servers,30)
            chart(px.bar(x=np.arange(31),y=probabilities,labels={"x":"Customers in system n","y":"Stationary Pn"},title="Birth–death stationary distribution (unrenormalized display through n=30)"))
        example=mmc(4/60,5/60,2)
        st.write(f"Reference check: λ=4/hour, μ=5/hour/resource, c=2 → ρ={example['rho']}, P₀=3/7, Wq={example['Wq']:.6f} minutes.")
    provenance("airport")

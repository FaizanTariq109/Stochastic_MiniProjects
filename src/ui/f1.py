import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.hmm.algorithms import forward,viterbi
from src.hmm.pipeline import STATES
from src.ui.components import frame,artifact,chart,provenance,download_data,COLORS
from src.ui.layout import configure_page


def render():
    configure_page("F1 Tyre Intelligence")
    st.caption("01 / MOTORSPORT · DISCRETE HIDDEN MARKOV MODEL")
    st.title("F1 Tyre Intelligence")
    st.write("Read the race beneath the lap times. Infer persistent pace-loss regimes within clean, contiguous tyre-stint segments.")
    r=artifact("artifacts/hmm/results.json")
    d=frame("artifacts/hmm/replay.parquet")
    st.info("Observed timing → categorical pace loss → inferred hidden regime. Filtering is causal after 3 baseline laps. Full-segment Viterbi is retrospective; neither measures physical tyre wear.")
    c=st.columns(4)
    season=c[0].selectbox("Season",sorted(d.Season.unique()))
    race=c[1].selectbox("Race",sorted(d[d.Season==season].Race.unique()),index=1)
    sub=d[(d.Race==race)&(d.Season==season)]
    drivers=sorted(sub.Driver.unique());default=drivers.index("VER") if "VER" in drivers else 0
    driver=c[2].selectbox("Driver",drivers,index=default)
    sub=sub[sub.Driver==driver]
    stint_options=sorted(sub.Stint.unique())
    default_stint=sub.groupby(["Stint","Segment"]).size().idxmax()[0]
    stint=c[3].selectbox("Tyre stint",stint_options,index=stint_options.index(default_stint))
    sub=sub[sub.Stint==stint]
    segment_options=list(sub.Segment.unique())
    default_segment=sub.groupby("Segment").size().idxmax()
    segment=st.selectbox("Contiguous valid segment",segment_options,index=segment_options.index(default_segment))
    g=sub[sub.Segment==segment].copy().sort_values("LapNumber")
    lap=st.slider("Replay through race lap",int(g.LapNumber.min()),int(g.LapNumber.max()),int(g.LapNumber.max())) if len(g)>1 else int(g.LapNumber.iloc[0])
    view=g[g.LapNumber<=lap]
    c=st.columns(4)
    c[0].metric("Compound",g.Compound.iloc[0]);c[1].metric("Causal baseline",f"{g.BaselineSeconds.iloc[0]:.3f} s")
    c[2].metric("Latest pace loss",f"{view.PaceLoss.iloc[-1]:+.3f} s")
    c[3].metric("Most likely filtered regime",STATES[int(np.argmax(view[[f'Filtered_{i}' for i in range(3)]].iloc[-1]))].replace(" pace loss",""))
    tabs=st.tabs(["Race replay","Model & mathematics","Held-out evaluation","Explore data"])
    with tabs[0]:
        c=st.columns(2)
        with c[0]:
            f=go.Figure(go.Scatter(x=view.LapNumber,y=view.LapSeconds,name="Observed lap time",line=dict(color="#FF5A67")))
            f.add_hline(y=g.BaselineSeconds.iloc[0],line_dash="dot",annotation_text="First 3 valid laps baseline")
            f.update_layout(title="Observed pace",xaxis_title="Race lap",yaxis_title="Lap time (s)");chart(f)
        with c[1]:
            f=go.Figure(go.Scatter(x=view.LapNumber,y=view.PaceLoss,name="Adjusted pace loss",line=dict(color="#FFC969")))
            for cut in r["cutoffs_seconds"]:f.add_hline(y=cut,line_dash="dot")
            f.update_layout(title="Baseline-adjusted pace / training cutoffs",xaxis_title="Race lap",yaxis_title="Pace loss (s)");chart(f)
        f=go.Figure()
        for i,state in enumerate(STATES):
            f.add_trace(go.Scatter(x=view.LapNumber,y=view[f"Filtered_{i}"],name=state,stackgroup="prob",line=dict(color=COLORS[i])))
        f.update_layout(title="Causal filtering · P(state | observations up to this lap)",xaxis_title="Race lap",yaxis_title="Filtered probability",yaxis_range=[0,1]);chart(f,300)
        timeline=g.copy();timeline["Retrospective regime"]=timeline.ViterbiState.map(dict(enumerate(STATES)))
        f=px.scatter(timeline,x="LapNumber",y="PaceLoss",color="Retrospective regime",color_discrete_map=dict(zip(STATES,COLORS)),hover_data=["TyreLife","Symbol","LapSeconds"])
        f.update_layout(title="Full-segment Viterbi · uses future laps in this segment",xaxis_title="Race lap",yaxis_title="Pace loss (s)");chart(f,300)
        st.caption("The retrospective timeline deliberately shows the full segment. The replay charts above stop at the selected lap. Symbols are observations; hidden regimes are probabilistic inferences.")
    with tabs[1]:
        pi,a,b=map(np.asarray,[r["pi"],r["A"],r["B"]])
        c=st.columns(2)
        with c[0]:chart(px.imshow(a,x=STATES,y=STATES,text_auto=".3f",zmin=0,zmax=1,title="Transition A · from row to column",color_continuous_scale="Reds"))
        with c[1]:chart(px.imshow(b,x=["Low symbol","Medium symbol","High symbol"],y=STATES,text_auto=".3f",zmin=0,zmax=1,title="Emission B · observations given state",color_continuous_scale="Teal"))
        st.write("Initial state probabilities π",dict(zip(STATES,pi)))
        st.latex(r"\alpha_t(j)\propto B_{j,o_t}\sum_i\alpha_{t-1}(i)A_{ij},\quad \log P(o_{1:T})=\sum_t\log c_t")
        st.latex(r"\delta_t(j)=\log B_{j,o_t}+\max_i[\delta_{t-1}(i)+\log A_{ij}]")
        o=view.Symbol.to_numpy(dtype=int);_,alpha,scales=forward(o,pi,a,b);_,_,delta=viterbi(o,pi,a,b)
        t=len(o)-1;prior=pi if t==0 else alpha[t-1]@a;unnormalized=prior*b[:,o[t]]
        st.write(f"Actual step at lap {lap}: observation symbol {o[t]}. Multiply predicted prior by its emission, sum to scale, normalize.")
        st.dataframe(pd.DataFrame({"regime":STATES,"predicted_prior":prior,"emission":b[:,o[t]],"product":unnormalized,"filtered":alpha[t],"Viterbi_delta_log":delta[t]}),hide_index=True,use_container_width=True)
        st.write(f"Scale cₜ = {scales[t]:.8f}; log contribution = {np.log(scales[t]):.6f}.")
        st.caption("Viterbi takes the maximum predecessor instead of summing; backpointers recover the full joint-best path. No transition crosses a pit stop or excluded lap. Baum–Welch learns parameters from training races only.")
    with tabs[2]:
        st.subheader("Entire Abu Dhabi race held out")
        c=st.columns(3)
        c[0].metric("HMM log-likelihood / held-out lap",f"{r['heldout_log_likelihood_per_lap']:.4f}")
        c[1].metric("One-state baseline / lap",f"{r['baseline_log_likelihood_per_lap']:.4f}")
        c[2].metric("Held-out observations",r["test_laps"])
        st.write("Higher log-likelihood is better. This is predictive sequence likelihood, not classification accuracy.")
        st.write("Training-only quantile cutoffs (seconds):",r["cutoffs_seconds"])
        st.dataframe(pd.DataFrame(r["seed_stability"]),hide_index=True,use_container_width=True)
        st.write("Held-out state occupancy",dict(zip(STATES,r["heldout_state_occupancy"])))
        st.json(r["audit"])
        chart(px.box(d,x="ViterbiState",y="TyreLife",points=False,title="Observed tyre age by inferred retrospective state"),300)
        st.warning(r["limitations"])
    with tabs[3]:
        st.dataframe(view,hide_index=True,use_container_width=True)
        download_data(view,"f1_replay.csv")
    provenance("f1")

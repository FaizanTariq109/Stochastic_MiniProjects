"""Offline evidence-led research workbench; Streamlit pages provide navigation."""

import streamlit as st

from src.config import MODULES, PROJECT_TITLE
from src.ui.layout import configure_page
from src.ui.components import artifact

configure_page("Home")
st.markdown('<div class="hero-label">STOCHASTIC METHODS / INTERACTIVE APPLICATIONS</div>',unsafe_allow_html=True)
st.title(PROJECT_TITLE)
st.markdown('<p class="hero-lead">Uncertainty, made visible. Four interactive labs connect hidden states, waiting lines and Gaussian processes to real public datasets—with the mathematics open for inspection.</p>',unsafe_allow_html=True)
st.markdown('<span class="pill">REAL PUBLIC SOURCES</span><span class="pill">HELD-OUT EVALUATION</span><span class="pill">LOCAL / OFFLINE</span>',unsafe_allow_html=True)
st.info("Research prototype · F1/Kepler use observed data. Lahore uses explicitly labelled CAMS estimates. Airport waits are assumption-driven scenarios. Open a lab to inspect its evidence and limits.")
results={key:artifact(f"artifacts/{folder}/results.json") for key,folder in [("f1","hmm"),("airport","queue"),("smog","smog"),("kepler","kepler")]}
labels={"f1":f"5 races · {results['f1']['audit']['model_observations']:,} model observations",
        "airport":f"{results['airport']['observed_intervals']} observed intervals · assumed service",
        "smog":"1,295 daily-indexed CAMS estimates · not sensors",
        "kepler":"Observed Q5 flux · ephemeris-informed masking"}
evidence={"f1":f"Held-out log-likelihood/lap {results['f1']['heldout_log_likelihood_per_lap']:.3f}",
          "airport":"Analytic Erlang C + replicated FCFS simulation",
          "smog":f"Default fixed-origin MAE {results['smog']['default']['fixed_origin_holdout']['MAE']:.2f} µg/m³",
          "kepler":f"Held-out gap RMSE {results['kepler']['heldout_GP']['RMSE']*1e6:.0f} ppm"}

for start in (0, 2):
    for column, module in zip(st.columns(2), MODULES[start:start + 2]):
        with column, st.container(border=True):
            st.markdown(f"<div class='module-number' style='color:{module.color}'>0{list(MODULES).index(module)+1} / {module.method.upper()}</div><h3 style='color:{module.color}'>{module.title}</h3>",
                        unsafe_allow_html=True)
            st.caption(labels[module.key])
            st.write(module.question)
            st.markdown(f"**{evidence[module.key]}**")
            st.page_link(module.page, label=f"Open {module.title}")

st.page_link("pages/05_Data_and_Methodology.py", label="Data, methodology and project scope")
st.divider()
st.subheader("Transparent methods")
st.write("Inspect each lab's source, assumptions, mathematical steps and held-out evaluation. Rebuild the data and analyses locally with the explicit setup pipeline.")
st.caption("Educational research prototype. Results are not operational, health or discovery claims.")

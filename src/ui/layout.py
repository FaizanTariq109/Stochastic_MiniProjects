"""Shared accessible dark research-workbench layout; local fonts/assets only."""

import streamlit as st

from src.config import PROJECT_TAGLINE, PROJECT_TITLE


def configure_page(title: str) -> None:
    st.set_page_config(page_title=f"{title} | {PROJECT_TITLE}", layout="wide")
    st.markdown("""<style>
    .stApp {background:radial-gradient(ellipse at 85% 0%,#172236 0%,#0e1117 52%);}
    .block-container {max-width:1440px;padding-top:2.4rem;padding-bottom:3rem;}
    h1 {font-weight:750!important;letter-spacing:-.045em!important;line-height:1.1!important;}
    h2,h3 {letter-spacing:-.025em!important;}
    [data-testid="stSidebar"] {background:#0b1019;border-right:1px solid #233044;}
    [data-testid="stMetric"] {background:linear-gradient(135deg,#1a2639,#131c29);border:1px solid #2b3a50;border-radius:14px;padding:16px;min-height:120px;}
    [data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;font-size:1.65rem;}
    [data-testid="stVerticalBlockBorderWrapper"]>div {border-radius:16px;}
    .stTabs [data-baseweb="tab-list"] {gap:18px;border-bottom:1px solid #26364c;}
    .stTabs [data-baseweb="tab"] {font-weight:600;height:48px;}
    [data-testid="stForm"] {background:#111b29;border-color:#2b3b52;border-radius:16px;}
    .hero-label {color:#89a2c4;font:600 .75rem Consolas,monospace;letter-spacing:.18em;margin:4px 0 20px;}
    .hero-lead {color:#b7c6da;font-size:1.2rem;max-width:760px;line-height:1.6;}
    .module-number {font:600 .8rem Consolas,monospace;letter-spacing:.15em;opacity:.75;}
    .pill {display:inline-block;border:1px solid #34445e;border-radius:30px;padding:5px 12px;color:#c7d6ed;font-size:.75rem;margin:5px 6px 10px 0;}
    .brand {font-weight:800;font-size:1.25rem;letter-spacing:-.04em;color:#edf4ff;}
    .brand-dot {color:#ff5a67;}
    @media(max-width:768px) {.block-container {padding:1.2rem .9rem;} h1 {font-size:2rem!important;} [data-testid="stMetric"] {min-height:95px;} }
    </style>""",unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="brand">STOCHASTIC<span class="brand-dot"> /</span><br>MINI PROJECTS</div>',unsafe_allow_html=True)
        st.caption(PROJECT_TAGLINE)
        st.divider()
        st.caption("LOCAL RESEARCH WORKBENCH\n\nObserved · inferred · predicted · simulated")
        st.caption("CPU only · Offline after preparation")

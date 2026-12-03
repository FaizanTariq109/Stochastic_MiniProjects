import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.gp.core import posterior,rbf
from src.ui.components import chart


def teaching(x,y,label):
    """Small demonstration on supplied actual data, independent of production fit."""
    st.subheader("Inside the GP posterior")
    n=min(10,len(x));idx=np.linspace(0,len(x)-1,n,dtype=int)
    xx=np.asarray(x)[idx].astype(float); yy=np.asarray(y)[idx].astype(float)
    xx=(xx-xx.min())/max(np.ptp(xx),1e-12)*5
    center=yy.mean();scale=max(yy.std(),1e-9);yy=(yy-center)/scale
    st.caption(f"Teaching example: {n} source points from {label}, standardized for illustration. This small fixed-kernel calculation is separate from the fitted analysis.")
    length=st.slider("Teaching kernel length scale",.2,3.,1.,.1,key=f"teaching_{label}")
    grid=np.linspace(-.5,5.5,80)
    mean,cov=posterior(xx,yy,grid,length_scale=length,noise_variance=.05)
    sd=np.sqrt(np.maximum(cov.diagonal(),0))
    f=go.Figure()
    f.add_trace(go.Scatter(x=grid,y=mean+1.96*sd,line=dict(width=0),showlegend=False))
    f.add_trace(go.Scatter(x=grid,y=mean-1.96*sd,line=dict(width=0),fill="tonexty",fillcolor="rgba(185,160,255,.2)",name="Latent posterior nominal 95%"))
    f.add_trace(go.Scatter(x=grid,y=mean,name="Posterior mean",line=dict(color="#B9A0FF")))
    f.add_trace(go.Scatter(x=grid,y=np.zeros(len(grid)),name="Zero prior mean",line=dict(dash="dot",color="#FFC969")))
    f.add_trace(go.Scatter(x=xx,y=yy,name="Source points (standardized)",mode="markers",marker=dict(color="#5CD6E8",size=8)))
    f.update_layout(xaxis_title="Rescaled time for teaching",yaxis_title="Standardized target");chart(f)
    st.latex(r"K_y=K(X,X)+\sigma_n^2I,\quad m_*=K_*^T K_y^{-1}y,\quad \Sigma_*=K_{**}-K_*^TK_y^{-1}K_*")
    st.write("We solve through Cholesky factors; we do not explicitly invert K. Adding observation noise to the posterior diagonal gives noisy-observation uncertainty. The band here is latent function uncertainty.")
    k=rbf(xx,xx,length_scale=length)+.05*np.eye(n)
    st.write(f"Actual teaching calculation: Ky[0,0] = {k[0,0]:.3f}; Ky[0,1] = {k[0,1]:.6f}; posterior mean at grid[40] = {mean[40]:.6f}, variance = {cov[40,40]:.6f}.")
    with st.expander("Small covariance matrix"):
        st.dataframe(pd.DataFrame(k).round(4),use_container_width=True)

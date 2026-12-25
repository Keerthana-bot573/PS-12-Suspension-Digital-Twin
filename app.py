import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import joblib
from physics_twin import simulate_quarter_car, road_profile, rms
from sensor_pipeline import clean_and_sync

st.set_page_config(page_title="PS12 Suspension Digital Twin",layout="wide")
st.title("🚗 AI-Enabled Suspension Digital Twin")
st.caption("Quarter-car physics model • Sensor processing • ML comfort prediction")

@st.cache_resource
def load_model():
    p=Path("models/comfort_model.pkl")
    return joblib.load(p) if p.exists() else None

model=load_model()
with st.sidebar:
    st.header("Digital Twin Controls")
    road=st.selectbox("Road condition",["Smooth","Bumpy","Rough","Pothole"])
    speed=st.slider("Vehicle speed (km/h)",20,100,40)
    load=st.slider("Sprung mass / quarter (kg)",220,420,300)
    damping=st.slider("Suspension damping (N·s/m)",900,3200,1800,100)
    fs=st.select_slider("Sampling frequency (Hz)",options=[50,100,200],value=100)
    st.divider()
    st.subheader("Input data")
    upload=st.file_uploader("Upload recorded sensor CSV",type=["csv"])
    st.caption("CSV needs timestamp and vertical acceleration columns. Select columns below after upload.")

if upload is None:
    t=np.arange(0,8,1/fs)
    road_z=road_profile(t,road,speed)
    sim=simulate_quarter_car(t,road_z,road,speed,load,40,18000,damping,190000)
    # A small measurement-noise term makes the demo sensor trace realistic.
    rng=np.random.default_rng(7)
    sensor=sim["body_acc_mps2"]+rng.normal(0,0.12,len(t))
    data=pd.DataFrame({"time_s":t,"accel_raw":sensor,"accel_filtered":sensor,
                       "speed_kmh":speed,"dropout":False})
    source="Physics-generated demonstration signal (not recorded vehicle data)"
    measured=sensor
else:
    raw=pd.read_csv(upload)
    st.subheader("Map uploaded dataset columns")
    c1,c2,c3=st.columns(3)
    with c1: time_col=st.selectbox("Timestamp column",raw.columns,index=0)
    with c2:
        default_acc=next((i for i,c in enumerate(raw.columns) if "acc" in c.lower()),0)
        accel_col=st.selectbox("Vertical acceleration column",raw.columns,index=default_acc)
    with c3:
        speed_opts=["(not available)"]+list(raw.columns)
        speed_col=st.selectbox("Speed column (optional)",speed_opts)
    try:
        data=clean_and_sync(raw,time_col,accel_col,None if speed_col=="(not available)" else speed_col,fs)
        measured=data["accel_filtered"].to_numpy()
        t=data["time_s"].to_numpy()
        source=f"Uploaded recorded data: {upload.name}"
        # Road input is estimated from acceleration proxy for visualization only.
        road_z=road_profile(t-t[0],road,speed)
        sim=simulate_quarter_car(t-t[0],road_z,road,speed,load,40,18000,damping,190000)
    except Exception as e:
        st.error(f"Could not process file: {e}")
        st.stop()

st.info("Data source: "+source)
# Digital twin response is a physics prediction; measured signal is independently plotted.
if upload is None:
    predicted=sim["body_acc_mps2"]
else:
    predicted=sim["body_acc_mps2"]
residual=measured-predicted
rms_measured=rms(measured)
rms_pred=rms(predicted)

features=pd.DataFrame([[speed,load,damping,["Smooth","Bumpy","Rough","Pothole"].index(road)]],
 columns=["speed_kmh","sprung_mass_kg","damping_ns_m","road_code"])
if model is not None:
    comfort=float(model.predict(features)[0])
    tree_preds=np.array([tree.predict(features)[0] for tree in model.estimators_])
    confidence=max(0.0,1.0-float(np.std(tree_preds)/(abs(comfort)+1e-6)))
else:
    comfort=rms_pred
    confidence=0.0

c1,c2,c3,c4=st.columns(4)
c1.metric("Measured RMS acceleration",f"{rms_measured:.3f} m/s²")
c2.metric("Digital twin RMS",f"{rms_pred:.3f} m/s²")
c3.metric("ML comfort estimate",f"{comfort:.3f} m/s²")
c4.metric("Model confidence (tree agreement)",f"{confidence*100:.1f}%" if model else "Train model first")

tab1,tab2,tab3,tab4=st.tabs(["Sensor & model","Road / suspension states","Residuals & quality","Evaluation"])
with tab1:
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=t,y=measured,name="Sensor acceleration",line=dict(width=1)))
    fig.add_trace(go.Scatter(x=t,y=predicted,name="Digital twin prediction",line=dict(width=2)))
    fig.update_layout(height=420,xaxis_title="Time (s)",yaxis_title="Vertical acceleration (m/s²)")
    st.plotly_chart(fig,use_container_width=True)
with tab2:
    f=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=("Estimated road elevation","Sprung and unsprung displacement"))
    f.add_trace(go.Scatter(x=t,y=sim["road_m"],name="Road input"),row=1,col=1)
    f.add_trace(go.Scatter(x=t,y=sim["body_disp_m"],name="Body"),row=2,col=1)
    f.add_trace(go.Scatter(x=t,y=sim["wheel_disp_m"],name="Wheel"),row=2,col=1)
    f.update_layout(height=520)
    st.plotly_chart(f,use_container_width=True)
    st.caption("For uploaded sensor data, road elevation is a scenario-based model input unless a measured road-profile channel is supplied.")
with tab3:
    f=go.Figure()
    f.add_trace(go.Scatter(x=t,y=residual,name="Residual (sensor − twin)"))
    f.add_hline(y=0,line_dash="dash")
    f.update_layout(height=350,xaxis_title="Time (s)",yaxis_title="Residual (m/s²)")
    st.plotly_chart(f,use_container_width=True)
    dropout_count=int(data["dropout"].sum()) if "dropout" in data else 0
    st.write({"Dropout samples":dropout_count,"Dropout rate (%)":round(100*dropout_count/len(data),2),
              "Residual MAE (m/s²)":round(float(np.mean(np.abs(residual))),4),
              "Residual RMSE (m/s²)":round(rms(residual),4)})
with tab4:
    st.write("Change road, speed, load and damping in the sidebar to compare scenarios.")
    scenarios=[]
    for r in ["Smooth","Bumpy","Rough","Pothole"]:
        for v in [30,60,90]:
            tt=np.arange(0,6,1/fs)
            ss=simulate_quarter_car(tt,road_kind=r,speed_kmh=v,sprung_mass=load,damping_c=damping)
            rr=rms(ss["body_acc_mps2"])
            scenarios.append({"Road":r,"Speed (km/h)":v,"RMS acceleration (m/s²)":rr})
    st.dataframe(pd.DataFrame(scenarios),use_container_width=True)
    st.download_button("Download current analysis CSV",
        pd.DataFrame({"time_s":t,"sensor_accel":measured,"twin_accel":predicted,
                      "residual":residual}).to_csv(index=False),
        "ps12_analysis.csv","text/csv")

st.divider()
st.markdown("**Important engineering note:** The dashboard is a research prototype. A phone/vehicle-body accelerometer is not the same as a suspension-travel sensor. The uploaded real-world dataset can validate signal processing and road-condition sensing, but suspension states and comfort labels require suitable reference sensors or validated ground truth.")

import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib 
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="TES Performance Predictor",
    page_icon="♨️",
    layout="wide"
)

@st.cache_resource
def load_models():
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(os.path.dirname(curr_dir), 'models')

    path_time = os.path.join(models_dir, 'model_charging_time.pkl')
    path_energy = os.path.join(models_dir, "model_stored_energy.pkl")

    models = {}

    if os.path.exists(path_time):
        models['time'] = joblib.load(path_time)
    
    if os.path.exists(path_energy):
        models['energy'] = joblib.load(path_energy)
    
    return models

models = load_models()

st.sidebar.header("📌 Navigation")
page = st.sidebar.radio("Go to :", ["Home", "Prediction Model", "Visualizations"])

if page == "Home":
    st.title("♨️ Thermal Energy Storage (TES) Performance Predictor")
    st.markdown("""
    Welcome to the **TES Performance Prediction Dashboard** — an interactive AI-powered tool  
    that estimates how a Thermal Energy Storage system behaves under different design  
    and operating conditions.

    This app uses surrogate models trained on simulated TES data to instantly predict:
    - ⏱️ **Charging Time** (time to reach near-complete melt)
    - ⚡ **Stored Energy Capacity**
    - 📈 **Melt Fraction Evolution (Approximate)**

    The goal is to replace slow numerical simulations with **fast, accurate AI predictions**  
    to help you explore design spaces in real time.
    """)

    st.markdown("---")

    # ——————————— WHAT CAN YOU DO ———————————

    st.header("🚀 Features")
    st.markdown("""
    - Adjust *system parameters* using sliders on the left sidebar  
    - Instantly predict **charging time** & **energy stored**  
    - Visualize the **phase change progression curve**
    """)

    # ——————————— HOW TO USE ———————————
    with st.expander("❓ How to Use This App"):
        st.markdown("""
        1. Use the left sidebar to set system inputs such as inlet temperature, PCM initial temperature, tank geometry, and flow rate.  
        2. Predictions will show up instantly once models are loaded.  
        3. View *charging time*, *total stored energy*, and an *estimated melt profile*.  
        4. Expand the **Input Parameters** section at the bottom to review your chosen values.  
        """)

    # ——————————— QUICK LINKS / SNEAK PEEK ———————————
    st.header("📋 Quick Navigation")
    col1, col2 = st.columns(2)

    # ——————————— OPTIONAL: ABOUT THE PROJECT ———————————
    st.header("📘 About This Project")
    st.markdown("""
    Thermal Energy Storage (TES) helps store heat for later use in applications like renewable energy systems, waste heat recovery, and HVAC optimization.
    This app is part of a major projects where machine learning surrogate models are trained to:
    - Replace slow physics simulations  
    - Enable rapid design exploration  
    - Support optimization and control of TES systems

    Built with **Python, Scikit-Learn, Streamlit**, and trained on synthetic PCM simulation data.

    Feel free to explore the sliders and see how your design choices impact system performance!
    """)

    st.markdown("---")

if page == 'Prediction Model':
    st.header("⚙️ System Parameters")

    def user_input():
        inlet_temp = st.slider("Inlet Temperature (°C)", 55.0, 85.0, 70.0)
        mass_flow = st.slider("Mass Flow Rate (kg/s)", 0.01, 0.05, 0.02)
        init_temp = st.slider("Initial PCM Temp (°C)", 20.0, 30.0, 25.0)
        height = st.slider("Tank Height (m)", 0.3, 0.8, 0.5)
        diameter = st.slider("Tank Diameter (m)", 0.1, 0.3, 0.15)

        return pd.DataFrame({
            'inlet_temperature': [inlet_temp],
            'mass_flow_rate': [mass_flow],
            'initial_pcm_temperature': [init_temp],
            'tank_height': [height],
            'tank_diameter': [diameter]
        })

    input_df = user_input()

    with st.expander("View Input Parameters"):
        st.dataframe(input_df)

    col1, col2 = st.columns(2)

    if models:
        if 'time' in models:
            pred_time = models['time'].predict(input_df)[0]
            with col1:
                st.subheader("⏱️ Predicted Charging Time")
                st.metric(label="Time to 95% Melt", value= f"{pred_time:.1f}s")
                st.info(f"Model Accuracy (R²): 97.5%")

        if 'energy' in models:
            pred_energy = models['energy'].predict(input_df)[0]
            with col2:
                st.subheader("⚡ Stored Energy Capacity")
                st.metric(label="Total Energy", value=f"{pred_energy/1000:.1f} kJ")
    else:
        st.error("⚠️ No models found! Run 'models/train_model.py' first.")

    st.divider()

    st.subheader("📈 Estimated Melting Profile")
    if 'time' in models:
        # pred_time = models['time'].predict(input_df)[0]
        # input_df = user_input()
        t = np.linspace(0, pred_time*1.2, 100)
        k = 10/pred_time
        to = pred_time / 2

        melt_fraction = 1 / (1+np.exp(-0.01 * (t-pred_time/2)))
        melt_fraction = (t / pred_time)**0.8
        melt_fraction = np.clip(melt_fraction, 0, 1)

        fig, ax = plt.subplots(figsize = (10, 4))
        ax.plot(t, melt_fraction, color = "#FF4B4B", linewidth = 3, label="Melt Fraction")
        ax.axvline(x = pred_time, color = "black", linestyle = '--', alpha = 0.5, label="Predicted Charge Time")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Melt Fraction (0-1)")
        ax.set_title("Predicted Phase Change Progression")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)

if page == 'Visualizations':
    st.title("📈 Visualizations")
    



"""
app.py
------
Streamlit dashboard for RobustAI.
Allows users to explore model robustness under different noise levels,
and test adversarial robustness using a simple FGSM attack.
"""

import streamlit as st
import pandas as pd
from src.models.example_model import load_model, train_example_model
from src.safety_tests.robustness import evaluate_model_robustness
from src.safety_tests.adversarial import fgsm_attack, evaluate_adversarial_accuracy
from dashboard.components.charts import plot_accuracy_bar

# --------------------------
# Streamlit Page Configuration
# --------------------------
st.set_page_config(
    page_title="RobustAI Dashboard",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.title("RobustAI – Model Robustness Dashboard")
st.markdown(
    """
    Test your machine learning model under different levels of noise and adversarial perturbations.
    Adjust sliders to modify noise or attack strength and observe model accuracy.
    """
)

# --------------------------
# Load or Train Model
# --------------------------
try:
    model = load_model()
    st.success("Trained model loaded successfully!")
except FileNotFoundError:
    st.info("No trained model found. Training a new example model...")
    model = train_example_model()
    st.success("Model trained and saved successfully!")

# --------------------------
# Load Synthetic Data
# --------------------------
data = pd.read_csv('src/data/synthetic_data.csv')
X = data.drop(columns=['target'])
y = data['target']

# --------------------------
# Tabs for Robustness and Adversarial Testing
# --------------------------
tab1, tab2 = st.tabs(["Noise Robustness", "Adversarial Robustness"])

# --------------------------
# Noise Robustness Tab
# --------------------------
with tab1:
    st.subheader("Noise Robustness")
    noise_level = st.slider(
        "Select Noise Level",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.01
    )
    # Evaluate model under noise
    accuracy_results = evaluate_model_robustness(model, X, y, noise_levels=[noise_level])
    st.write(f"Noise Level: {noise_level}")
    st.write(f"Accuracy: {accuracy_results[noise_level]:.2f}")

    # Display chart
    st.subheader("Accuracy Visualization")
    accuracy_chart = plot_accuracy_bar(accuracy_results)
    st.altair_chart(accuracy_chart, use_container_width=True)

# --------------------------
# Adversarial Robustness Tab
# --------------------------
with tab2:
    st.subheader("Adversarial Robustness (FGSM Attack)")
    epsilon = st.slider(
        "Attack Magnitude (epsilon)",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.01
    )
    adv_acc = evaluate_adversarial_accuracy(model, X, y, fgsm_attack, epsilon=epsilon)
    st.write(f"Accuracy under adversarial attack (epsilon={epsilon}): {adv_acc:.2f}")

# --------------------------
# Optional: Show Raw Data
# --------------------------
with st.expander("Show Raw Data"):
    st.dataframe(data)

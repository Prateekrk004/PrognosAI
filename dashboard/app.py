import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import os
import matplotlib.pyplot as plt

# ================== CONFIG ==================
SEQ_LEN = 50
NUM_FEATURES = 24

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
SCALER_DIR = os.path.join(BASE_DIR, "scalers")

# ================== DATA LOADERS ==================
def read_cmapss_txt(uploaded_file):
    cols = (
        ["unit", "cycle"]
        + [f"op{i}" for i in range(1, 4)]
        + [f"s{i}" for i in range(1, 22)]
    )
    return pd.read_csv(uploaded_file, sep=r"\s+", header=None, names=cols)

def read_rul_txt(uploaded_file):
    return pd.read_csv(uploaded_file, header=None, names=["True_RUL"])

# ================== SEQUENCE HANDLING ==================
def prepare_sequence(data, seq_len):
    """
    Ensures sequence length == seq_len.
    Pads with zeros if shorter, trims if longer.
    """
    if len(data) >= seq_len:
        return data[-seq_len:]
    pad_len = seq_len - len(data)
    padding = np.zeros((pad_len, data.shape[1]))
    return np.vstack((padding, data))

# ================== MODEL LOADING ==================
@st.cache_resource
def load_model_and_scaler(fd):
    if fd == "FD001":
        model_name = "gru_FD001.h5"
        scaler_name = "scaler_FD001.joblib"
    else:
        model_name = f"gru_{fd.lower()}.h5"
        scaler_name = f"scaler_{fd.lower()}.pkl"

    model = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, model_name),
        compile=False
    )
    scaler = joblib.load(os.path.join(SCALER_DIR, scaler_name))
    return model, scaler

# ================== UI SETUP ==================
st.set_page_config(
    page_title="Prognos AI – RUL Analysis System",
    layout="wide"
)

st.title("🛠️ Prognos AI – Predictive Maintenance Analysis System")
st.markdown("### Configuration & Data Upload")

# ================== INPUT STAGE ==================
fd = st.selectbox(
    "Select Dataset Model",
    ["FD001", "FD002", "FD003", "FD004"]
)

test_file = st.file_uploader(
    "Upload Unseen Test Data (test_FD00X.txt)",
    type=["txt"]
)

rul_file = st.file_uploader(
    "Upload True RUL Reference File (RUL_FD00X.txt)",
    type=["txt"]
)

st.markdown("### Alert Threshold Configuration")

warning_rul = st.number_input(
    "Warning Threshold (RUL value)",
    min_value=1,
    value=40
)

warning_count = st.number_input(
    "Warning Count Threshold",
    min_value=1,
    value=3
)

critical_rul = st.number_input(
    "Critical Threshold (RUL value)",
    min_value=1,
    value=20
)

critical_count = st.number_input(
    "Critical Count Threshold",
    min_value=1,
    value=2
)

begin_analysis = st.button("🚀 Begin Analysis")

# ================== ANALYSIS STAGE ==================
if begin_analysis:

    if test_file is None or rul_file is None:
        st.error("Please upload both the test data file and the true RUL file.")
        st.stop()

    st.markdown("---")
    st.header("📊 Analysis Dashboard")

    # Load data
    test_df = read_cmapss_txt(test_file)
    true_rul_df = read_rul_txt(rul_file)

    model, scaler = load_model_and_scaler(fd)

    predictions = []

    for unit_id in sorted(test_df["unit"].unique()):
        unit_df = test_df[test_df["unit"] == unit_id]

        X_raw = unit_df.iloc[:, 2:].values
        X_scaled = scaler.transform(X_raw)

        X_seq = prepare_sequence(X_scaled, SEQ_LEN)
        X_seq = np.expand_dims(X_seq, axis=0)

        pred_rul = float(model.predict(X_seq, verbose=0)[0][0])
        predictions.append(pred_rul)

    results_df = pd.DataFrame({
        "Unit": range(1, len(predictions) + 1),
        "Predicted_RUL": predictions,
        "True_RUL": true_rul_df["True_RUL"].values[:len(predictions)]
    })

    results_df["Error"] = results_df["Predicted_RUL"] - results_df["True_RUL"]

    # ================== ALERT LOGIC ==================
    results_df["Warning"] = results_df["Predicted_RUL"] < warning_rul
    results_df["Critical"] = results_df["Predicted_RUL"] < critical_rul

    # ================== METRICS ==================
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean Predicted RUL",
        f"{results_df['Predicted_RUL'].mean():.2f}"
    )

    rmse = np.sqrt(np.mean(results_df["Error"] ** 2))
    col2.metric("RMSE", f"{rmse:.2f}")

    col3.metric(
        "Critical Alerts",
        int(results_df["Critical"].sum())
    )

    # ================== RESULTS TABLE ==================
    st.subheader("🔍 Prediction Summary")
    st.dataframe(results_df, use_container_width=True)

    # ================== PLOTS ==================
    st.subheader("📈 Predicted vs True RUL")

    fig, ax = plt.subplots()
    ax.plot(results_df["Unit"], results_df["True_RUL"], label="True RUL", marker="o")
    ax.plot(results_df["Unit"], results_df["Predicted_RUL"], label="Predicted RUL", marker="x")
    ax.set_xlabel("Engine Unit")
    ax.set_ylabel("RUL")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    st.subheader("🚨 Alert Distribution")

    fig2, ax2 = plt.subplots()
    ax2.bar(
        ["Normal", "Warning", "Critical"],
        [
            len(results_df) - results_df["Warning"].sum(),
            results_df["Warning"].sum(),
            results_df["Critical"].sum()
        ]
    )
    ax2.set_ylabel("Number of Engines")
    st.pyplot(fig2)

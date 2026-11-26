from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "phone_addiction_final_pipeline.joblib"


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


st.set_page_config(
    page_title="Phone Addiction Prediction",
    page_icon="📱",
    layout="centered",
)

st.title("📱 Phone Addiction Prediction App")
st.write("Enter usage details below (sample values pre-filled) and click Predict:")

if not MODEL_PATH.exists():
    st.error(f"Model file not found at: `{MODEL_PATH}`")
    st.stop()

model = load_model(MODEL_PATH)

# Default sample values for phone addiction features
DEFAULT_VALUES = {
    "Daily_Usage_Hours": 5.5,
    "Sleep_Hours": 6.5,
    "Social_Media_Hours": 2.5,
    "Gaming_Hours": 1.5,
    "Screen_On_Time_Hours": 6.0,
    "Notifications_Per_Day": 85.0,
    "App_Opens_Per_Day": 60.0,
}

expected_features = None
if hasattr(model, "feature_names_in_"):
    expected_features = list(model.feature_names_in_)
elif hasattr(model, "named_steps"):
    for step in reversed(list(model.named_steps.values())):
        if hasattr(step, "feature_names_in_"):
            expected_features = list(step.feature_names_in_)
            break

if not expected_features:
    expected_features = list(DEFAULT_VALUES.keys())

user_inputs = {}
for col in expected_features:
    label = col.replace("_", " ").title()
    default_val = float(DEFAULT_VALUES.get(col, 1.0))
    user_inputs[col] = st.number_input(
        label=label,
        min_value=0.0,
        value=default_val,
        step=0.1,
        format="%.2f",
    )

if st.button("Predict"):
    input_data = pd.DataFrame([user_inputs])
    prediction = float(model.predict(input_data)[0])

    if prediction < 4.0:
        level = "Low Addiction"
    elif prediction < 7.0:
        level = "Moderate Addiction"
    else:
        level = "High Addiction"

    st.success(f"Predicted Phone Addiction Score: {prediction:.2f} ({level})")
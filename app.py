import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf


@st.cache_resource  # load files once, not on every click
def load_files():
    model = tf.keras.models.load_model("ann_model.keras")
    return model, joblib.load("scaler.pkl"), joblib.load("preprocess.pkl")


model, scaler, info = load_files()

st.title("Airline Passenger Satisfaction Predictor")
st.write("An ANN that predicts whether a passenger is satisfied.")

left, right = st.columns(2)
row = {
    "Gender": left.selectbox("Gender", ["Female", "Male"]),
    "Age": right.number_input("Age", 1, 100, 40),
    "Customer Type": left.selectbox("Customer Type", ["Returning", "First-time"]),
    "Type of Travel": right.selectbox("Type of Travel", ["Business", "Personal"]),
    "Class": left.selectbox("Class", ["Business", "Economy", "Economy Plus"]),
    "Flight Distance": right.number_input("Flight Distance", 1, 10000, 850),
    "Departure Delay": left.number_input("Departure Delay (min)", 0, 2000, 0),
    "Arrival Delay": right.number_input("Arrival Delay (min)", 0, 2000, 0),
}

st.subheader("Service ratings (0 = not applicable, 5 = best)")
for name in info["ratings"]:
    row[name] = st.slider(name, 0, 5, 3)

if st.button("Predict"):
    X = pd.DataFrame([row])
    # same one-hot columns and order as in training
    X = pd.get_dummies(X, columns=["Gender", "Customer Type", "Type of Travel", "Class"], dtype=int)
    X = X.reindex(columns=info["columns"], fill_value=0).astype(float)
    X[info["scale_cols"]] = scaler.transform(X[info["scale_cols"]])
    p = float(model.predict(X, verbose=0)[0, 0])
    if p >= 0.5:
        st.success(f"Satisfied (probability {p:.1%})")
    else:
        st.error(f"Neutral or Dissatisfied (probability of satisfied {p:.1%})")

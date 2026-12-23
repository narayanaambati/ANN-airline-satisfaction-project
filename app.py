import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="SkyScore | Passenger Satisfaction", page_icon="✈️", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 3.5rem;}
.hero {background: linear-gradient(120deg,#0b1f3a,#1d4e89); color:#fff; padding:2rem;
       border-radius:18px; border-bottom:4px solid #d4af37; margin-bottom:1.5rem;}
.hero h1 {color:#fff; margin:0; padding:0;}
.hero p {margin:.4rem 0 0; opacity:.85;}
.stFormSubmitButton button {background:linear-gradient(90deg,#b8912e,#e3c565); color:#0b1f3a;
       border:0; border-radius:12px; padding:.75rem; font-weight:700;}
.result {padding:1.5rem; border-radius:16px; color:#fff; text-align:center; margin-top:1rem;}
.result h2 {color:#fff; margin:0;}
</style>
<div class="hero"><h1>✈️ SkyScore</h1>
<p>Predict airline passenger satisfaction with an Artificial Neural Network</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_files():
    model = tf.keras.models.load_model("ann_model.keras")
    return model, joblib.load("scaler.pkl"), joblib.load("preprocess.pkl")


model, scaler, info = load_files()

with st.form("passenger"):
    tab1, tab2 = st.tabs(["🧳 Passenger & Flight", "⭐ Service Ratings"])
    with tab1:
        a, b = st.columns(2)
        row = {
            "Gender": a.selectbox("Gender", ["Female", "Male"]),
            "Age": b.number_input("Age", 1, 100, 40),
            "Customer Type": a.selectbox("Customer Type", ["Returning", "First-time"]),
            "Type of Travel": b.selectbox("Type of Travel", ["Business", "Personal"]),
            "Class": a.selectbox("Class", ["Business", "Economy", "Economy Plus"]),
            "Flight Distance": b.number_input("Flight Distance", 1, 10000, 850),
            "Departure Delay": a.number_input("Departure Delay (min)", 0, 2000, 0),
            "Arrival Delay": b.number_input("Arrival Delay (min)", 0, 2000, 0),
        }
    with tab2:
        st.caption("0 = not applicable, 5 = best")
        cols = st.columns(2)
        for i, name in enumerate(info["ratings"]):
            row[name] = cols[i % 2].slider(name, 0, 5, 3)
    clicked = st.form_submit_button("Predict Satisfaction", width="stretch")

if clicked:
    X = pd.DataFrame([row])
    X = pd.get_dummies(X, columns=["Gender", "Customer Type", "Type of Travel", "Class"], dtype=int)
    X = X.reindex(columns=info["columns"], fill_value=0).astype(float)
    X[info["scale_cols"]] = scaler.transform(X[info["scale_cols"]])
    p = float(model.predict(X, verbose=0)[0, 0])

    happy = p >= 0.5
    title = "😊 Satisfied" if happy else "😐 Neutral or Dissatisfied"
    color = "#157a52" if happy else "#a8323e"
    st.markdown(f'<div class="result" style="background:{color}"><h2>{title}</h2></div>',
                unsafe_allow_html=True)
    st.metric("Probability of satisfaction", f"{p:.1%}")
    st.progress(p)

st.caption("ANN built with TensorFlow / Keras • Test accuracy 96.13%")
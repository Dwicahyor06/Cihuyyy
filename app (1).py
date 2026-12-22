import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Prediksi Harga Sewa Airbnb", page_icon="🏠")


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "model" / "model_airbnb.joblib")
    with open(BASE / "model" / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


model, meta = load_artifacts()
NUM = meta["numeric_features"]
CAT = meta["categorical_features"]
FEATURES = meta["features"]  # urutan kolom sama persis dengan saat training
CUR = meta.get("currency", "")

st.title("🏠 Prediksi Harga Sewa Airbnb")
st.caption(
    f"Model: {meta['best_model']} | MAE (test): {meta['metrics']['mae']:.2f} {CUR} | "
    f"R²: {meta['metrics']['r2']:.3f}"
)
st.write("Isi karakteristik properti, lalu klik **Prediksi harga**. Harga yang dihasilkan adalah per malam.")

values = {}
cols = st.columns(2)
i = 0

for feat in CAT:
    options = meta["categories"][feat]
    with cols[i % 2]:
        values[feat] = st.selectbox(feat.replace("_", " ").title(), options)
    i += 1

for feat in NUM:
    rng = meta["ranges"][feat]
    is_geo = feat in ("latitude", "longitude")
    with cols[i % 2]:
        values[feat] = st.number_input(
            feat.replace("_", " ").title(),
            value=float(rng["median"]),
            step=0.001 if is_geo else 1.0,
            format="%.5f" if is_geo else "%.1f",
            help=f"Rentang data latih: {rng['min']:.1f} - {rng['max']:.1f}",
        )
    i += 1

if st.button("Prediksi harga", type="primary"):
    X_new = pd.DataFrame([values])[FEATURES]  # kolom & urutan konsisten dengan training
    pred = float(model.predict(X_new)[0])
    mae = meta["metrics"]["mae"]

    st.metric("Perkiraan harga per malam", f"{pred:,.2f} {CUR}")
    st.write(
        f"Rentang wajar (± MAE model): **{max(pred - mae, 0):,.2f} – {pred + mae:,.2f} {CUR}**"
    )

    out_of_range = [
        f.replace("_", " ")
        for f in NUM
        if values[f] > meta["ranges"][f]["max"] or values[f] < meta["ranges"][f]["min"]
    ]
    if out_of_range:
        st.warning(
            "Input di luar rentang data latih untuk: "
            + ", ".join(out_of_range)
            + ". Prediksi bisa kurang andal."
        )

with st.expander("Tentang model"):
    st.write(
        "Model regresi dilatih pada data listing Airbnb dengan target harga per malam "
        "(ditransformasi log agar distribusi harga yang miring lebih stabil). "
        "Fitur numerik: " + ", ".join(NUM) + ". Fitur kategorikal: " + ", ".join(CAT) + "."
    )

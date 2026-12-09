"""Ames Housing Prices dashboard (draft). Luke Jin, ECON 3916.

Run locally with:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

RANDOM_STATE = 42
HERE = Path(__file__).parent
TRAIN_PATH = HERE / "data" / "train_split.csv"
RESULTS_PATH = HERE / "results" / "model_comparison.csv"

st.set_page_config(page_title="Ames Housing Prices", layout="wide")
st.title("What will a house in Ames, Iowa sell for?")
st.caption("ECON 3916 final project (draft) · Luke Jin · Ames Housing data, sales from 2006 to 2010")


@st.cache_data
def load_train():
    # Prefer the saved training split from the notebook, so the test set stays untouched
    if TRAIN_PATH.exists():
        return pd.read_csv(TRAIN_PATH)
    # Fallback: download and recreate the same 80/20 split as the notebook
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    raw = fetch_openml(name="house_prices", version=1, as_frame=True).frame
    if "Id" not in raw.columns:
        raw.insert(0, "Id", range(1, len(raw) + 1))
    train, _ = train_test_split(raw, test_size=0.2, random_state=RANDOM_STATE)
    return train


train = load_train()

st.subheader("Sale price by neighborhood")
st.write("Median sale price in each neighborhood (training data only). "
         "Neighborhoods with fewer than 15 sales are shown in a lighter color: "
         "price estimates there will be less reliable.")

by_nbhd = (train.groupby("Neighborhood")["SalePrice"]
           .agg(median="median", q25=lambda s: s.quantile(0.25),
                q75=lambda s: s.quantile(0.75), n="count")
           .reset_index())
by_nbhd["Sales"] = np.where(by_nbhd["n"] < 15, "Fewer than 15 sales", "15 or more sales")

order = by_nbhd.sort_values("median", ascending=False)["Neighborhood"].tolist()
base = alt.Chart(by_nbhd).encode(
    y=alt.Y("Neighborhood:N", sort=order, title=None,
            axis=alt.Axis(labelOverlap=False, labelLimit=200)),
)
bars = base.mark_bar().encode(
    x=alt.X("median:Q", title="Median sale price ($)", axis=alt.Axis(format="$,.0f")),
    color=alt.Color("Sales:N",
                    scale=alt.Scale(domain=["15 or more sales", "Fewer than 15 sales"],
                                    range=["#3b75af", "#b9cfe6"]),
                    legend=alt.Legend(title=None, orient="bottom")),
    tooltip=[alt.Tooltip("Neighborhood:N"),
             alt.Tooltip("median:Q", title="Median", format="$,.0f"),
             alt.Tooltip("q25:Q", title="25th percentile", format="$,.0f"),
             alt.Tooltip("q75:Q", title="75th percentile", format="$,.0f"),
             alt.Tooltip("n:Q", title="Sales")],
)
spread = base.mark_rule(color="#555555").encode(x="q25:Q", x2="q75:Q")
st.altair_chart((bars + spread).properties(height=28 * len(by_nbhd)), width="stretch")
st.caption("Bars show the median; the thin line shows the middle 50% of prices (25th to 75th percentile).")

st.subheader("How accurate are the models?")
if RESULTS_PATH.exists():
    st.dataframe(pd.read_csv(RESULTS_PATH, index_col="Model"), width="stretch")
    st.caption("CV = 5-fold cross-validation on the training rows (mean ± SD). "
               "Test = 292 held-out houses. RMSE on log price is roughly the typical % error.")
else:
    st.info("Run the notebook to create results/model_comparison.csv, then add it to the repository.")

st.subheader("Coming next")
st.write("Enter a house's features (neighborhood, size, quality, year built) and get a predicted "
         "price range, assuming a normal sale.")

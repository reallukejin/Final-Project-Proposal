"""Ames house price estimator: Streamlit dashboard.

Trains the same Ridge model evaluated in notebooks/02_modeling.ipynb (same data,
same split, same settings) and shows a price range, not just one number.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

from ames_model import (RANDOM_STATE, clean_ames, conformal_quantile, features_target,
                        make_ridge, remove_training_outliers)

ROOT = Path(__file__).parent
ALPHA = 30

NEIGHBORHOODS = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
    "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
    "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
    "NAmes": "North Ames", "NoRidge": "Northridge", "NPkVill": "Northpark Villa",
    "NridgHt": "Northridge Heights", "NWAmes": "Northwest Ames", "OldTown": "Old Town",
    "SWISU": "South & West of Iowa State", "Sawyer": "Sawyer", "SawyerW": "Sawyer West",
    "Somerst": "Somerset", "StoneBr": "Stone Brook", "Timber": "Timberland", "Veenker": "Veenker",
}

st.set_page_config(page_title="Ames house price range", page_icon="🏠", layout="wide")


@st.cache_resource(show_spinner="Training the model (takes a few seconds the first time)...")
def load_model():
    df = pd.read_csv(ROOT / "data" / "train.csv")
    train, _ = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    train, _ = remove_training_outliers(train.reset_index(drop=True))
    train_c = clean_ames(train)
    X, y = features_target(train_c)
    model = make_ridge(X, alpha=ALPHA).fit(X, y)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    abs_res = np.abs(y.values - cross_val_predict(make_ridge(X, alpha=ALPHA), X, y, cv=cv))
    q = {cov: conformal_quantile(abs_res, cov) for cov in (0.80, 0.90)}
    return model, train, q


def typical_house(train, nbhd):
    """Median/most common values for houses in the chosen neighborhood."""
    pool = train[train["Neighborhood"] == nbhd]
    if len(pool) < 5:
        pool = train
    row = {}
    for col in train.columns:
        s = pool[col]
        if pd.api.types.is_numeric_dtype(s):
            row[col] = s.median()
        else:
            mode = s.mode(dropna=True)
            row[col] = mode.iloc[0] if len(mode) else np.nan
    return row, pool


def build_house(train, nbhd, living, qual, year, bsmt, cars, baths):
    row, _ = typical_house(train, nbhd)
    row["Neighborhood"] = nbhd

    # Living area: split between floors the way the typical house does
    first, second = row["1stFlrSF"], row["2ndFlrSF"]
    share = first / (first + second) if (first + second) > 0 else 1.0
    row["GrLivArea"] = living
    row["1stFlrSF"] = round(living * share)
    row["2ndFlrSF"] = living - row["1stFlrSF"]

    row["OverallQual"] = qual
    row["YearBuilt"] = year
    row["YearRemodAdd"] = max(year, row["YearRemodAdd"])
    row["FullBath"] = baths

    # Basement
    if bsmt == 0:
        for c in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "BsmtFullBath", "BsmtHalfBath"]:
            row[c] = 0
        for c in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]:
            row[c] = np.nan  # cleaned to "None" because TotalBsmtSF is 0
    else:
        parts = np.array([row["BsmtFinSF1"], row["BsmtFinSF2"], row["BsmtUnfSF"]], dtype=float)
        parts = parts / parts.sum() if parts.sum() > 0 else np.array([0, 0, 1.0])
        row["BsmtFinSF1"], row["BsmtFinSF2"], row["BsmtUnfSF"] = (parts * bsmt).round()
        for c in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]:
            if pd.isna(row[c]):
                row[c] = train[c].mode().iloc[0]
    row["TotalBsmtSF"] = bsmt

    # Garage
    with_garage = train[train["GarageCars"] > 0]
    row["GarageCars"] = cars
    if cars == 0:
        row["GarageArea"] = 0
        for c in ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]:
            row[c] = np.nan
    else:
        row["GarageArea"] = round(cars * (with_garage["GarageArea"] / with_garage["GarageCars"]).median())
        for c in ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]:
            if pd.isna(row[c]):
                row[c] = with_garage[c].mode().iloc[0]

    # A normal, arm's-length sale at the end of the data period
    row.update({"SaleCondition": "Normal", "SaleType": "WD", "YrSold": 2010, "MoSold": 6,
                "Id": 0, "SalePrice": 1.0})
    house = pd.DataFrame([row])[train.columns]
    X, _ = features_target(clean_ames(house))
    return X


def money(x):
    return f"${x:,.0f}"


model, train, q_by_cov = load_model()
counts = train["Neighborhood"].value_counts()

# ---------- Sidebar: the house ----------
st.sidebar.header("Describe the house")
nb_codes = sorted(counts.index, key=lambda c: NEIGHBORHOODS.get(c, c))
nbhd = st.sidebar.selectbox("Neighborhood", nb_codes, index=nb_codes.index("NAmes"),
                            format_func=lambda c: f"{NEIGHBORHOODS.get(c, c)} ({counts[c]} sales)")
living = st.sidebar.slider("Above-ground living area (sq ft)", 500, 4000, 1500, step=50)
qual = st.sidebar.slider("Overall quality (1 = very poor, 10 = very excellent)", 1, 10, 6)
year = st.sidebar.slider("Year built", 1880, 2010, 1975)
bsmt = st.sidebar.slider("Basement area (sq ft, 0 = no basement)", 0, 3000, 1000, step=50)
cars = st.sidebar.select_slider("Garage size (cars)", options=[0, 1, 2, 3, 4], value=2)
baths = st.sidebar.select_slider("Full bathrooms above ground", options=[0, 1, 2, 3, 4], value=2)

st.sidebar.header("Settings")
cov = st.sidebar.radio("How sure should the range be?", [0.90, 0.80],
                       format_func=lambda c: f"{c:.0%} range", horizontal=True)
asking = st.sidebar.number_input("Asking price or offer to check (optional, $)", min_value=0,
                                 max_value=2_000_000, value=0, step=5000)

# ---------- Prediction ----------
X_house = build_house(train, nbhd, living, qual, year, bsmt, cars, baths)
log_pred = model.predict(X_house)[0]
q = q_by_cov[cov]
pred, lo, hi = np.exp(log_pred), np.exp(log_pred - q), np.exp(log_pred + q)

st.title("What should this Ames house sell for?")
st.caption("An estimate and a range for a normal sale in Ames, Iowa, based on 1,166 home sales "
           "from 2006 to 2010. Prices are in 2006–2010 dollars.")

c1, c2, c3 = st.columns(3)
c1.metric("Low end of range", money(lo))
c2.metric("Model estimate", money(pred))
c3.metric("High end of range", money(hi))
st.write(f"For houses like this one, the sale price landed inside a range this wide about "
         f"**{cov:.0%} of the time** for normal sales the model hadn't seen. The range runs from "
         f"{(1 - np.exp(-q)) * 100:.0f}% below to {(np.exp(q) - 1) * 100:.0f}% above the estimate.")

if asking > 0:
    gap = (asking - pred) / pred * 100
    if asking > hi:
        st.error(f"**{money(asking)} is above the {cov:.0%} range** ({gap:+.0f}% vs. the estimate). "
                 "Comparable houses rarely sold this high, so this looks overpriced unless the house "
                 "has something the inputs don't capture.")
    elif asking < lo:
        st.success(f"**{money(asking)} is below the {cov:.0%} range** ({gap:+.0f}% vs. the estimate). "
                   "That's low for a house like this. Worth checking why: condition, a quick sale, "
                   "or something the model doesn't see.")
    else:
        st.info(f"**{money(asking)} is inside the {cov:.0%} range** ({gap:+.0f}% vs. the estimate). "
                "The model can't tell whether this is high or low; the gap is within its normal error.")

# ---------- Warnings ----------
_, pool = typical_house(train, nbhd)
notes = []
if counts[nbhd] < 15:
    n_sales = f"{counts[nbhd]} sale" + ("" if counts[nbhd] == 1 else "s")
    notes.append(f"Only {n_sales} from {NEIGHBORHOODS.get(nbhd, nbhd)} {'is' if counts[nbhd] == 1 else 'are'} in the data, "
                 "so this estimate is less reliable than the range suggests.")
if not (pool["GrLivArea"].min() <= living <= pool["GrLivArea"].max()):
    notes.append("This living area is outside what sold in this neighborhood, so the model is extrapolating.")
if not (pool["YearBuilt"].min() <= year <= pool["YearBuilt"].max()):
    notes.append("No house built in this year sold in this neighborhood, so the model is extrapolating.")
if not (pool["OverallQual"].min() <= qual <= pool["OverallQual"].max()):
    notes.append("No house with this quality rating sold in this neighborhood, so the model is extrapolating.")
for n in notes:
    st.warning(n)

# ---------- Chart: range vs. comparable sales ----------
st.subheader("How the range compares with houses that sold")
comps = pool[pool["GrLivArea"].between(living * 0.75, living * 1.25)]
label = f"{NEIGHBORHOODS.get(nbhd, nbhd)}, {living * 0.75:,.0f}–{living * 1.25:,.0f} sq ft"
if len(comps) < 8:
    comps = pool
    label = f"all of {NEIGHBORHOODS.get(nbhd, nbhd)}"

fig, ax = plt.subplots(figsize=(9, 3.6))
values = comps["SalePrice"]
bins = np.linspace(min(values.min(), lo) * 0.95, max(values.max(), hi, asking or 0) * 1.05, 30)
ax.hist(values, bins=bins, color="#a0aec0", edgecolor="white", label=f"Sold: {label} (n={len(comps)})")
ax.axvspan(lo, hi, color="#2b6cb0", alpha=0.15, label=f"{cov:.0%} range for this house")
ax.axvline(pred, color="#2b6cb0", lw=2, label="Model estimate")
if asking > 0:
    ax.axvline(asking, color="#c05621", lw=2, ls="--", label="Asking price / offer")
ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax.set_ylabel("Number of sales")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper right")
plt.tight_layout()
st.pyplot(fig)
st.caption("Comparable sales differ from this house in quality, age and other features, "
           "which is why the model's range can sit away from the middle of the bars.")

# ---------- About ----------
with st.expander("How this works and when not to trust it"):
    results_path = ROOT / "results.json"
    if results_path.exists():
        r = json.loads(results_path.read_text())["test"]
        st.write(f"On 292 held-out sales, the model's typical (median) miss was "
                 f"{r['Median % error']['estimate']:.1f}% of the sale price, and its RMSE was "
                 f"{money(r['RMSE ($)']['estimate'])} (95% interval {money(r['RMSE ($)']['ci_low'])} "
                 f"to {money(r['RMSE ($)']['ci_high'])}).")
    st.markdown(
        "- **Model:** Ridge regression on log sale price, using all 79 house features. "
        "Features you don't set here are filled with the typical values for the neighborhood.\n"
        "- **Range:** split-conformal prediction interval from cross-validated errors. On held-out "
        "normal sales, the 90% range caught 90% of prices; across all sales it caught 86%.\n"
        "- **This is a prediction, not a cause:** the model doesn't say adding a bathroom *would* "
        "raise the price by a given amount.\n"
        "- **Don't use it for:** foreclosures, family sales or unfinished new houses (their prices were "
        "much harder to predict), very large or very expensive houses, or today's dollars without "
        "adjusting for price changes since 2010.\n"
        "- Source: De Cock (2011), *Journal of Statistics Education*, via Kaggle's House Prices competition."
    )

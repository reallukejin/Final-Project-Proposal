"""Shared code for the Ames house-price project.

Used by notebooks/02_modeling.ipynb and app.py, so the dashboard runs
exactly the model that was evaluated in the notebook.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# Columns where NA means "the house doesn't have this" (from data_description.txt)
STRUCTURAL_CAT = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
                  "GarageType", "GarageFinish", "GarageQual", "GarageCond"]
BSMT_CAT = ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]
STRUCTURAL_NUM = ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
                  "BsmtFullBath", "BsmtHalfBath", "GarageCars", "GarageArea"]


def clean_ames(data):
    """Row-by-row fills decided in the EDA, plus a few simple derived features.

    Nothing here learns from other rows, so it is safe to apply to any data,
    including the test set. Learned fills (LotFrontage, Electrical) happen
    inside the pipeline.
    """
    d = data.copy()

    # Basement fields: "None" only when the house has no basement
    has_bsmt = d["TotalBsmtSF"].fillna(0) > 0
    for c in BSMT_CAT:
        d[c] = d[c].mask(~has_bsmt & d[c].isna(), "None")

    for c in STRUCTURAL_CAT:
        d[c] = d[c].fillna("None")
    for c in STRUCTURAL_NUM:
        d[c] = d[c].fillna(0)

    # pandas reads the text "None" in MasVnrType as missing; it means no veneer
    d["MasVnrType"] = d["MasVnrType"].fillna("None")
    d["MasVnrArea"] = d["MasVnrArea"].fillna(0)

    # Redundant with YearBuilt, and can't be filled sensibly when there's no garage
    d = d.drop(columns=["GarageYrBlt"], errors="ignore")

    # A house-type code, not a quantity
    d["MSSubClass"] = d["MSSubClass"].astype(str)

    # Simple derived features
    d["TotalSF"] = d["TotalBsmtSF"] + d["1stFlrSF"] + d["2ndFlrSF"]
    d["HouseAge"] = (d["YrSold"] - d["YearBuilt"]).clip(lower=0)
    d["YearsSinceRemodel"] = (d["YrSold"] - d["YearRemodAdd"]).clip(lower=0)
    d["TotalBaths"] = (d["FullBath"] + 0.5 * d["HalfBath"]
                       + d["BsmtFullBath"] + 0.5 * d["BsmtHalfBath"])
    return d


def remove_training_outliers(train):
    """Drop the huge, cheap Partial sales flagged in the EDA. Training data only."""
    mask = (train["GrLivArea"] > 4000) & (train["SalePrice"] < 300_000)
    return train.loc[~mask].reset_index(drop=True), train.loc[mask, "Id"].tolist()


class NeighborhoodMedianImputer(BaseEstimator, TransformerMixin):
    """Fill LotFrontage with the neighborhood median learned from the training data."""

    def __init__(self, column="LotFrontage", group="Neighborhood"):
        self.column = column
        self.group = group

    def fit(self, X, y=None):
        self.medians_ = X.groupby(self.group)[self.column].median()
        self.overall_ = X[self.column].median()
        return self

    def transform(self, X):
        X = X.copy()
        fill = X[self.group].map(self.medians_).fillna(self.overall_)
        X[self.column] = X[self.column].fillna(fill)
        return X


def split_columns(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return num, cat


def make_preprocessor(X, scale):
    num, cat = split_columns(X)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat),
    ])


def make_ridge(X, alpha=10.0):
    return Pipeline([
        ("lotfrontage", NeighborhoodMedianImputer()),
        ("prep", make_preprocessor(X, scale=True)),
        ("model", Ridge(alpha=alpha)),
    ])


def make_forest(X, max_features=0.33, n_estimators=500):
    return Pipeline([
        ("lotfrontage", NeighborhoodMedianImputer()),
        ("prep", make_preprocessor(X, scale=False)),
        ("model", RandomForestRegressor(n_estimators=n_estimators,
                                        max_features=max_features,
                                        random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def features_target(df):
    """Split a cleaned frame into features (no Id) and log sale price."""
    X = df.drop(columns=["Id", "SalePrice"])
    y = np.log(df["SalePrice"])
    return X, y


def conformal_quantile(abs_residuals, coverage):
    """Split-conformal quantile with the finite-sample correction."""
    r = np.sort(np.asarray(abs_residuals))
    n = len(r)
    k = int(np.ceil((n + 1) * coverage)) - 1
    return r[min(k, n - 1)]

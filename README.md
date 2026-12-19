# What should this Ames house sell for?

A price estimate with an honest range for houses in Ames, Iowa, built for a buyer, seller or agent who wants to know whether a listing is priced fairly.

**Live dashboard:** [final-project-proposal.streamlit.app](https://final-project-proposal-wyvulrcxucrvpzx6zuyobz.streamlit.app)
**3-minute video:** [Watch on YouTube](https://youtu.be/DVGAvyCgcXE)
**Author:** Luke Jin, ECON 3916 (Northeastern University), Fall 2026

## The question

Can I predict what a house in Ames sells for based on its features, and is the prediction good enough that a buyer or seller could actually use it?

This is a prediction question, not a causal one. The model learns which features go along with higher prices; it does not say that adding a bathroom causes the price to rise by some amount.

## The answer

| Result on 292 held-out sales | |
|---|---|
| Model | Ridge regression on log(sale price), alpha = 30 |
| RMSE | $22,146 (95% bootstrap interval $18,720 to $25,679) |
| Typical (median) miss | 6.4% of the sale price |
| R² (log scale) | 0.91 (95% interval 0.88 to 0.94) |
| 90% price range | about −15% / +17% around the estimate |
| Range coverage | 90% of normal sales, 86% of all sales |

Ridge beat a random forest in every cross-validation fold and on the test set (the forest was worse in 99% of bootstrap resamples). Both cut the error of a neighborhood-only guess by more than half.

**What it's good for:** flagging a listing priced well outside the range, more than about 17% above or 15% below the estimate for a normal sale. **What it can't do:** settle smaller gaps, or price foreclosures, family sales and unfinished new houses, which it predicts much less reliably.

## Data

The [Ames Housing dataset](https://jse.amstat.org/v19n3/decock.pdf) (De Cock, 2011, *Journal of Statistics Education*): 1,460 home sales in Ames from 2006 to 2010, 79 features each, compiled from the Ames City Assessor's Office. I use the training file from Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition, saved here as `data/train.csv`. Kaggle's own test file has no sale prices, so my test set is a fixed 20% of these 1,460 sales.

## Reproduce the headline number

```
git clone https://github.com/reallukejin/Final-Project-Proposal.git
cd Final-Project-Proposal
pip install -r requirements.txt jupyter
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
```

The test RMSE of $22,146 appears in section 5 of `notebooks/02_modeling.ipynb` and in `results.json`. Every split, model and bootstrap uses `random_state=42`, so the numbers come out the same each run. The modeling notebook takes about 3 minutes, mostly for the random forest. Both notebooks also run in Google Colab (the modeling notebook clones this repo if it can't find `ames_model.py`).

Run the dashboard locally:

```
streamlit run app.py
```

## Repository structure

```
├── app.py                    Streamlit dashboard
├── ames_model.py             Cleaning, pipelines and interval code shared by the notebook and the app
├── data/train.csv            Kaggle training file (1,460 sales)
├── notebooks/
│   ├── 01_eda.ipynb          Distributions, missing values, outliers (6 figures)
│   └── 02_modeling.ipynb     Tuning, model comparison, test evaluation, prediction intervals
├── figures/                  Figures saved by the modeling notebook
├── results.json              Headline metrics written by the modeling notebook
└── requirements.txt          Pinned package versions
```

## How it works

1. **Split first.** 80% of sales for training, 20% held out and used once, at the end.
2. **Clean.** Most missing values mean "the house doesn't have this" (no pool, no garage) and are filled with "None" or 0. Truly missing values (LotFrontage, one Electrical) are filled inside the pipeline from training data only. Two huge, cheap, unfinished-house sales are dropped from training.
3. **Model.** Ridge regression on log price with scaled numeric features and one-hot encoded categories, compared with a random forest. Settings chosen by 5-fold cross-validation.
4. **Evaluate.** Test-set metrics with 95% intervals from 2,000 bootstrap resamples.
5. **Range.** Split-conformal prediction intervals: the size of error that 90% of cross-validated predictions stayed under, applied on the log scale so the range is a percentage of the price.

The dashboard trains this same model at startup from `data/train.csv`, so it always matches the notebook.

## When the model would fail

- **Prices have changed since 2010.** Dollar figures need adjusting before use today, and the relationships themselves may have shifted (for example, if some neighborhoods have changed).
- **Unusual houses or sales.** Very large or expensive houses, neighborhoods with only a few sales, and non-standard sales get less reliable estimates; the dashboard warns about the first two.

**What to monitor:** the share of new normal sales that land inside the 90% range. If it drops well below 90%, the model needs re-training on recent sales.

## Q&A

Questions and answers are in the [Issues tab](https://github.com/reallukejin/Final-Project-Proposal/issues).

## Deploying the dashboard

On [Streamlit Community Cloud](https://share.streamlit.io/): New app → this repository → branch `main` → main file `app.py` → under Advanced settings choose Python 3.12 → Deploy.

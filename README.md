# ESG Risk and Short-Term Stock Return Prediction

This repository contains a data science research project on whether publicly available ESG risk scores improve 6-month stock return prediction for S&P 500 companies.

The project compares ESG-only, traditional-only, and ESG-enhanced predictors using linear models and machine learning models. The main conclusion is deliberately cautious: open-source ESG risk scores do not provide robust incremental short-term predictive power beyond momentum, volatility, and sector controls in this sample.

## Research Question

Do publicly available ESG risk scores add incremental predictive value for 6-month S&P 500 stock returns after controlling for traditional market predictors?

## Key Results

- Sample: 400 S&P 500 companies.
- Target variable: future 6-month excess return relative to the S&P 500.
- Traditional predictors: past 12-month return, past 6-month return, 2023 volatility, and sector controls.
- ESG predictors: total ESG risk, environmental risk, social risk, governance risk, controversy score, and ESG percentile.
- Main finding: ESG-enhanced models do not consistently outperform traditional-only models.
- Strongest short-term signal: past 12-month return and sector information.
- Robustness checks: sector-neutral ESG tests, sector-adjusted correlations, bootstrap portfolio inference, permutation tests for IC and Rank IC, and outlier influence analysis.

## Repository Structure

```text
.
├── src/
│   └── esg_stock_prediction.py
├── report/
│   └── Final_Report.pdf
├── data_raw/
│   └── original input datasets
├── data_processed/
│   └── cleaned and merged project datasets
├── tables/
│   └── empirical output tables
├── figures/
│   └── project charts
├── requirements.txt
└── README.md
```

The final written report is available at:

```text
report/Final_Report.pdf
```

## How To Run

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full analysis:

```bash
python src/esg_stock_prediction.py
```

The script saves reproducible outputs into:

```text
github_outputs/tables/
github_outputs/figures/
```

For a faster smoke test, reduce the number of bootstrap and permutation iterations:

```bash
python src/esg_stock_prediction.py --n-bootstrap 500 --n-permutations 500
```

## Methodology

The empirical design is a cross-sectional prediction exercise. The model uses company-level ESG and market variables observed before the 2024 prediction window, then evaluates whether these variables can predict future 6-month excess returns.

The project compares three feature sets:

1. ESG-only predictors.
2. Traditional predictors: momentum, volatility, and sector controls.
3. Full predictors: ESG plus traditional variables.

The main evaluation metrics are RMSE, MAE, out-of-sample R-squared, Pearson information coefficient, Rank IC, and top-minus-bottom portfolio spread.

## Main Interpretation

The results do not imply that ESG is irrelevant. Instead, they suggest that ESG risk scores are weak as a simple short-term stock-selection signal over a 6-month horizon. ESG information may matter more for long-term risk, cost of capital, regulation, downside exposure, and corporate resilience.

## Suggested GitHub Description

Short repository description:

```text
Machine learning project testing whether ESG risk scores improve 6-month S&P 500 stock return prediction beyond momentum, volatility, and sector controls.
```

Topics:

```text
esg, machine-learning, finance, asset-pricing, stock-returns, python, xgboost, lasso, quantitative-finance
```

## Author

Sofiia Bogdan

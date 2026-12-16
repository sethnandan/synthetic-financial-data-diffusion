# Diffusion Models for Synthetic Financial Tabular Data

Generating realistic, privacy-preserving synthetic credit data with **TabSyn**, a latent diffusion model for mixed-type tables, and testing it in two settings that matter to financial institutions: data held in separate pieces, as in a multi-institution consortium, and records with realistic missing values.

Team project with **Genie Zhang** and **Zipeng Liu**, in collaboration with the **European Central Bank (ECB)**, Columbia University, Spring 2026.

## Why synthetic data

Financial institutions hold valuable tabular data (credit, payments, fraud) but cannot share it freely under privacy rules such as GDPR. Good synthetic data keeps the statistical structure (**fidelity**), stays useful for downstream models (**utility**) and does not copy real records (**privacy**).

## What's here

| Notebook | What it does |
|---|---|
| [`tabsyn_credit_default.ipynb`](notebooks/tabsyn_credit_default.ipynb) | End-to-end TabSyn training (VAE, then latent diffusion) on the UCI Credit Default dataset, then fidelity, utility and privacy evaluation |
| [`tabsyn_batch_experiment.ipynb`](notebooks/tabsyn_batch_experiment.ipynb) | Federated-style study: split the training data into 10 random batches, train TabSyn on each separately, pool the synthetic outputs and evaluate against full-data training |
| [`mnar_generation.ipynb`](notebooks/mnar_generation.ipynb) | Introduces realistic **Missing Not At Random** gaps into the complete UCI data, producing a ground-truth / masked pair for benchmarking imputation models such as TabImpute |

## Results: TabSyn on UCI Credit Default

| | Full data | 10 batches, pooled |
|---|---|---|
| Column shapes (fidelity) | 98.98% | 97.52% |
| Column pair trends (fidelity) | 99.52% | 98.32% |
| AUROC, XGBoost trained on synthetic, tested on real (utility) | 0.758 | 0.752 |
| Binary F1 (utility) | 0.461 | 0.434 |
| DCR score (privacy) | 0.903 | 0.899 |

Splitting the data costs only a little fidelity and utility, and privacy is essentially unchanged. In the wider team comparison, TabSyn held up better under batching than TabDiff (+0.033 weighted F1, +0.024 AUROC at the same DCR), and both kept far more utility than FinDiff with differential privacy, which gave up most of its F1 for its privacy guarantee. The pooled batch run used 9 of the 10 batches.

DCR is the share of synthetic rows closer to the training set than to a held-out set, so 0.5 is ideal. The high values for every model may reflect this dataset more than the models, and a membership-inference audit would be a stronger test.

## MNAR missingness design

The UCI data is complete, so to benchmark imputation we delete values in a way that mimics real credit records, where struggling borrowers are the ones with gaps.

1. Rank features by importance for default with a random forest (cross-checked against XGBoost) and keep those above 5% importance.
2. Fit a logistic regression of default on the standardized features. Its fitted probability $\hat p_i$ serves as each borrower's propensity to have incomplete records.
3. Rescale to a 5% target rate, $p_i = 0.05 \, \hat p_i / \bar{\hat p}$, and delete each of the six payment amounts (`PAY_AMT1` to `PAY_AMT6`) independently with probability $p_i$. This gives patchy, cell-level gaps within a row.

| | Value |
|---|---|
| Overall missing rate | 4.93% (6,213 of 126,000 cells) |
| $P(\text{missing} \mid \text{default})$ | 7.6% |
| $P(\text{missing} \mid \text{no default})$ | 4.3% |
| Ratio | 1.79× |

Defaulters are 1.8 times as likely to have missing payments, which is what makes the gaps "not at random".

## Data

[`data/credit_full.csv`](data/credit_full.csv) (21,000 borrowers, complete) and [`data/credit_mnar.csv`](data/credit_mnar.csv) (the same rows with MNAR gaps) are derived from the public [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) dataset (Yeh, 2009; CC BY 4.0): 23 features covering credit limit, demographics, six months of repayment status, bill amounts and payments, and a default flag.

## Running it

The TabSyn notebooks are written for Google Colab with a GPU. They clone the [TabSyn repository](https://github.com/amazon-science/tabsyn), install its dependencies and save checkpoints to Google Drive. The MNAR notebook runs locally:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib
jupyter notebook notebooks/mnar_generation.ipynb
```

## Team

Nandan Seth, Genie Zhang, Zipeng Liu

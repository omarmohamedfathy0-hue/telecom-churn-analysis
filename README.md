# Telecom churn analysis

Would a retention team with capacity for 500 calls reach more customers who churned by ranking subscribers by model score?

**The difference was small.** The highest-scoring 500 accounts included 142 churners. A random sample of the same size would contain about 137 on average. The team should validate the difference on a later cohort before using these scores to allocate calls.

## Results on the training exercise

| Measure | Result |
|---|---:|
| Customers retained for analysis | 4,996 |
| Churners | 1,364 (27.30%) |
| Average precision | 0.2819 |
| ROC AUC | 0.5143 |

| Share contacted | Accounts | Churners reached | Precision | Recall |
|---|---:|---:|---:|---:|
| 5% | 250 | 74 | 29.60% | 5.43% |
| 10% | 500 | 142 | 28.40% | 10.41% |
| 20% | 1,000 | 289 | 28.90% | 21.19% |

Two-year contracts had a churn rate of 29.36% across 1,032 subscribers. The rate was 26.74% for 2,678 month-to-month subscribers. These descriptive numbers cannot explain why customers left.

## Data quality

The input contained 5,050 rows. After normalizing the selected fields, the pipeline removed 46 duplicates and excluded eight remaining records for four customer IDs with conflicting histories. The retained cohort had 30 missing tenure values, 50 missing total charges and 20 missing payment methods. Twenty monthly charges fell outside the 1.5 × IQR fences. The analysis retains those observations because unusually high charges may be valid.

Use a local copy of the telecom exercise CSV with a header, a stable `CustomerID` and a `Churn` label of `Yes` or `No`.

- Numeric fields include `Tenure`, `MonthlyCharges` and `TotalCharges`.
- Categorical fields include `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling` and `PaymentMethod`.

## Reproduce the analysis

Use Python 3.12 in a clean virtual environment. The original CSV stays local. The seven tests use synthetic records and can run without that file.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python churn.py data/telecom_churn.csv --output runs/metrics.json
```

Compare the generated report with [the saved run](reports/metrics.json). It includes the cleaning audit, numeric quartiles, segment counts and eight outreach budgets.

## Evaluation design

Each customer appears once. Five shuffled, stratified folds (seed 42) produce one held-out score per customer. Each fold learns its own numeric medians, standardization and one-hot encoding. Missing categories receive a separate value. Logistic regression uses only the listed features.

Precision measures the share of contacted customers who churned. Recall measures the share of all churners reached. Lift divides precision by cohort prevalence. Segment tables omit groups smaller than 20 customers, and the report excludes customer identifiers and individual predictions.

The exercise provides a single snapshot. Future performance needs a dated holdout, and the effect of outreach needs a controlled experiment.

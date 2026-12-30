"""Assess churn ranking and customer segments without exporting customer records."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ['Tenure', 'MonthlyCharges', 'TotalCharges']
CATEGORICAL = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod']
SEGMENTS = ['Contract', 'InternetService', 'PaymentMethod']
FEATURES = NUMERIC + CATEGORICAL
LABELS = {'No': 0, 'Yes': 1}


def clean(source):
    """Exclude ambiguous customer histories before splitting. No statistics are fitted here."""
    fields = ['CustomerID', 'Churn', *FEATURES]
    missing = set(fields) - set(source)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    df = source.loc[:, fields].copy()
    df['CustomerID'] = df.CustomerID.astype('string').str.strip()
    if df.CustomerID.fillna('').eq('').any():
        raise ValueError('Missing customer ID')
    df['Churn'] = df.Churn.map(LABELS)
    if df.Churn.isna().any():
        raise ValueError('Unexpected churn label')
    for name in NUMERIC:
        value = df[name].astype('string').str.strip()
        df[name] = pd.to_numeric(value, errors='coerce').astype(float).replace([np.inf, -np.inf], np.nan)
    for name in CATEGORICAL:
        value = df[name].astype('string').str.strip().replace('', pd.NA)
        df[name] = value.astype(object).where(value.notna(), np.nan)
    unique = df.drop_duplicates()
    conflicts = unique.CustomerID.duplicated(keep=False)
    kept = unique.loc[~conflicts].reset_index(drop=True)
    audit = dict(source_rows=len(source), duplicate_rows=len(df) - len(unique),
                 conflicting_ids=int(unique.loc[conflicts, 'CustomerID'].nunique()),
                 excluded_records=int(conflicts.sum()), customers=len(kept),
                 missing={k: int(kept[k].isna().sum()) for k in FEATURES if kept[k].isna().any()})
    return kept, audit


def profile(df):
    """Summarize the retained cohort. Descriptive statistics never enter training."""
    summary = {}
    for field in NUMERIC:
        observed = df[field].dropna()
        if observed.empty:
            continue
        q1, median, q3 = observed.quantile([.25, .5, .75])
        margin = 1.5 * (q3 - q1)
        summary[field] = dict(observed=len(observed), q1=q1, median=median, q3=q3,
                              outside_fences=int((~observed.between(q1 - margin, q3 + margin)).sum()))
    return summary


def make_model():
    numeric = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    categories = make_pipeline(SimpleImputer(strategy='constant', fill_value='Missing'),
                               OneHotEncoder(handle_unknown='ignore'))
    prep = ColumnTransformer([('numbers', numeric, NUMERIC), ('categories', categories, CATEGORICAL)])
    return make_pipeline(prep, LogisticRegression(max_iter=1000, random_state=42))


def evaluate(source):
    df, audit = clean(source)
    y = df.Churn.to_numpy()
    if len(y) < 10 or min(np.bincount(y, minlength=2)) < 5:
        raise ValueError('Each class must contain at least five customers')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_predict(make_model(), df[FEATURES], y, cv=cv, method='predict_proba')[:, 1]
    order = np.argsort(-scores, kind='stable')
    queues = []
    for percent in (5, 10, 15, 20, 25, 30, 40, 50):
        count = int(np.ceil(len(y) * percent / 100))
        hits = int(y[order[:count]].sum())
        queues.append(dict(percent=percent, contacted=count, churned=hits,
                           precision=hits / count, recall=hits / int(y.sum()),
                           random_expected=float(count * y.mean()),
                           lift=float(hits / (count * y.mean()))))
    groups = {}
    for field in SEGMENTS:
        groups[field] = {('Missing' if pd.isna(key) else str(key)): dict(customers=len(g), churned=int(g.Churn.sum()),
                                        rate=float(g.Churn.mean()))
                         for key, g in df.groupby(field, dropna=False) if len(g) >= 20}
    return dict(audit=audit, numeric_profile=profile(df), churned=int(y.sum()), prevalence=float(y.mean()),
                average_precision=float(average_precision_score(y, scores)),
                roc_auc=float(roc_auc_score(y, scores)), queues=queues, segments=groups)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, default=Path('runs/metrics.json'))
    args = parser.parse_args()
    result = evaluate(pd.read_csv(args.csv, dtype={'CustomerID': 'string'}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f"Customers {result['audit']['customers']:,} | Average precision {result['average_precision']:.4f}")

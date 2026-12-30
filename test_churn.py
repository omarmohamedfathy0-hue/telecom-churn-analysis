import unittest

import numpy as np
import pandas as pd

from churn import CATEGORICAL, FEATURES, LABELS, NUMERIC, clean, evaluate, make_model


def sample():
    n = 60
    data = {field: np.arange(n) % 7 for field in NUMERIC}
    data.update({field: ['one', 'two', 'three'] * 20 for field in CATEGORICAL})
    data['Churn'] = list(LABELS) * 30
    data['CustomerID'] = [f'test-{i}' for i in range(n)]
    return pd.DataFrame(data)


class ChurnTests(unittest.TestCase):
    def test_ids_and_label_validation(self):
        df = sample()
        self.assertNotIn('CustomerID', FEATURES)
        self.assertNotIn('Churn', FEATURES)
        self.assertNotIn('DaySinceLastOrder', FEATURES)
        for name in ['CustomerID', 'Churn']:
            with self.assertRaises(ValueError):
                clean(df.assign(**{name: ''}))
        with self.assertRaises(ValueError):
            evaluate(df.iloc[:5])

    def test_repeated_customer(self):
        df = sample()
        changed = df.iloc[[1]].assign(**{NUMERIC[0]: 999})
        result, audit = clean(pd.concat([df, df.iloc[[0]], changed]))
        self.assertEqual((audit['duplicate_rows'], audit['conflicting_ids'], len(result)), (1, 1, 59))
        self.assertTrue(result.CustomerID.is_unique)

    def test_parsing(self):
        df = sample()
        field = 'TotalCharges'
        df[field] = df[field].astype(str)
        df.loc[0, field] = ' 14.5 '
        df.loc[1, field] = 'bad'
        result, _ = clean(df)
        self.assertAlmostEqual(result.loc[0, field], 14.5)
        self.assertTrue(np.isnan(result.loc[1, field]))

    def test_unseen_category_and_missing_values(self):
        df, _ = clean(sample())
        model = make_model().fit(df[FEATURES], df.Churn)
        probe = df.iloc[:1].copy()
        probe[CATEGORICAL[0]] = 'new'
        probe[NUMERIC[0]] = np.nan
        self.assertTrue(np.isfinite(model.predict_proba(probe[FEATURES])).all())

    def test_ranking(self):
        result = evaluate(sample())
        self.assertEqual(result['churned'], 30)
        self.assertEqual(result['queues'][1]['contacted'], 6)
        hits = [q['churned'] for q in result['queues']]
        self.assertEqual(hits, sorted(hits))
        self.assertEqual(result, evaluate(sample()))

    def test_missing_fields_and_labels(self):
        with self.assertRaisesRegex(ValueError, 'Missing columns'):
            clean(sample().drop(columns=[NUMERIC[0]]))
        with self.assertRaisesRegex(ValueError, 'five customers'):
            evaluate(sample().assign(Churn=next(iter(LABELS))))
        with self.assertRaisesRegex(ValueError, 'Missing customer ID'):
            clean(sample().assign(CustomerID='  '))

    def test_report_invariants(self):
        import json

        df = sample()
        df.loc[0, NUMERIC[0]] = 999
        df.loc[0, CATEGORICAL[0]] = 'rare-group'
        result = evaluate(df)
        raw = json.dumps(result, allow_nan=False)
        self.assertNotIn('test-0', raw)
        self.assertNotIn('rare-group', raw)
        self.assertEqual(result['numeric_profile'][NUMERIC[0]]['outside_fences'], 1)
        for q in result['queues']:
            self.assertAlmostEqual(q['lift'], q['precision'] / result['prevalence'])
            self.assertAlmostEqual(q['random_expected'], q['contacted'] * result['prevalence'])
            self.assertAlmostEqual(q['recall'], q['churned'] / result['churned'])

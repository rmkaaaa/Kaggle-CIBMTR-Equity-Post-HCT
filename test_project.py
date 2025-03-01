import unittest

import pandas as pd
import train as t


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(dict(efs=[1, 0, 1], efs_time=[1, 2, 3]))

    def test_direction(self):
        self.assertEqual(t.concordance(self.df, [3, 2, 1]), 1)

    def test_ties(self):
        self.assertEqual(t.concordance(self.df, [1, 1, 1]), .5)

    def test_censor(self):
        self.assertEqual(t.concordance(self.df, [3, 1, 2]), 1)

    def test_equal_time(self):
        df = self.df.iloc[:2].assign(efs_time=1)
        self.assertEqual(t.concordance(df, [2, 1]), 1)

    def test_no_events(self):
        with self.assertRaises(ValueError):
            t.concordance(self.df.assign(efs=0), [1, 2, 3])

    def test_hazard(self):
        self.assertAlmostEqual(t.hazard(self.df).iloc[-1], 4 / 3)

    def test_metric(self):
        self.assertAlmostEqual(t.metric(pd.Series([.6, .8])), .6)

    def test_features(self):
        df = self.df.assign(ID=1, age=10, race_group="g", ethnicity="e")
        self.assertEqual(list(t.features(df)), ["age"])

    def test_submission(self):
        result = pd.read_csv("submission.csv")
        self.assertTrue(result.ID.equals(t.read("test").ID))
        self.assertTrue(result.prediction.between(0, 1).all())

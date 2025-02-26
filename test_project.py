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

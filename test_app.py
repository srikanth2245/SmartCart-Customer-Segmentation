import unittest
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest
from engine import ROOT,assign,features

class TestSmartCart(unittest.TestCase):
    def test_batch(self):
        sample = pd.read_csv(ROOT/'example.csv')
        y = assign(sample,joblib.load(ROOT/'pipeline.joblib'))
        self.assertEqual(y.Segment.tolist(),['Deal buyers','Light shoppers','High spenders'])
        for bad in [sample.iloc[:0],sample.drop(columns='Deals'),sample.assign(Deals=-1),sample.assign(Visits=float('nan'))]:
            with self.assertRaises(ValueError):
                features(bad)

    def test_app(self):
        app = AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertEqual(app.success[0].value,'Deal buyers')
        app.radio[0].set_value('Full').run()
        self.assertFalse(app.exception)

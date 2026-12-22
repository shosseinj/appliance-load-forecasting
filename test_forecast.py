import unittest
from io import StringIO
import numpy as np
import pandas as pd
from prepare import aggregate
from forecast import load, features, evaluate, scores, MODELS, WEEK

class ForecastTests(unittest.TestCase):
    def test_truncate_partial_hours(self):
        data = pd.DataFrame({'date':pd.date_range('2016-01-01',periods=7,freq='10min'),
                             'Appliances':[10]*7})
        self.assertEqual(aggregate(StringIO(data.to_csv(index=False))).tolist(),[60])
        with self.assertRaises(ValueError):
            aggregate(StringIO(data.drop(1).to_csv(index=False)))

    def test_no_future_signal(self):
        y = load()
        changed = y.copy()
        changed.iloc[-20:] += 1000
        pd.testing.assert_frame_equal(features(y).loc[:y.index[-20]],
                                      features(changed).loc[:y.index[-20]])

    def test_reference_data(self):
        y = load()
        self.assertEqual(len(y),3289)
        self.assertEqual(y.iloc[0],330)
        self.assertTrue(y.index.is_unique)

    def test_rolling_origins(self):
        y = load()
        out = evaluate(y)
        self.assertTrue(out.index.equals(y.index[-4*WEEK:]))
        np.testing.assert_allclose(out.last_hour,y.shift(1).loc[out.index])
        self.assertTrue((out[MODELS]>=0).all().all())
        for _,week in out.groupby('fold'):
            history = y.loc[:week.index[0]].iloc[WEEK:-1]
            self.assertTrue((week.high_load == (week.actual>=history.quantile(.90))).all())
        self.assertAlmostEqual(scores(out).loc['last_hour','MAE_Wh'],196.503,places=3)

    def test_metric_units(self):
        df = pd.DataFrame({key:[2,4] for key in MODELS})
        df['actual'] = [2,6]
        df['high_load'] = [False,True]
        np.testing.assert_allclose(scores(df).iloc[0],[1,np.sqrt(2),2,-1])

if __name__ == '__main__':
    unittest.main()

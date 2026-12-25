import importlib
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

from scripts.corridors import assign, design, limit

Engine = importlib.import_module("carla_demo.05_feature_engine").CarlaFeatureEngine


class Contracts(unittest.TestCase):
    def test_purge(self):
        df = pd.DataFrame(dict(site=["I294"]*5, run=[5,35,38,5,36], track=[1,1,1,2,2]))
        assign(df)
        self.assertEqual(df.split.tolist(), ["purged","purged","test","purged","val"])

    def test_limit(self):
        y = limit(np.full((1,30,2), 100.), np.zeros((1,2)))
        v = np.diff(y, axis=1, prepend=np.zeros((1,1,2))) * 10
        dv = np.diff(v, axis=1, prepend=np.zeros((1,1,2)))
        self.assertLessEqual(np.linalg.norm(dv, axis=2).max(), .4000001)

    def test_velocity(self):
        _, v = design(np.stack([np.arange(30), np.zeros(30)], axis=1)[None])
        np.testing.assert_allclose(v, [[10, 0]])

    def test_live_window(self):
        e = Engine()
        with self.assertRaises(ValueError):
            e.model_history()
        for i in range(30):
            e.raw_history.append(dict(loc=SimpleNamespace(x=i, y=i/2)))
            e.feature_history.append(np.zeros(16))
        h = e.model_history()
        np.testing.assert_allclose(h[-1,:2], [10,-5])
        self.assertTrue(np.isnan(h[:,8:]).all())
        self.assertTrue(np.isnan(h[:6,4]).all())
        np.testing.assert_allclose(h[6:,4:8], 0)
        e.raw_history[-1] = e.raw_history[-2]
        self.assertTrue(np.isnan(e.model_history()[-1,5:7]).all())


    def test_raw_and_simulator_physical_channels(self):
        from scripts.raw_history import features
        rng = np.random.default_rng(8)
        xy = np.cumsum(rng.normal(size=(30,2)), axis=0)
        e = Engine()
        for x, y in xy:
            e.raw_history.append(dict(loc=SimpleNamespace(x=x, y=-y)))
            e.feature_history.append(np.zeros(16))
        sensor = np.zeros((1,30,8))
        raw = features(xy[None], sensor)[0]
        np.testing.assert_allclose(e.model_history()[:,:8], raw[:,:8], atol=1e-5, equal_nan=True)
        with self.assertRaises(ValueError):
            features(np.zeros((1,31,2)), sensor)

    def test_cadence_break(self):
        import tempfile
        from pathlib import Path
        from scripts.corridors import extract
        t = np.arange(120)/10
        t[30:] += .1
        df = pd.DataFrame(dict(id=7, time=t, xloc_kf=t, yloc_kf=t, run_index=5,
                               type_most_common="small-vehicle"))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"sample.csv"
            df.to_csv(file,index=False)
            blocks = list(extract(file,"I294"))
            self.assertEqual(len(blocks),1)
            self.assertAlmostEqual(blocks[0][0][-1],3.1)
            df.loc[2,"time"] = df.time.iloc[1]
            df.to_csv(file,index=False)
            with self.assertRaises(ValueError):
                list(extract(file,"I294"))

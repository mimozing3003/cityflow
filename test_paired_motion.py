import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from paired_motion import audit, constrain, run, windows


def tracks():
    return pd.DataFrame([
        (part, part+'01', 'car', part, i*.1, 0., float(i))
        for part in ('train', 'test') for i in range(60)
    ], columns='domain session vehicle split time_s x_m y_m'.split())


class MotionTests(unittest.TestCase):
    def test_turn_and_braking(self):
        from motion_features import telemetry
        yaw = np.array([175, 176, 177, 178, 179, -180])
        direction = np.column_stack((np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))))
        features = telemetry(direction * np.linspace(11, 10, 6)[:, None], -2*direction, yaw)
        np.testing.assert_allclose(features, [10, 0, 10, -2, -2, np.pi/18, np.pi/180, 0], atol=1e-9)

    def test_zigzag(self):
        p = np.stack((np.arange(1,31), .5*(-1.)**np.arange(30)), axis=1)[None]
        v = np.array([10.])
        self.assertTrue(audit(p, v)['curvature'][0])
        self.assertFalse(np.any(list(audit(constrain(p, v), v).values())))

    def test_stress(self):
        rng = np.random.default_rng(21)
        v = np.r_[0., .2, 45., rng.uniform(0, 45, 1000)]
        p = rng.normal(size=(len(v), 30, 2))*50
        fixed = constrain(p, v)
        self.assertFalse(np.any(list(audit(fixed, v).values())))
        np.testing.assert_array_equal(fixed[:2], 0.)

    def test_nan(self):
        with self.assertRaises(ValueError):
            constrain(np.full((1,30,2), np.nan), np.zeros(1))

    def test_overlap(self):
        with self.assertRaises(ValueError):
            list(windows(tracks().assign(session='same')))

    def test_cadence(self):
        frame = tracks()
        frame.loc[31:, 'time_s'] += .1
        self.assertEqual(len(list(windows(frame))), 1)
        frame.loc[1, 'time_s'] = 0.
        with self.assertRaises(ValueError):
            list(windows(frame))

    def test_future_isolation(self):
        data = tracks()
        before = list(windows(data))[-1][1]
        data.loc[90:, 'x_m'] = 99.
        after = list(windows(data))[-1][1]
        np.testing.assert_array_equal(before[:30], after[:30])
        self.assertFalse(np.array_equal(before[30:], after[30:]))

    def test_run(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder/'data.csv'
            tracks().to_csv(source, index=False)
            scores = run(source, folder/'result')
            self.assertEqual(len(scores), 4)
            self.assertLess(scores.FDE_m.max(), 1e-8)
            self.assertFalse(scores.violation.any())
            self.assertEqual(len(list((folder/'result').iterdir())), 5)


if __name__ == '__main__':
    unittest.main()

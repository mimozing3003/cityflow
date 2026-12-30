import unittest
import numpy as np
from model import design, predict, audit, features


class TestForecast(unittest.TestCase):
    def setUp(self):
        self.ridge = dict(mean=np.zeros(240), scale=np.ones(240),
                          coef=np.zeros((60,240)), intercept=np.zeros(60))
        self.args = self.ridge, np.zeros((10,60)), np.ones((40,60))

    def test_static(self):
        p = predict(np.ones((1,30,2)), *self.args)
        np.testing.assert_array_equal(p, 0)

    def test_constant_speed(self):
        h = np.array([[[k,0] for k in range(30)]], dtype=float)
        p = predict(h, *self.args)
        np.testing.assert_allclose(p[-1,0,:,0], np.arange(1,31))
        np.testing.assert_allclose(p[-1], p[0])

    def test_invariance_and_bounds(self):
        h = np.random.default_rng(42).normal(size=(20,30,2)).cumsum(axis=1)
        p = predict(h, *self.args)
        q = predict(h @ np.array([[0,1],[-1,0]]) + 100, *self.args)
        np.testing.assert_allclose(p, q, atol=1e-7)
        self.assertFalse(audit(p[-1], features(h)[1]).any())

    def test_future_rejected(self):
        with self.assertRaises(AssertionError):
            design(np.zeros((1,31,2)))

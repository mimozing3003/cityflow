import unittest
from unittest.mock import patch
import numpy as np
from braking import forecast
from motion import t, audit


class BrakingTests(unittest.TestCase):
    def check_speed(self, speed):
        h = np.zeros((1,30,2))
        h[0,1:,0] = np.cumsum(speed)/10
        base = np.zeros((5,1,30,2))
        base[:,:,:,0] = t*speed[-1]
        with patch('braking.online',return_value=base):
            result = forecast(h)
        np.testing.assert_array_equal(result[:-1],base)
        self.assertFalse(audit(result[-1],np.array([[float(speed[-1])]])).any())
        return result[-1,0,:,0]

    def test_sustained_braking(self):
        x = self.check_speed(6+.6*np.arange(28,-1,-1))
        np.testing.assert_allclose(x[9:],3,atol=1e-7)

    def test_cruise(self):
        np.testing.assert_allclose(self.check_speed(np.full(29,18.)),18*t[0])

    def test_single_speed_drop(self):
        x = self.check_speed(np.r_[np.full(28,10.),8.])
        self.assertAlmostEqual(x[-1],24.)

    def test_stopped(self):
        np.testing.assert_array_equal(self.check_speed(np.zeros(29)),0)

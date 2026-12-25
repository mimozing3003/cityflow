import unittest
import numpy as np
from scripts.longitudinal import project, violates


class ProjectionTests(unittest.TestCase):
    """Synthetic contract fixtures only."""
    def test_bounds_and_curves(self):
        t = np.arange(1,31)*.1
        for s in (0., .49, .5, 3., 12.):
            for a in (-20., 0., 20.):
                for side in (np.sin(t), t**2, np.random.default_rng(4).normal(size=30)):
                    path=np.stack([s*t+a*t**2/2,side],1)[None]
                    v=np.array([[s,0.]])
                    out=project(path,v)
                    self.assertFalse(violates(out,v)[0])
                    if s<.5:
                        self.assertTrue((out==0).all())
                    else:
                        np.testing.assert_allclose(out[0,:,1],side)
                        self.assertTrue((np.diff(out[0,:,0])>=-1e-8).all())
                        if a>0:
                            self.assertAlmostEqual(out[0,0,0],(s+.35)*.1)

    def test_new_history_releases_hold(self):
        path=np.ones((1,30,2))
        self.assertFalse(project(path,[[0,0]]).any())
        self.assertTrue(project(path,[[1,0]]).any())

    def test_incomplete_or_invalid(self):
        for path in (np.zeros((1,29,2)),np.full((1,30,2),np.nan)):
            with self.assertRaises(ValueError):
                project(path,[[1,0]])

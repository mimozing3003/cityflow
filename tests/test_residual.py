import unittest
from pathlib import Path
import numpy as np
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for the live predictor")
class ResidualContracts(unittest.TestCase):
    def setUp(self):
        from carla_demo.residual import ResidualGRU
        self.net = ResidualGRU()
        path = Path(__file__).parents[1]/"carla_demo"/"town10_residual.pt"
        self.net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.net.eval()

    def test_rest_cannot_drift(self):
        with torch.no_grad():
            out = self.net(torch.zeros(1,29,4))
        self.assertEqual(tuple(out.shape), (1,30,2))
        self.assertEqual(out.abs().max().item(),0)

    def test_axis_rotation_and_translation(self):
        from carla_demo.residual import prepare
        p = np.zeros((30,3))
        p[:,0] = np.arange(30)
        q = np.zeros_like(p)
        q[:,1] = p[:,0]+3
        q[:,0] = 7
        q[:,2] = 90
        a,b,_ = prepare(p)
        x,y,basis = prepare(q)
        np.testing.assert_allclose(a,x,atol=1e-6)
        np.testing.assert_allclose(b,y,atol=1e-6)
        np.testing.assert_allclose(y[-1]@basis.T,[0,30],atol=1e-6)

    def test_future_rejected(self):
        from carla_demo.residual import prepare
        with self.assertRaises(ValueError):
            prepare(np.zeros((31,3)))

    def test_correction_limit(self):
        x = torch.zeros(1,29,4)
        x[0,:,0] = .5
        with torch.no_grad():
            value = self.net(x)[0]
        bound = 5*(torch.arange(1,31)/10)**2/3
        self.assertTrue((value.abs()<=bound[:,None]+1e-6).all())

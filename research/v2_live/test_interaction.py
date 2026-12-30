import unittest
from unittest.mock import patch
from interaction import np, predict_scene, lead_state
from motion import t, audit


class TestScene(unittest.TestCase):
    def setUp(self):
        self.ego=np.column_stack([np.arange(120)-119,np.zeros(120)])
        self.cars=np.zeros((7,3,3))
        self.cars[:,:,0]=[15,9,-4]
        self.cars[:,1,1]=3.5
        self.base=np.zeros((6,1,30,2))
        self.base[:,:,:,0]=10*t

    def prediction(self):
        with patch('interaction.forecast',return_value=self.base.copy()):
            return predict_scene(self.ego,self.cars)

    def test_nearest_in_path(self):
        self.assertEqual(lead_state(self.ego,self.cars)[0],15)
        p,state=self.prediction()
        self.assertEqual(state,[True,True])
        self.assertLess(p[-1,0,-1,0],p[-2,0,-1,0])
        self.assertFalse(audit(p[-1],np.array([[10.]])).any())
        np.testing.assert_array_equal(p[:6],self.base)

    def test_adjacent_or_behind(self):
        self.cars[:,0,1]=3
        p,state=self.prediction()
        self.assertEqual(state,[False,False])
        np.testing.assert_allclose(p[-1],p[-2])

    def test_crossing(self):
        self.cars[:,0,1]=np.arange(-6,1)
        self.assertIsNone(lead_state(self.ego,self.cars))

    def test_matching_speed(self):
        self.cars[:,0,0]+=np.arange(-6,1)
        self.assertEqual(self.prediction()[1],[True,False])

    def test_recovery(self):
        velocity=np.r_[np.full(80,19.),np.zeros(29),np.arange(1,11)*.5]
        self.ego[:,0]=np.r_[0,np.cumsum(velocity)/10]
        self.cars[:,:,0]=-100
        self.base[:,:,:,0]=5*t
        p,_=self.prediction()
        self.assertGreater(p[-1,0,-1,0],15)
        self.assertFalse(audit(p[-1],np.array([[5.]])).any())

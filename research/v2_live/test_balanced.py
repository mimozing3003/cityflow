import unittest
from unittest.mock import patch
import numpy as np
from balanced import predict, inputs, infer
from motion import t, audit


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.cars=np.empty((7,0,2))
        self.empty=np.zeros((9,1,30,2))
        self.empty[:,:,:,0]=10*t

    def positions(self,speed):
        return np.stack([np.r_[0,np.cumsum(speed)*.1],np.zeros(len(speed)+1)],axis=1)

    def test_preserves_braking_path(self):
        xy=self.positions(np.r_[np.full(28,11.),10.])
        with patch('balanced.previous',return_value=(self.empty.copy(),[False,False])),patch('balanced.infer',return_value=np.zeros((1,30,2))):
            p,_=predict(xy,self.cars,None)
        np.testing.assert_allclose(p[-1],p[-2])
        np.testing.assert_array_equal(p[:-1],self.empty)

    def test_road_cruise(self):
        with patch('balanced.previous',return_value=(self.empty.copy(),[False,False])):
            p,_=predict(self.positions(np.full(29,10.)),self.cars,None,road_base=self.empty[0])
        np.testing.assert_allclose(p[-1],p[-2])

    def test_rotation(self):
        h=self.positions(np.linspace(0,17,119))
        x,_=inputs(h,self.cars)
        y,_=inputs(h@np.array([[0,1],[-1,0]])+24,self.cars)
        np.testing.assert_allclose(x,y,atol=1e-6)

    def test_tree_threshold(self):
        tree=dict(start=np.array([0]),left=np.array([1,-1,-1]),right=np.array([2,-1,-1]),
                  feature=np.array([0,-1,-1]),threshold=np.array([2.,0.,0.]),
                  value=np.tile(np.arange(3)[:,None],(1,60)))
        np.testing.assert_array_equal(infer(np.array([2.]),tree),1)
        np.testing.assert_array_equal(infer(np.array([2.1]),tree),2)

import unittest
from surprise import adjust, np, t
from motion import audit


class TestRisk(unittest.TestCase):
    def setUp(self):
        self.xy=np.column_stack([np.arange(-29,1)*1.8,np.zeros(30)])
        self.cars=np.zeros((7,0,2))
        self.cv=np.stack([18*t,0*t],axis=2)

    def test_high_speed(self):
        _,p,state=adjust(self.xy,self.cars,self.cv)
        self.assertEqual(state,[False,False])
        self.assertAlmostEqual(p[0,-1,0],54*.91)

    def test_road_no_vehicle(self):
        _,p,_=adjust(self.xy,self.cars,self.cv,True)
        np.testing.assert_allclose(p,self.cv)

    def test_closing_gap(self):
        lead=np.zeros((7,1,2))
        lead[:,0,0]=[8,9.5,11,12.5,13.8,15.1,16.4]
        off,on,state=adjust(self.xy,lead,self.cv,True)
        self.assertEqual(state,[True,True])
        self.assertLess(on[0,-1,0],off[0,-1,0])
        self.assertFalse(audit(on,np.array([[18.]])).any())

    def test_sharp_speed_loss(self):
        self.xy[-1,0]-=.08
        _,p,_=adjust(self.xy,self.cars,self.cv)
        self.assertLess(p[0,-1,0],40)
        self.assertFalse(audit(p,np.array([[17.2]])).any())

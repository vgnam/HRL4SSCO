"""Local checks for the WS-option environments. No training, no extra policies."""
import sys
import unittest
import numpy as np

from prepare_ws_tasks import SRC
from run_ws_sop import CalendarEnv, ObservedEnv, FeasibleWS

sys.path.insert(0,str(SRC))
from lexlaw.envs.dsr import Episode, make_network


class SOPTests(unittest.TestCase):
    def setUp(self):
        self.loc=np.array([[0.,1.],[2.,1.],[1.,2.],[3.,1.]])
        self.p=np.array([.9,.7,.8,.8])

    def test_calendar(self):
        env=CalendarEnv(self.loc,self.p,budget=2,T=3)
        np.random.seed(51)
        expected=self.p[1:]+.05*np.random.uniform(-1,1,3)
        np.random.seed(51)
        _,r,done=env.step([])
        self.assertFalse(done)
        self.assertEqual((env.t,env.remaining_budget,r),(2,2,0.))
        np.testing.assert_allclose(env.profit[1:],expected)
        env.step([1,2])
        _,_,done=env.step([])
        self.assertTrue(done)
        self.assertEqual((env.t,env.remaining_budget),(4,0))
        self.assertEqual(env.profit[[0,1,2]].tolist(),[0.,0.,0.])

    def test_nonempty_day_identical_to_author(self):
        a=ObservedEnv(self.loc,self.p,budget=3,T=2)
        b=CalendarEnv(self.loc,self.p,budget=3,T=2)
        for day,actions in enumerate(([2],[1,3])):
            np.random.seed(45+day)
            va=a.step(actions)
            np.random.seed(45+day)
            vb=b.step(actions)
            np.testing.assert_equal(va[0],vb[0])
            self.assertEqual(va[1:],vb[1:])

    def test_exploration(self):
        env=CalendarEnv(self.loc,self.p,budget=3,T=3)
        env.step([1])
        model=FeasibleWS(env)
        for _ in range(15):
            chosen=model.get_action(env.get_state(),env.get_context(),2,epsilon=1.)
            self.assertEqual(set(chosen),{2,3})


class DSRTests(unittest.TestCase):
    def test_aftershock_at_zero_based_seven(self):
        net=make_network(0)
        base=Episode(net,11,20,4)
        shock=Episode(net,11,20,4,aftershock=(7,.15))
        for _ in range(7):
            np.testing.assert_array_equal(base.up,shock.up)
            self.assertEqual(base.step([]),shock.step([]))
        self.assertTrue(shock.shocked)
        self.assertTrue((base.up & ~shock.up).any())
        self.assertEqual(shock.B,20)

    def test_quorum(self):
        net=make_network(1,'Q')
        self.assertTrue((net.true_quorum()==2).any())
        ep=Episode(net,42,20,4)
        self.assertEqual(len(ep.op()),300)
        ep.step(np.flatnonzero(~ep.up)[:4].tolist())
        self.assertEqual(ep.B,16)


if __name__=='__main__':
    unittest.main()

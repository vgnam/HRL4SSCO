"""Small, independent CPU checks. Run with python test_direct_ar.py."""
import unittest
import numpy as np
import torch
from direct_ar import DirectAR, Graph, State


class TestDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = DirectAR.load()
        cls.graph = Graph(5, [0,1,2], [1,2,3])
        cls.st = np.zeros(5,dtype=int)
        cls.goal = np.array([3.,4.,3.,4.])

    def test_two_hops(self):
        ctx = State(self.graph,self.st)
        np.testing.assert_allclose(ctx.effect([0]), [2,3,2,3])
        np.testing.assert_allclose(ctx.effect([0,1]), [3,4,3,4])
        np.testing.assert_allclose(ctx.effect([]), [0]*4)

    def test_subtract_wait(self):
        ctx = State(self.graph,[1,0,0,0,2])
        np.testing.assert_allclose(ctx.effect([1]),[1,1,1,1])

    def test_overlap(self):
        # Two independent incoming edges, both transmit with probability one half.
        g = Graph(4,[0,1,2],[2,2,3])
        np.testing.assert_allclose(State(g,[0]*4).effect([0,1]),[2.75,3.5,2.75,3.5])

    def test_mask_and_trace(self):
        choices, log = self.net.select(self.graph,[0,1,0,2,0],self.goal,2,[2],trace=True)
        self.assertEqual(set(choices),{0,4})
        np.testing.assert_allclose(log[1]['remaining_before'], self.goal-log[0]['effect_after'])
        self.assertEqual(self.net.select(self.graph,self.st,self.goal,0),())
        with self.assertRaises(ValueError):
            self.net.select(self.graph,self.st,self.goal,4,[2,3])

    def test_label_permutation(self):
        d = torch.arange(24.).reshape(1,6,4)*.1
        s = torch.tensor([[1.,-.5,3.,2.]])
        order = [3,0,2,1]
        torch.testing.assert_close(self.net(d,s),self.net(d[:,:,order],s[:,order]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Graph(3,[0,0],[1,1])
        with self.assertRaises(ValueError):
            self.net.select(self.graph,self.st,[1,2,np.nan,3])
        with self.assertRaises(ValueError):
            self.net.select(self.graph,self.st,self.goal,forbidden=[-1])


if __name__ == '__main__':
    unittest.main()


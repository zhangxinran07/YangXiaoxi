import unittest
import numpy as np
from identify import mac, modes, projection


class PoleTests(unittest.TestCase):
    def test_two_modes_in_noise(self):
        rng = np.random.default_rng(4)
        t = np.arange(900)/100.
        x = np.column_stack([np.sin(4*t)*np.exp(-.6*t), np.cos(4*t)*np.exp(-.6*t),
                             np.sin(8*t)*np.exp(-.2*t)])
        rows = modes(x+rng.normal(0,.0003,x.shape),rank=10)[:2]
        for m,omega,sigma in zip(rows,[4,8],[.6,.2]):
            self.assertAlmostEqual(m["hz"],omega/(2*np.pi),delta=.002)
            self.assertAlmostEqual(m["decay"],sigma,delta=.005)
            self.assertAlmostEqual(m["damping"],100*sigma/np.hypot(omega,sigma),delta=.1)

    def test_increasing_oscillation(self):
        t = np.arange(800)/100.
        x = np.column_stack([np.sin(t*6),np.cos(t*6)])*np.exp(.16*t[:,None])
        self.assertLess(modes(x,rank=4)[0]['damping'],0.)

    def test_mac(self):
        v = np.array([1,1j])
        self.assertAlmostEqual(mac(v,v*(1+3j)),1.)
        self.assertAlmostEqual(mac(v,v.conj()),0.)

    def test_phasor_non_integer_cycles(self):
        t = np.arange(800)/100.
        y = 24 + .2*t + 2*np.cos(2*np.pi*1.038*t+.3)
        self.assertAlmostEqual(abs(projection(t,y,1.038)-2*np.exp(.3j)),0.)


if __name__ == '__main__':
    unittest.main()

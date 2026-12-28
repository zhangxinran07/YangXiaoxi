"""Checks requiring only the public, simulated channels. No simulator import."""
import unittest

import numpy as np
import pandas as pd

from evaluate import BASE, BUSES, cases, read


class ReferenceTests(unittest.TestCase):
    def test_dispatch_and_ports(self):
        _,_,ref=read('base')
        self.assertAlmostEqual(sum(ref['mw']),733.51)
        self.assertEqual(len({c['tag'] for c in cases()}),len(cases()))
        for j in cases():
            with self.subTest(case=j['tag']):
                t,d,c=read(j['tag'])
                for key,val in j.items():
                    self.assertEqual(val,c[key])
                for key in ['PGEN','QGEN','mw']:
                    np.testing.assert_allclose(c[key],ref[key],rtol=0,atol=.001)
                for key,limit,sign in [('PGEN','PMAX',1),('QGEN','QMAX',1),('QGEN','QMIN',-1)]:
                    self.assertLess(max(sign*(np.subtract(c[key],c[limit]))),.01)
                end={'quiet':16.2,'pulse':16.2,'sag':22,'var_test':5}.get(c['kind'],16+c['duration'])
                self.assertAlmostEqual(t[-1],end,delta=.02)
                for k in d:
                    self.assertTrue(np.isfinite(d[k]).all())
                for b,p0 in zip(BUSES,ref['mw']):
                    power=d[f'P{b}']*100
                    self.assertLess(abs(power[(t>=1)&(t<1.95)].mean()-p0),.005)
                    self.assertLess(abs(d[f'Q{b}']).max(),1e-5)
                    self.assertLess(abs(power[-1]-p0),.08)
                    self.assertGreater(d[f'BG{b}'][100],1)
                    if b!=20 or c['kind'] not in ('pulse','burst'):
                        self.assertLess(abs(d[f'EXT{b}']).max(),1e-6)
                if c['profile']=='pq':
                    self.assertFalse(c['indices'])
                    continue
                self.assertLess(c['raw_port_err_MW'],.0001)
                for key,size in [('VAR',250),('CON',175),('STATE',33)]:
                    offsets=sorted(c['indices'][str(b)][key] for b in BUSES)
                    self.assertGreaterEqual(min(np.diff(offsets)),size)

    def test_command(self):
        t,d,c=read('input')
        self.assertAlmostEqual(100*d['P20'][np.searchsorted(t,2.5)],1.02*c['mw'][1],delta=.01)
        for b in (4,21):
            np.testing.assert_allclose(d[f'P0_{b}'],.5,atol=1e-6)
        t,p,_=read('pq_ai')
        t1,u,c=read('ups_ai')
        np.testing.assert_array_equal(t,t1)
        for b,p0 in zip(BUSES,c['mw']):
            # A common piecewise constant command, including the interpolation at transitions.
            np.testing.assert_allclose(100*p[f'P{b}'],2*p0*u[f'P0_{b}'],rtol=0,atol=.01)

    def test_external_excitation(self):
        for step in (2000,1000,500):
            t,d,_=read(f'pq_burst{step}')
            t1,u,_=read(f'ups_burst{step}')
            np.testing.assert_array_equal(t,t1)
            np.testing.assert_allclose(d['EXT20'],u['EXT20'],atol=1e-6)
            self.assertLess(abs(u['delta'][t>25]).max(),.1)
        fits=pd.read_csv(BASE/'fits.csv')
        burst=fits[(fits.kind=='burst')&fits.profile.isin(['pq','ups'])]
        self.assertEqual(len(burst),108)
        self.assertGreater(burst.mac.min(),.99)
        self.assertGreater(burst.damping_pct.min(),0)

    def test_undervoltage(self):
        for tag in ('ups_sag3500','ups_sag6500','ups_sagfine'):
            t,d,c=read(tag)
            off=t[d['ON_20']==0][0]
            low=t[d['VF_20']<.7][0]
            high=t[(t>off)&(d['VF_20']>.90)][0]
            start=t[(t>off)&(d['ON_20']>0)][0]
            full=t[(t>off)&(d['ON_20']==1)][0]
            self.assertAlmostEqual(off-low,.02,delta=4*c['dt'])
            self.assertAlmostEqual(start-high,5,delta=.015)
            self.assertAlmostEqual(full-start,10,delta=.015)
            self.assertLess(100*d['P20'][np.searchsorted(t,3)],.01)
            for b in (4,21):
                self.assertEqual(d[f'ON_{b}'].min(),1)
        for tag in ('ups_sag1500','ups_sagshort','quiet','ups_ai'):
            _,d,_=read(tag)
            self.assertEqual(d['ON_20'].min(),1)

"""Run with python -m unittest discover -s drive from the project root."""
from unittest import TestCase, mock

import numpy as np
from audit import BUSES, jobs, read, summary
from replay import replay
from site_models import records
from xvfd import parameters


class DriveChecks(TestCase):
    @mock.patch('station.template',side_effect=lambda:[0.]*175)
    def test_records(self,_):
        v = parameters({})
        self.assertEqual(len(v),15)
        base = records('C','split','mixed').split('/')
        drive = records('C','split','mixed',v).split('/')
        for k,b in enumerate(BUSES):
            self.assertEqual(base[3*k],drive[3*k])
            self.assertEqual(base[3*k+2],drive[3*k+2])
            self.assertIn(f"{b} 'USRLOD' '4' 'XVFDBL' 12 1 0 15 5 3 0",drive[3*k+1])
        for bad in ({'Tdc':0},{'Ehi':.3},{'Tmax':.99},{'unknown':1}):
            with self.assertRaises(ValueError):
                parameters(bad)

    def test_cases(self):
        tags = {j['tag'] for j in jobs()}
        self.assertEqual(len(tags),len(jobs()))
        for job in jobs():
            with self.subTest(tag=job['tag']):
                x,c = read(job['tag'])
                self.assertTrue(all(np.isfinite(y).all() for y in x.values()))
                self.assertLess(max(c['errP'],c['errQ']),.02)
                self.assertLess(abs(x['t'][-1]-c['end']),.02)
                self.assertEqual(len(set(m['STATE'] for m in c['indices'].values())),9)
                if 'drive' not in job:
                    self.assertIsNone(c['drive'])
                    continue
                self.assertEqual(parameters(job['drive']),list(c['drive'].values()))
                _,rows = summary(job['tag'])
                for r in rows:
                    b = r['bus']
                    self.assertLess(r['P_error_pu'],1e-5)
                    self.assertLess(max(r['dc_error_ms'],r['shaft_error_ms']),.35)
                    self.assertLessEqual(r['Imax'],1.25001)
                    self.assertGreater(r['Vdc_min'],0.)
                    self.assertGreaterEqual(r['w_min'],0.)
                    self.assertTrue(np.all(x[f'Q{b}_4']==0))
                    self.assertTrue(np.all(np.diff(x[f'ON{b}_4'])<=0))

    def test_idle(self):
        x,c = read('idle')
        for b in BUSES:
            self.assertLess(np.ptp(x[f'P{b}_4']),.001)
            self.assertLess(np.ptp(x[f'V{b}']),.0001)
            self.assertTrue(np.allclose(x[f'WD{b}_4'],1,atol=1e-4))

    def test_recovery(self):
        for suffix in ('','_1ms','_05ms'):
            old,new = [summary(f'M{k}{suffix}')[1][1] for k in (0,1)]
            self.assertTrue(5.5<new['peak_MW']-old['peak_MW']<5.9)
        for suffix in ('','_1ms'):
            off,on,open_loop = [summary(k+suffix)[0] for k in ('L1','Lthrough','Lopen')]
            self.assertTrue(9<on['V90_ms']-off['V90_ms']<17)
            self.assertLess(on['fmax'],off['fmax'])
            self.assertGreater(on['VFD_peak1s_MW']-open_loop['VFD_peak1s_MW'],28)
            self.assertGreater(on['peak_ms'],on['WA21_return_ms'])

    def test_rk4(self):
        r = replay('M1_05ms',20)
        self.assertLess(r['max_w'],1e-5)
        self.assertLess(r['max_E'],.001)
        self.assertLess(r['max_I'],.004)
        self.assertLess(r['max_T'],.001)

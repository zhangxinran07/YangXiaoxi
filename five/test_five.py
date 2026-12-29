"""Offline regression tests using only the public archive."""
from unittest import TestCase, mock
import math
import numpy as np
import pandas as pd

from design import layout, cim, records, BUSES, BASE_HZ, motor
from metrics import OUT, read, jobs, summary
from check_bases import rows


class FiveTests(TestCase):
    @mock.patch('station.template',side_effect=lambda:[0.]*175)
    def test_records(self,_):
        for kind,n in [('wecc',3),('five',5),('six',6)]:
            self.assertAlmostEqual(sum(layout(kind).values()),1.)
            self.assertEqual(len(layout(kind)),n)
            s=records(kind,{})
            self.assertEqual(s.count("'PERCBL'"),3)
            self.assertEqual(s.count("'XVFDBL'"),3)
            self.assertEqual(s.count("'CMLDBLU2'"),3 if kind=='wecc' else 0)
            self.assertEqual(s.count("'CIM6BL'"),dict(wecc=0,five=6,six=9)[kind])
            self.assertEqual(s.count("'IEELBL'"),0 if kind=='wecc' else 3)

    @mock.patch('station.template',side_effect=lambda:[0.]*175)
    def test_single_meter(self,_):
        from meter import evaluate
        terminals = {b:b+100 for b in BUSES}
        body = records('single',{})
        self.assertNotIn('CMLDBLU2',body)
        for bus in terminals.values():
            self.assertEqual(sum(line.startswith(f"{bus} '") for line in body.splitlines()),5)
        for lid in ('5','6'):
            params = cim(lid,'single')
            self.assertEqual(params[5:7],[0.,0.])
            np.testing.assert_allclose(params[12:],cim(lid,'five')[12:])
            _,xa,xm,r1,x1=params[:5]
            self.assertAlmostEqual(xa+1/(1/x1+1/xm),.12 if lid=='5' else .19)
            self.assertAlmostEqual((xm+x1)/(2*math.pi*50*r1),.08 if lid=='5' else .20)
        with np.load(OUT/'single_meter.npz') as traces:
            df=evaluate(traces)
        ref=pd.read_csv(OUT/'single_meter.csv')
        pd.testing.assert_frame_equal(df,ref,check_dtype=False,atol=1e-7)
        self.assertTrue((df.linear_dynamic_rmse_MW < .005).all())
        self.assertTrue((df.fitted_rmse_MW > df.motor_std).all())

    def test_conversion(self):
        m=motor('C')
        self.assertEqual(BASE_HZ,50)
        for lid,k in [('5',38),('6',58),('8',78)]:
            d=cim(lid,'six')
            ra,xa,xm,r1,x1,r2,x2=d[:7]
            lp=xa+1/(1/xm+1/x1)
            lpp=xa+1/(1/xm+1/x1+1/x2) if r2 else 0.
            tp=(xm+x1)/(2*math.pi*BASE_HZ*r1)
            tpp=(x2+lp-xa)/(2*math.pi*BASE_HZ*r2) if r2 else 0.
            np.testing.assert_allclose([ra,xa+xm,lp,lpp,tp,tpp],m[k+1:k+7])
            self.assertAlmostEqual(1/d[12],m[k])
            self.assertAlmostEqual(d[13],m[k+7])
        self.assertAlmostEqual(cim('6','five')[13],.3)

    def test_signals(self):
        for j in jobs('compare','verify','long'):
            tag=j['tag']
            with self.subTest(tag=tag):
                x,c=read(tag)
                self.assertEqual(c['base_hz'],50.)
                self.assertTrue(all(np.isfinite(v).all() for v in x.values()))
                g,m=summary(tag)
                if c['amp']:
                    self.assertLess(abs(g['swing_Hz']-50.),.02)
                else:
                    self.assertLess(np.ptp(x['V21']),1e-4)
                for r in m:
                    self.assertAlmostEqual(r['LF'],.75,places=5)
                if c['end']==32:
                    self.assertLess(abs(g['UPS_end_MW']-440.106),.02)

    def test_protection(self):
        for suffix in ('','fine'):
            default=summary('trip'+suffix+'_wecc')[0]
            off=summary('unprotected'+suffix+'_wecc')[0]
            five=summary('trip'+suffix+'_five')[0]
            self.assertAlmostEqual(default['A21_online'],.67,places=5)
            self.assertEqual(off['A21_online'],1.)
            self.assertGreater(five['Q_5_105_Mvar']-default['Q_5_105_Mvar'],20.)
            self.assertLess(five['A21_min'],-.15)
            self.assertGreater(default['A21_min'],-.001)

    def test_estimates(self):
        for r in rows():
            self.assertLess(abs(r['H_set']-r['H_from_states']),.003)
            if r['kind']=='five':
                self.assertLess(abs(r['error_pct']),.03)
                self.assertEqual(r['slip_roots'],2)

    def test_timing(self):
        df=pd.read_csv(OUT/'timing.csv')
        self.assertEqual(len(df),21)
        self.assertTrue((df.channels==36).all())
        self.assertTrue((df.base_Hz==50).all())
        self.assertTrue((df.run_s>0).all())
        self.assertEqual(set(df[df['round']>0].groupby('round').size()),{3})

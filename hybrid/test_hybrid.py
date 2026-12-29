"""Run against the committed synthetic signals. No simulator required."""
from unittest import TestCase, mock
import numpy as np

from site_models import BUSES, shares, motor, records
from results import jobs, read, summary


class Design(TestCase):
    @mock.patch('station.template',side_effect=lambda:[0.]*175)
    def test_load_ids(self,_):
        for plan in 'ABC':
            self.assertAlmostEqual(sum(shares(plan).values()),1)
            body = records(plan,'split','mixed')
            rows = [r.split() for r in body.split('/') if r.strip()]
            self.assertEqual(len(rows),3*len(shares(plan)))
            self.assertEqual([(int(r[0]),r[2]) for r in rows],[(b,f"'{lid}'") for b in BUSES for lid in shares(plan)])
            for r in rows:
                self.assertEqual(r[3],"'CMLDBLU2'" if r[2]=="'5'" else "'PERCBL'")
                self.assertEqual(len(r)-13,int(r[7]))

    def test_shares_and_exponents(self):
        for plan in ('B','C'):
            v = motor(plan)
            self.assertAlmostEqual((1-sum(v[18:23]))*shares(plan)['5'],.05)
            self.assertAlmostEqual(v[18],v[19]+v[20])
            self.assertEqual([v[46],v[66],v[86]],[0,2,2])
            for mode,changes in [('square',[46]),('constant',[66,86]),('static',[18,19,20])]:
                self.assertEqual([i for i,(x,y) in enumerate(zip(v,motor(plan,mode))) if x!=y],changes)


class Results(TestCase):
    def test_dispatch_and_initialization(self):
        _,base = read('A80')
        self.assertEqual(len(jobs()),len(set(j['tag'] for j in jobs())))
        for j in jobs():
            with self.subTest(case=j['tag']):
                x,c = read(j['tag'])
                for k,v in j.items():
                    self.assertEqual(c['fault_bus' if k=='bus' else k],v)
                for k in ('PGEN','QGEN','mw'):
                    np.testing.assert_allclose(c[k],base[k],rtol=0,atol=.003)
                self.assertEqual(len(c['indices']),3*len(shares(c['plan'])))
                for k,e,m in [('CON',175,133),('STATE',33,27),('VAR',250,146)]:
                    ranges = sorted((v[k],m if lid.endswith('_5') else e) for lid,v in c['indices'].items())
                    for (start,n),(following,_) in zip(ranges,ranges[1:]):
                        self.assertLessEqual(start+n,following)
                self.assertTrue(np.isfinite(list(x.values())).all())
                self.assertGreaterEqual(np.diff(x['t']).min(),0)
                self.assertAlmostEqual(x['t'][-1],c['end'],delta=.02)
                self.assertLess(c['errP'],.002)
                self.assertLess(c['errQ'],.01)
                for b,p0 in zip(BUSES,c['mw']):
                    self.assertGreater(x[f'BG{b}'][20],0)
                    for lid,frac in shares(c['plan']).items():
                        self.assertAlmostEqual(x[f'P{b}_{lid}'][50],p0*frac,delta=.01)

    def test_torque_curves(self):
        for case,exponents in [('C460',(0,2,2)),('C460_square',(2,2,2)),('C460_constant',(0,0,0))]:
            x,_ = read(case)
            mask = (x['t']>2.02)&(x['t']<2.45)
            for kind,k in zip('ABC',exponents):
                speed,load = x[f'W{kind}21'],x[f'TL{kind}21']
                np.testing.assert_allclose(load[mask]/load[10],(speed[mask]/speed[10])**k,atol=.0002)

    def test_near_zero_and_reacceleration(self):
        for p in ('B','C'):
            self.assertEqual(summary(p+'80')[0]['motor_groups_stalled'],0)
            measured = []
            for prefix in ('','fine','half'):
                s,r,_ = summary(prefix+p+'460')
                a = next(y for y in r if y['bus']==21 and y['motor']=='A')
                self.assertEqual(a['stalled'],1)
                self.assertGreater(a['min_connected'],.999)
                self.assertGreater(a['max_net_torque_post'],0)
                self.assertLess(a['return_ms'],450)
                measured.append([s['V90_ms'],s['net_Q_mean_Mvar'],a['near_zero_ms']])
            self.assertTrue((np.ptp(measured,axis=0)<[4,2,3]).all())
        self.assertEqual(summary('C460_square')[0]['motor_groups_stalled'],0)
        self.assertGreater(summary('C460')[0]['gap_s'],6)
        self.assertLess(summary('C460_early')[0]['gap_s'],0)

    def test_voltage_protection(self):
        for prefix in ('','fine'):
            x = summary(prefix+'C460_online')[0]
            self.assertEqual(x['ups_off_MW'],0)
            for variant,count in [('early',2),('early_high',1)]:
                r = summary(prefix+'C460_'+variant)[2]
                event = next(y for y in r if y['bus']==20 and y['branch']=='UPS')
                self.assertEqual(event['off_count'],count)
                if count==2:
                    self.assertAlmostEqual(event['second_off_s']-event['over110_s'],.5,delta=.005)

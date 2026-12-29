"""Public regression checks. No PSS/E or model library needed."""
from unittest import TestCase, mock
import numpy as np

from model import BUSES, ROOT, records, parts, settings
from analyze import jobs, read, summarize


class ModelTests(TestCase):
    @mock.patch('station.template',side_effect=lambda:[0.]*175)
    def test_six_records(self,_):
        sites = [line.split() for line in records('split').split('/') if line.strip()]
        self.assertEqual(len(sites),6)
        for row,(b,lid) in zip(sites,[(b,lid) for b in BUSES for lid in ('2','4')]):
            self.assertEqual(row[:13],f"{b} 'USRLOD' '{lid}' 'PERCBL' 12 1 2 175 33 250 0 0 0".split())
            v = list(map(float,row[13:]))
            self.assertEqual(len(v),175)
            self.assertEqual(v[:5]+[v[170]],[.7,.02,5,.9,10,.5] if lid=='2'
                             else [.6,.02,9999,.75,9999,.8])
        self.assertEqual(parts('split'),[('2',.9),('4',.1)])
        self.assertEqual(parts('ups'),[('2',1.)])
        self.assertEqual([settings('stagger',b,'2')[2] for b in BUSES],[5,8,11])

    def test_equal_inertia(self):
        # The COI calculation assumes equal inertia constants on individual MVA bases.
        rows = (ROOT/'Cases/IEEE39/IEEE39_RE.dyr').read_text(encoding='ascii',errors='replace').splitlines()
        units = [r.split(',') for r in rows if "'GENTPJU1'" in r and not r.lstrip().startswith('@')]
        self.assertEqual([int(r[0]) for r in units],list(range(30,40)))
        self.assertEqual([float(r[14]) for r in units],[3.2]*10)


class Signals(TestCase):
    def test_matched_dispatch(self):
        _,base = read('quiet')
        self.assertEqual(len(set(j['tag'] for j in jobs())),len(jobs()))
        for j in jobs():
            with self.subTest(case=j['tag']):
                x,c = read(j['tag'])
                for k,v in j.items():
                    self.assertEqual(v,c[k])
                for k in ('PGEN','QGEN','mw'):
                    np.testing.assert_allclose(c[k],base[k],rtol=0,atol=.002)
                self.assertLess(c['max_init_MW'],.005)
                self.assertLess(c['max_Q_Mvar'],.001)
                self.assertLess(c['port_err_MW'],.0001)
                self.assertTrue(np.isfinite(list(x.values())).all())
                self.assertAlmostEqual(x['t'][-1],32,delta=.01)
                self.assertGreaterEqual(np.diff(x['t']).min(),0)
                self.assertEqual(len(c['indices']),3*len(parts(c['strategy'])))
                for k,n in [('CON',175),('STATE',33),('VAR',250)]:
                    self.assertGreaterEqual(min(np.diff(sorted(i[k] for i in c['indices'].values()))),n)
                for b,mw in zip(BUSES,base['mw']):
                    self.assertGreater(x[f'BG{b}'][0],0)
                    for lid,share in parts(c['strategy']):
                        tag = f'{b}_{lid}'
                        self.assertAlmostEqual(x[f'P{tag}'][np.searchsorted(x['t'],1)],share*mw,delta=.01)
                        self.assertGreaterEqual(min(x['ON'+tag]),0)
                        self.assertLessEqual(max(x['ON'+tag]),1.0001)

    def test_voltage_selectivity(self):
        for name,counts in [('quiet',(0,0)),('local35',(1,0)),('local65',(1,1)),
                            ('central30',(3,1)),('triple',(3,3)),('area_stay',(0,0))]:
            s,rows,_ = summarize(name)
            self.assertEqual((s['ups_off'],s['vfd_off']),counts)
            for r in rows:
                if r['load']=='VFD' and np.isfinite(r['cease_s']):
                    self.assertEqual(r['end_fraction'],0)
                    self.assertLess(abs(r['end_MW']),.001)
        s,rows,_ = summarize('central30')
        self.assertAlmostEqual(s['off_MW'],687.8)
        self.assertAlmostEqual(s['load_end_MW'],733.51-27.641,delta=.05)
        for r in rows:
            if r['load']=='UPS':
                self.assertAlmostEqual(r['ramp_s']-r['window_s'],5,delta=.015)
                self.assertAlmostEqual(r['full_s']-r['ramp_s'],10,delta=.015)

    def test_timestep_and_controls(self):
        for tags in [('central30','fine_split','half_split'),('area_fast','fine_fast','half_fast')]:
            runs = [summarize(k)[0] for k in tags]
            for r in runs:
                self.assertEqual((r['ups_off'],r['vfd_off']),(3,1))
            for key in ('freq_peak_Hz','freq_min_since_ramp_Hz','min_V_since_ramp'):
                self.assertLess(np.ptp([r[key] for r in runs]),.005)
        for main,stay,fast,stagger in [('central30','area_stay','area_fast','area_stagger'),
                                       ('fine_split','fine_stay','fine_fast','fine_stagger')]:
            s,no,quick,offset = [summarize(k)[0] for k in (main,stay,fast,stagger)]
            self.assertGreater(s['freq_peak_Hz']-no['freq_peak_Hz'],.25)
            self.assertGreater(s['min_V_since_ramp']-quick['min_V_since_ramp'],.06)
            self.assertGreater(offset['freq_min_since_ramp_Hz'],s['freq_min_since_ramp_Hz'])
            self.assertLess(offset['spread_since_ramp_mHz'],s['spread_since_ramp_mHz'])

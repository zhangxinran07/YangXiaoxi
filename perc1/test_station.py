from unittest import TestCase, mock
import station


class RecordTests(TestCase):
    @mock.patch('station.template',side_effect=lambda: [0.]*175)
    def test_bus_specific_records(self,_):
        body=station.records("ups")
        records=[row.split() for row in body.split('/') if row.strip()]
        self.assertEqual([int(row[0]) for row in records],[4,20,21])
        for row in records:
            self.assertEqual(row[1:13],"'USRLOD' '2' 'PERCBL' 12 1 2 175 33 250 0 0 0".split())
            self.assertEqual(len(row[13:]),175)
            v=list(map(float,row[13:]))
            self.assertEqual([v[i] for i in (5,11,17,18,168,170,172)],[0,0,.02,2,.02,.5,.02])

    @mock.patch('station.template',side_effect=lambda: [0.]*175)
    def test_sensitivities(self,_):
        base=station.params("ups")
        for key,indices in [('fast',[17,168]),('slow',[17,168]),('droop',[5]),('z',[11])]:
            self.assertEqual([i for i,(x,y) in enumerate(zip(base,station.params(key))) if x!=y],indices)
        with self.assertRaises(ValueError):
            station.params("unknown")

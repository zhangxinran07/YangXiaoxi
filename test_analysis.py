"""Small deterministic regression tests, no PSS/E or measured data required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from correlation_analysis import analyze_ai_load_correlation, _find_load_p_columns
from load_signals import generate_ai_datacenter_signal, measured_series, replay
from offline_check import ratios
from prony_flow_analysis import _match_load_column, _fft_spectrum, _prony_modes


class AnalysisTests(unittest.TestCase):
    def test_bus_number_boundary(self):
        cols = ["BUS40 INJECT PLOAD", "BUS4 INJECT PLOAD"]
        df = pd.DataFrame(columns=cols)
        self.assertEqual(_find_load_p_columns(df, [4]), cols[1:])
        self.assertEqual(_match_load_column(cols, 4), cols[1])

    def test_replay_total_and_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.csv"
            p.write_text("timestamp,total_load_MW\n10,3\n10.2,9\n10.3,12\n")
            x = replay(p, 31, 0.01, 3)
            self.assertEqual(x.shape, (31, 3))
            np.testing.assert_allclose(x.sum(axis=1), np.linspace(3, 12, 31))
            with self.assertRaises(ValueError):
                replay(p, 32, 0.01, 3)

    def test_bad_timestamp_and_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.csv"
            p.write_text("timestamp,total_load_MW\n1,3\n1,9\n")
            with self.assertRaises(ValueError):
                measured_series(p)
            p.write_text("timestamp,total_load_MW\n1,3\n2,9\n")
            with self.assertRaises(ValueError):
                replay(p, 51, 0.01, 3)

    def test_synchronized_aggregation(self):
        x = np.tile(np.arange(100)[:, None], (1, 3))
        np.testing.assert_allclose(ratios(x), [np.sqrt(3), 3])

    def test_anticorrelation_keeps_sign(self):
        t = np.arange(2000) * 0.01
        x = np.sin(2 * np.pi * 2 * t)
        df = pd.DataFrame(dict(time=t, a=x, b=-x))
        with tempfile.TemporaryDirectory() as tmp:
            r = analyze_ai_load_correlation(df, (4, 20), tmp, load_cols=["a", "b"],
                                            bands={"test": (1, 3)})
            self.assertAlmostEqual(r["band_mats"]["test"][0, 1], -1)
            self.assertAlmostEqual(r["variance_ratio"], 0)

    def test_growing_component_is_reported(self):
        t = np.arange(1000) * .01
        x = np.exp(.03*t) * np.sin(2*np.pi*t)
        _, f, spec = _fft_spectrum(x, .01)
        rows = _prony_modes("x", "load", x, f, spec, .01, order=2)
        self.assertAlmostEqual(rows[0]["frequency_Hz"], 1)
        self.assertLess(rows[0]["damping_ratio"], 0)

    def test_seed(self):
        a = generate_ai_datacenter_signal(200, .01, seed=3)
        np.testing.assert_array_equal(a, generate_ai_datacenter_signal(200, .01, seed=3))


if __name__ == "__main__":
    unittest.main()

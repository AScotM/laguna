"""Offline regression tests. No network or personal data required."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import main

EXAMPLE = Path(__file__).parent / "examples" / "juodkrante.csv"


class LagunaTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.args = main.parse_args(
            ["--input", str(EXAMPLE), "--backtest", "--output", str(self.root / "out")]
        )
        self.data, self.meta, self.test = main.observations(self.args, None)

    def test_example_split(self):
        self.assertEqual(len(self.data), 336)
        self.assertEqual(len(self.test), 48)
        self.assertEqual(self.data.iloc[-1], 5.335)
        self.assertEqual(self.test.index[0] - self.data.index[-1], pd.Timedelta(hours=1))

    def test_harmonic_holdout(self):
        values = main.predict("harmonic", self.data.to_numpy(), 48, main.DEFAULT_PERIODS)
        metrics = main.calculate_metrics("harmonic", self.test, values)
        self.assertAlmostEqual(metrics.rmse * 100, 3.4127385, 5)
        self.assertAlmostEqual(metrics.mae * 100, 3.0715282, 5)

    def test_persistence(self):
        values = main.predict("persistence", self.data.to_numpy(), 48, main.DEFAULT_PERIODS)
        self.assertTrue(np.all(values == self.data.iloc[-1]))
        self.assertAlmostEqual(
            main.calculate_metrics("persistence", self.test, values).rmse * 100, 6.41933927, 5
        )

    def test_gap_policy(self):
        np.testing.assert_allclose(
            main.training_values(pd.Series([1.0, np.nan, 3.0]), 1), [1, 2, 3]
        )
        for values in ([1.0, np.nan, np.nan, 4.0], [1.0, np.nan], [np.nan, 1.0]):
            with self.assertRaises(ValueError):
                main.training_values(pd.Series(values), 1)

    def test_missing_targets_not_scored(self):
        self.data.iloc[-4] = np.nan
        with patch.object(main, "METHODS", ("persistence",)):
            scores, rows, _ = main.validate(self.data, self.args)
        self.assertEqual(scores[0].samples, 143)
        self.assertEqual(len(rows), 143)

    def test_no_interpolation_across_validation_boundary(self):
        self.data.iloc[-49] = np.nan
        with self.assertRaises(ValueError):
            main.validate(self.data, self.args)

    def test_automatic_refit_fallback(self):
        def fake(method, history, horizon, periods):
            if method == "harmonic" and len(history) == len(self.data):
                raise RuntimeError("refit failure")
            return np.full(horizon, history[-1])

        with patch.object(main, "METHODS", ("harmonic", "persistence")), patch.object(
            main, "predict", fake
        ):
            report, _ = main.forecast(self.data, self.args)
            self.assertEqual(report["selected_method"], "persistence")
            self.assertIn("Final fit", report["failures"]["harmonic"])
            self.args.method = "harmonic"
            with self.assertRaises(RuntimeError):
                main.forecast(self.data, self.args)

    def test_shorter_validation_horizon(self):
        self.args.hours = 49
        with patch.object(main, "METHODS", ("persistence",)):
            report, _ = main.forecast(self.data, self.args)
        self.assertIsNone(report["forecast"][-1]["upper_m"])
        self.assertNotIn("actual_m", report["forecast"][0])

    def test_bad_timestamps(self):
        for times in [["2026-01-01"] * 2, ["2026-01-01 01:30"]]:
            with self.assertRaises(ValueError):
                main.series(times, [1] * len(times))

    def test_noaa_hourly_selection(self):
        args = main.parse_args(["--source", "noaa"])

        class Fake:
            def get(self, url):
                return {
                    "metadata": {"id": "8518750", "name": "The Battery"},
                    "data": [
                        {"t": "2026-01-01 01:00", "v": "1.3"},
                        {"t": "2026-01-01 01:06", "v": "1.4"},
                    ],
                }

        values, _, meta = main.noaa_data(args, Fake(), None)
        self.assertEqual(list(values), [1.3])
        self.assertEqual(meta["datum"], "MLLW")

    def test_lithuanian_units(self):
        args = main.parse_args([])

        class Fake:
            def get(self, url, *args):
                return {
                    "station": {"code": "juodkrantes-vms", "name": "Juodkrantė"},
                    "observations": [
                        {"observationTimeUtc": "2026-12-01 00:00:00", "waterLevel": 525}
                    ],
                }

        values, _, _ = main.meteo_data(args, Fake(), None)
        self.assertEqual(values.iloc[0], 5.25)

    def test_offline_cache(self):
        self.args.cache_dir = self.root
        cache = main.Cache(self.args)
        with patch.object(main, "urlopen", return_value=io.BytesIO(b'{"test":1}')):
            cache.get(main.LT)
        self.args.offline = True
        with patch.object(main, "urlopen", side_effect=AssertionError):
            self.assertEqual(cache.get(main.LT), {"test": 1})
            with self.assertRaises(ValueError):
                cache.get(main.NOAA)

    def test_input_protected(self):
        path = self.root / "out.csv"
        path.write_text("unchanged")
        self.args.input = path
        with self.assertRaises(ValueError):
            main.export(
                self.args, self.data, {"metadata": self.meta, "forecast": [], "metrics": []}, []
            )
        self.assertEqual(path.read_text(), "unchanged")

    def test_export_and_reimport(self):
        out = io.StringIO()
        self.args.json = True
        with patch.object(main, "METHODS", ("persistence",)), redirect_stdout(out):
            main.run(self.args)
        doc = json.loads(out.getvalue())
        self.assertEqual(doc["holdout_metrics"]["samples"], 48)
        self.assertEqual(len(list(self.root.glob("*.csv"))), 4)
        values, _ = main.csv_data(self.root / "out_observations.csv")
        np.testing.assert_allclose(values, self.data)

    def test_synthetic_recovery(self):
        values = main.generate_tide(np.arange(200), [2, 1], main.DEFAULT_PERIODS, [0, 0])
        predicted = main.predict("harmonic", values[:150], 50, main.DEFAULT_PERIODS)
        np.testing.assert_allclose(predicted, values[150:], atol=1e-10)


if __name__ == "__main__":
    unittest.main()

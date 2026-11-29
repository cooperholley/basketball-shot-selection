import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.shot_selection import compare, eligible_players, fit_player, load_shots, shot_mix, expected_points_check, interpolated_rates


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).resolve().parents[1] / "data" / "shot_logs.csv"
        if not cls.path.exists():
            raise unittest.SkipTest("Download the NBA shot logs CSV into data/shot_logs.csv first")
        cls.shots = load_shots(cls.path)

    def test_monta_ellis_name(self):
        self.assertIn("monta ellis", set(self.shots.player_name))
        self.assertNotIn("mnta ellis", set(self.shots.player_name))

    def test_dataset_and_four_players(self):
        self.assertGreaterEqual(len(eligible_players(self.shots)), 4)
        self.assertTrue((self.shots.SHOT_DIST >= 0).all())
        self.assertTrue((self.shots.CLOSE_DEF_DIST >= 0).all())
        self.assertTrue(self.shots.PTS_TYPE.isin([2, 3]).all())

    def test_expected_points_for_ten_observed_examples(self):
        name = eligible_players(self.shots)[0]
        model, metrics = fit_player(self.shots, name)
        examples = self.shots.loc[self.shots.player_name.eq(name)].iloc[:10]
        choices = list(examples[["SHOT_DIST", "CLOSE_DEF_DIST", "PTS_TYPE"]].itertuples(index=False, name=None))
        results = compare(model, choices)
        separate = model.predict_proba(np.asarray(choices, dtype=float)[:, :2])[:, 1] * np.asarray(choices)[:, 2]
        np.testing.assert_allclose(results.expected_points, separate, atol=0.001)
        self.assertTrue(results.make_probability.between(0, 1).all())
        independent = expected_points_check(self.shots, name, model)
        self.assertTrue((independent.absolute_difference <= .001).all())
        self.assertEqual(model.n_features_in_, 2)
        self.assertFalse(set(model.training_rows) & set(model.test_rows))
        self.assertTrue(set(model.training_rows).issubset(set(self.shots.loc[self.shots.player_name.eq(name)].index)))
        self.assertGreater(metrics["test_shots"], 0)
        self.assertEqual(metrics["test_shots"] + metrics["training_shots"], metrics["valid_shots"])
        self.assertEqual(results.expected_points.idxmax(), np.argmax(separate))

    def test_filter_and_invalid_choices(self):
        sample = self.shots.iloc[:1].copy()
        bad = sample.copy()
        bad.loc[:, "SHOT_DIST"] = -1
        bad2 = sample.copy()
        bad2.loc[:, "SHOT_RESULT"] = "unknown"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shots.csv"
            pd.concat([sample, bad, bad2]).to_csv(path, index=False)
            self.assertEqual(len(load_shots(path)), 1)
        model, _ = fit_player(self.shots, eligible_players(self.shots)[0])
        for choices in [[(4, 3, 2)], [(4, -1, 2), (20, 5, 3)], [(4, 2, 1), (20, 5, 3)]]:
            with self.assertRaises(ValueError):
                compare(model, choices)

    def test_interpolation_preserves_bounds_and_training(self):
        name = eligible_players(self.shots)[0]
        model, _ = fit_player(self.shots, name)
        before = model.steps[-1][1].coef_.copy()
        observed, grid, values = interpolated_rates(self.shots, name)
        self.assertGreater(len(grid), 0)
        self.assertAlmostEqual(values[0], observed.rate.iloc[0])
        self.assertAlmostEqual(values[-1], observed.rate.iloc[-1])
        self.assertTrue(((values >= 0) & (values <= 1)).all())
        np.testing.assert_array_equal(before, model.steps[-1][1].coef_)

    def test_shot_frequency_sums_to_one(self):
        mix = shot_mix(self.shots, eligible_players(self.shots)[0])
        self.assertAlmostEqual(mix.share.sum(), 1)


if __name__ == "__main__":
    unittest.main()

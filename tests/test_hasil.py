"""Check the published pilot metrics offline, without downloads or training."""

import json
from pathlib import Path
from statistics import mean, stdev
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "hasil"


def read(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))


class PublishedResults(unittest.TestCase):
    def test_five_seeds_and_confusion_matrices(self):
        variants = read("ablation/comparison.json")
        fusion = read("fusi/metrics.json")
        self.assertEqual(variants["split"], fusion["split"])
        self.assertEqual(variants["mask_seeds"], fusion["mask_seeds"])
        for report in (variants, fusion):
            self.assertEqual(report["seeds"], [42, 43, 44, 45, 46])
            for model in report["models"].values():
                runs = model["runs"]
                self.assertEqual([row["seed"] for row in runs], report["seeds"])
                for run in runs:
                    matrix = run["confusion_matrix"]
                    self.assertEqual(list(map(sum, matrix)), [10, 10, 10])
                    correct = [matrix[i][i] for i in range(3)]
                    predicted = list(map(sum, zip(*matrix)))
                    f1 = mean(2 * c / (10 + p) for c, p in zip(correct, predicted))
                    self.assertAlmostEqual(f1, run["macro_f1"])
                    self.assertAlmostEqual(sum(correct) / 30, run["accuracy"])
                    self.assertEqual(len(run["per_mask_f1"]), len(report["mask_seeds"]))
                    self.assertAlmostEqual(mean(run["per_mask_f1"]), run["masked_macro_f1"])
                for metric in ("macro_f1", "accuracy", "masked_macro_f1"):
                    values = [run[metric] for run in runs]
                    self.assertAlmostEqual(mean(values), model[metric]["mean"])
                    self.assertAlmostEqual(stdev(values), model[metric]["sample_sd"])

    def test_independent_rocket_and_single_runs(self):
        rocket = read("rocket/metrics.json")
        comparison = read("fusi/metrics.json")["models"]["rocket"]["runs"]
        self.assertEqual(len(rocket["runs"]), len(comparison))
        for standalone, row in zip(rocket["runs"], comparison):
            self.assertEqual(standalone["seed"], row["seed"])
            self.assertEqual(standalone["test"]["confusion_matrix"], row["confusion_matrix"])
        ablation = read("ablation/comparison.json")["models"]
        for directory in ("hybrid", "skeleton-haa4d"):
            solo = read(directory + "/metrics.json")
            model = ablation[solo["model"]["variant"]]
            same_seed = next(run for run in model["runs"] if run["seed"] == solo["seed"])
            self.assertEqual(same_seed["confusion_matrix"], solo["test"]["confusion_matrix"])

    def test_games_are_held_out_once(self):
        data = read("skillcorner/metrics.json")
        games = set()
        for fold in data["folds"]:
            train, test = set(fold["train_games"]), set(fold["test_games"])
            self.assertFalse(train & test)
            self.assertEqual((len(train), len(test)), (8, 2))
            self.assertFalse(test & games)
            games.update(test)
        self.assertEqual(len(games), data["n_games"])
        for fold in data["folds"]:
            self.assertEqual(set(fold["train_games"] + fold["test_games"]), games)
        self.assertEqual(sum(f["test_n"] for f in data["folds"]), data["n_attempts"])
        self.assertEqual(data["n_recorded_shot_events"] - data["n_excluded_non_fga"],
                         data["n_attempts"])
        self.assertEqual(data["n_team_scores_validated"], 2 * len(games))


if __name__ == "__main__":
    unittest.main()

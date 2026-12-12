"""Regression checks for the evaluation protocol and the motion gate."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from eksperimen.model import GatedMotionNet, VARIANTS, motion_signals
from eksperimen.skeleton import Clip, load_henu, make_splits
from eksperimen.strategy import FEATURES, field_goal


class MotionTest(unittest.TestCase):
    def test_reversal_and_invalid_neighbors(self):
        # One joint moves to the right, reverses, disappears, and reappears.
        inputs = torch.tensor([[[0., 2., 1., 90., 1.],
                                [0., 0., 0., 0., 0.],
                                [1., 1., 1., 0., 1.]]])
        changes, cues = motion_signals(inputs)
        torch.testing.assert_close(changes[0, 0], torch.tensor([0., 2., -1., 0., 0.]))
        torch.testing.assert_close(cues[0, 2], torch.tensor([0., 0., 1., 0., 0.]))
        for variant in VARIANTS[1:]:
            weights = GatedMotionNet(3, 3, variant).motion_weight(cues)
            self.assertTrue(torch.all(weights >= 0))
            self.assertTrue(torch.all(weights <= cues[:, :1]))

    def test_ablation_and_odd_lengths(self):
        torch.manual_seed(42)
        model = GatedMotionNet(51, 3, "no_turn").eval()
        cues = torch.rand(2, 3, 31)
        before = model.motion_weight(cues)
        cues[:, 2] = 0
        torch.testing.assert_close(model.motion_weight(cues), before)
        for length in (4, 31, 32):
            logits = model(torch.zeros(2, 51, length))
            self.assertEqual(logits.shape, (2, 3))
            self.assertTrue(torch.isfinite(logits).all())


class DataTest(unittest.TestCase):
    def test_partitions_are_disjoint(self):
        clips = [Clip(f"{c}-{i}", c, np.empty(0), official_index=i)
                 for c in range(3) for i in range(20)]
        parts = make_splits(clips, "haa4d", 42)
        self.assertEqual([len(part) for part in parts], [24, 6, 30])
        self.assertEqual(sorted(np.concatenate(parts).tolist()), list(range(60)))
        self.assertTrue(all(clips[i].official_index >= 10 for i in parts[2]))
        grouped = [Clip(f"{i}-{c}", c, np.empty(0), subject=str(i))
                   for i in range(20) for c in range(3)]
        parts = make_splits(grouped, "henu", 42)
        people = [{grouped[i].subject for i in part} for part in parts]
        self.assertEqual(sum(map(len, people)), len(set.union(*people)))

    def test_henu_mapping_cannot_split_a_known_subject(self):
        row = {"label": 0, "frame_dir": "01_d_1", "keypoint": []}
        with patch("eksperimen.skeleton.load_henu_annotations", return_value=[row]), \
             patch("eksperimen.skeleton.load_subject_map", return_value={"01_d_1": "2"}):
            with self.assertRaisesRegex(ValueError, "bertentangan"):
                load_henu(None, 32, None)

    def test_shot_filter_and_outcome_exclusion(self):
        self.assertTrue(field_goal({"outcome": True, "fouled": True}))
        self.assertFalse(field_goal({"outcome": False, "fouled": True}))
        self.assertTrue(field_goal({"outcome": False, "fouled": False}))
        forbidden = {"outcome", "made", "blocked", "contestLevel", "fouled", "shotQuality"}
        self.assertTrue(forbidden.isdisjoint(FEATURES))


if __name__ == "__main__":
    unittest.main()

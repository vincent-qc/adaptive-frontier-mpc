import unittest
import numpy as np
from src.learner_scorer import LearnerScorer


class NoveltyDiscountTest(unittest.TestCase):
    def test_discount_applies_to_frontier_and_residual(self):
        trajectories = np.zeros((1, 3, 2))
        for discount in (0.9, 1.0):
            scorer = LearnerScorer(2, 1, novelty_discount=discount)
            scorer.score_state = lambda states: np.array([0.2, 0.8, 0.4])
            expected = discount * 0.8 + 0.05 / 3 * (
                0.2 + discount * 0.8 + discount ** 2 * 0.4)
            self.assertAlmostEqual(scorer.score_trajectories(trajectories)[0], expected)
        self.assertEqual(LearnerScorer(2, 1).novelty_discount, 0.9)
        for invalid in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                LearnerScorer(2, 1, novelty_discount=invalid)


if __name__ == '__main__':
    unittest.main()

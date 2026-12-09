import unittest
from scripts.render_tabular_results import ROOT, evaluation_points, pure_result


class TabularResultsTests(unittest.TestCase):
    def test_reverse_pair_keeps_draws_and_recomputes_score(self):
        self.assertEqual(pure_result(dict(engine='PVS Heuristic', opponent='Pure NNUE',
                                         wins=53, draws=6, losses=91)),
                         (91, 6, 53, 100 * 94 / 150))

    def test_evaluation_uses_matching_run_and_stops_at_85h_milestone(self):
        points = evaluation_points(ROOT / 'docs/pure_rl_milestones/xiangqi_pvs_nnue_milestones.csv')
        self.assertEqual(len(points), 19)
        self.assertEqual(points[-1], (8.5, 8.5033, 70.4, 1170))
        self.assertTrue(all(p[0] <= 8.5 for p in points))
        gomoku = evaluation_points(ROOT / 'docs/pure_rl_milestones/gomoku_pvs_nnue_milestones.csv')
        self.assertEqual([p for p in gomoku if p[0] == 7.5], [(7.5, 7.502, 47.2, 1088)])

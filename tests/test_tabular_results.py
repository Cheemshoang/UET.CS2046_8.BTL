import unittest
from scripts.render_tabular_results import ROOT, loss_points, pure_result


class TabularResultsTests(unittest.TestCase):
    def test_reverse_pair_keeps_draws_and_recomputes_score(self):
        self.assertEqual(pure_result(dict(engine='PVS Heuristic', opponent='Pure NNUE',
                                         wins=53, draws=6, losses=91)),
                         (91, 6, 53, 100 * 94 / 150))

    def test_loss_omits_placeholders_and_repeated_ttt_checkpoint(self):
        points = loss_points(ROOT / 'docs/milestones_summary.csv')
        self.assertEqual(len(points), 15)
        self.assertTrue(all(p[1] > 0 for p in points))
        self.assertEqual([p for p in points if p[0] == 'tic_tac_toe'],
                         [('tic_tac_toe', 34, .2509, .0717)])

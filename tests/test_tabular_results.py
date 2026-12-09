import unittest
import csv
from unittest.mock import patch
from scripts.render_tabular_results import slide_tables
from scripts.render_tabular_results import ROOT, evaluation_points, pure_result


class TabularResultsTests(unittest.TestCase):
    def test_slide_tables_keep_games_separate_and_use_1000ms_external(self):
        tables = {}
        with (ROOT / 'paper/data/equal_time_statistics.csv').open() as f:
            rows = list(csv.DictReader(f))
        with patch('scripts.render_tabular_results.tabular',
                   side_effect=lambda name, header, rows: tables.update({name: rows})):
            slide_tables(rows)
        self.assertEqual(tables['slides_internal_gomoku'][0][1], r'\textbf{48.7}')
        self.assertEqual(tables['slides_internal_xiangqi'][0][1], r'\textbf{81.3}')
        self.assertEqual(tables['slides_external_gomoku'][0], ['AB', '31.0', '24.0', '12.0'])
        self.assertEqual(tables['slides_external_xiangqi'][0], ['AB', '35.5', '1.5', '0.0'])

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

import json
import re
import tempfile
import unittest
from pathlib import Path

from src.reporting.export import export_report
from src.simulation.config import default_config


class ReportTests(unittest.TestCase):
    def test_offline_report_embeds_safe_data(self):
        players = default_config("tic_tac_toe")["players"]
        players[0]["name"] = '</script><script>alert(1)</script>/* REPORT_CSS */'
        match = {"game": {"name": "tic_tac_toe", "size": 3, "connect": 3},
                 "seed": 42, "players": players, "moves": [], "result": -1,
                 "reason": "technical_loss", "error": "fixture failure", "winning_line": [], "final_board": [0] * 9}
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            export_report(directory, [match], {})
            page = (directory / "report.html").read_text(encoding="utf-8")
            payload = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', page, re.S)[1]
            self.assertEqual(json.loads(payload)["matches"][0]["players"][0]["name"], players[0]["name"])
            self.assertNotIn("<script>alert(1)</script>", page)
            self.assertNotRegex(page, r'<(?:script|link)[^>]+(?:src|href)=')
            self.assertNotIn("fetch(", page)
            self.assertIn('class="board-grid"', page)
            self.assertIn("board-stone", page)
            self.assertIn("technical_loss", (directory / "summary.csv").read_text(encoding="utf-8"))

    def test_expanded_csv_columns_and_ieee_latex_export(self):
        from scripts.plot_ieee import generate_latex_tables, load_run_data
        from src.reporting.export import CSV_COLUMNS
        players = default_config("tic_tac_toe", "mcts")["players"]
        match = {
            "game": {"name": "tic_tac_toe", "size": 3, "connect": 3},
            "seed": 42,
            "players": players,
            "moves": [
                {"move": [1, 1], "player": 1, "elapsed_ms": 12.5, "think_ms": 10.2, "metrics": {"nodes": 55, "cutoffs": 12, "depth": 9}},
                {"move": [0, 0], "player": -1, "elapsed_ms": 18.0, "think_ms": 16.4, "metrics": {"nodes": 200, "iterations": 1000, "c": 1.4, "candidates": [{"move": [0, 0], "wins": 500, "visits": 1000, "score": 0.5, "uct": 0.6}]}},
            ],
            "result": 0,
            "reason": "normal",
            "error": None,
            "winning_line": [],
            "final_board": [0] * 9,
        }
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "games.jsonl").write_text(json.dumps(match) + "\n", encoding="utf-8")
            export_report(directory, [match], {})
            csv_text = (directory / "summary.csv").read_text(encoding="utf-8")
            header = csv_text.splitlines()[0].split(",")
            self.assertEqual(header, CSV_COLUMNS)
            rows, matches = load_run_data(directory)
            tex = generate_latex_tables(directory, rows, matches)
            self.assertTrue(tex.exists())
            self.assertIn("\\begin{tabular}", tex.read_text(encoding="utf-8"))

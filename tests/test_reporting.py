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

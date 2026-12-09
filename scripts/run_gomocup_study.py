"""Calibrate the paper's fixed Gomoku players against published Freestyle15 anchors."""

import copy
import hashlib
import json
import zipfile
from pathlib import Path

from scripts.evaluate_external_elo import (
    GomocupEngineAgent, _download_file, _discover_pbrain_exe, verify_gomocup_engine,
)
from scripts.run_heuristic_study import ROOT, run_dataset
from scripts.run_pure_nnue_study import configurations

ANCHORS = (
    ("EULRING16", "EULRING 2016", 1268, "3.0"),
    ("PELA23", "PELA 2023", 1549, "7.9"),
)


class RatedGomocupAgent(GomocupEngineAgent):
    """A protocol failure invalidates the game rather than substituting a random bot."""

    def select_move(self, state, legal_moves, budget, rng):
        try:
            decision = super().select_move(state, legal_moves, budget, rng)
            if decision.metrics.get("fallback"):
                raise RuntimeError(f"External engine failed: {self.engine_name}")
            return decision
        finally:
            # BotWorker does not close strategy resources; leave no child between turns.
            self.close()


def configurations_for(anchors):
    ab_pair, mcts_pair = configurations("gomoku")
    players = (ab_pair["players"][0], mcts_pair["players"][0], ab_pair["players"][1])
    pairs = []
    for i, player in enumerate(players):
        for j, anchor in enumerate(anchors):
            if i < 2 and j == 1:
                continue
            config = copy.deepcopy(ab_pair)
            config["seed"] = 260042 + i * 1000 + j * 100
            config["players"] = [copy.deepcopy(player), {
                "name": anchor["name"],
                "strategy": "scripts.run_gomocup_study:RatedGomocupAgent",
                "params": {k: anchor[k] for k in (
                    "exe_path", "official_elo", "engine_name", "movetime_ms")},
                "budget": {"timeout_seconds": 30},
            }]
            pairs.append(config)
    return pairs


def main():
    anchors = []
    for ident, name, elo, version in ANCHORS:
        base = ROOT / "runs/external_engines/gomocup" / ident
        archive = base.with_suffix(".zip")
        url = f"https://download.gomocup.com/ai/{ident}.zip"
        _download_file(url, archive, min_bytes=2048)
        base.mkdir(parents=True, exist_ok=True)
        if _discover_pbrain_exe(base) is None:
            with zipfile.ZipFile(archive) as z:
                z.extractall(base)
        exe = _discover_pbrain_exe(base)
        if exe is None:
            raise RuntimeError(f"No engine executable: {ident}")
        ok, _, detail = verify_gomocup_engine(exe, movetime_ms=200)
        if not ok:
            raise RuntimeError(f"Engine self-test failed: {name}: {detail}")
        anchors.append(dict(id=ident, name=name, engine_name=name, version=version,
                            official_elo=elo, exe_path=str(exe.resolve()), movetime_ms=200,
                            download_url=url, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                            exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), self_test=detail))
        print("ANCHOR VERIFIED", name, elo, flush=True)
    snapshot = {"source": "https://gomocup.org/elo-ratings/", "accessed": "2026-12-08",
                "rating_pool": "Freestyle15", "anchors": anchors,
                "interpretation": "Local calibrated performance estimates, not official Gomocup entries; local time controls and starting positions differ."}
    snapshot_path = ROOT / "paper/data/gomocup_anchors.json"
    if (ROOT / "paper/data/experiments/p_gomocup_gomoku_200/summary.json").exists():
        previous = json.loads(snapshot_path.read_text())
        for a, b in zip(previous["anchors"], anchors):
            if any(a[k] != b[k] for k in ("id", "official_elo", "archive_sha256", "exe_sha256", "movetime_ms")):
                raise ValueError("Cached calibration used different reference engines")
    else:
        snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n")
    run_dataset("p_gomocup_gomoku_200", configurations_for(anchors))


if __name__ == "__main__":
    main()

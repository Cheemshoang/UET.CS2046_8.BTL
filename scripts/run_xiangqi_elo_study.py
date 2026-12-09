"""100-game Pure NNUE reference test on Fairy-Stockfish's nominal UCI_Elo scale."""

import copy
import hashlib
import json

from scripts.evaluate_external_elo import (
    FairyStockfishXiangqiAgent, ensure_fairy_stockfish, probe_fairy_stockfish,
)
from scripts.run_heuristic_study import ROOT, CONFIGS, run_dataset


class RatedFairyAgent(FairyStockfishXiangqiAgent):
    def select_move(self, state, legal_moves, budget, rng):
        try:
            decision = super().select_move(state, legal_moves, budget, rng)
            if decision.metrics.get("fallback"):
                raise RuntimeError("Fairy-Stockfish protocol failed")
            return decision
        finally:
            self.close()


def configurations(probe):
    template = json.loads((CONFIGS / "h_neural_pairs_xiangqi.json").read_text())[0]
    pairs = []
    for i, elo in enumerate((1500, 2000)):
        if not probe["min_elo"] <= elo <= probe["max_elo"]:
            raise ValueError("Requested strength outside supported UCI_Elo range")
        config = copy.deepcopy(template)
        config["seed"] = 272042+i*1000
        config["players"] = [config["players"][1], {
            "name": f"Fairy-Stockfish 14 (nominal UCI_Elo {elo})",
            "strategy": "scripts.run_xiangqi_elo_study:RatedFairyAgent",
            "params": {"exe_path": probe["exe_path"], "target_elo": elo,
                       "rank_base": probe["rank_base"], "movetime_ms": 200},
            "budget": {"timeout_seconds": 30},
        }]
        pairs.append(config)
    return pairs


def main():
    exe = ensure_fairy_stockfish(ROOT / "runs/external_engines")
    probe = probe_fairy_stockfish(exe)
    probe.update(exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                 interpretation="Nominal UCI_Elo reference scale; not a validated world Xiangqi rating")
    (ROOT / "paper/data/xiangqi_elo_reference.json").write_text(json.dumps(probe, indent=2)+'\n')
    print("REFERENCE VERIFIED", probe["engine_id"], probe["min_elo"], probe["max_elo"], flush=True)
    run_dataset("p_elo_xiangqi_100", configurations(probe))


if __name__ == "__main__":
    main()

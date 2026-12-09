"""Replace the archived hybrid NNUE player with fixed Pure-RL checkpoints."""

import hashlib
import json
from pathlib import Path

from scripts.run_heuristic_study import CONFIGS, ROOT, run_dataset


def configurations(game):
    pairs = json.loads((CONFIGS / f"h_neural_pairs_{game}.json").read_text())
    weights = Path(f"src/neural/weights/pure_rl/nnue_{game}.nnue")
    manifest = json.loads((ROOT / weights.parent / "manifest.json").read_text())
    checkpoint = next(w for w in manifest["weights"] if w["dest"] == weights.name)
    if hashlib.sha256((ROOT / weights).read_bytes()).hexdigest() != checkpoint["sha256"]:
        raise ValueError(f"Checkpoint hash differs: {weights}")
    for config in pairs:
        player = config["players"][1]
        player["name"] = f"PVS + Pure NNUE ({checkpoint['milestone']})"
        player["params"].update(eval_mode="pure_nnue", use_cpp=True,
                                nnue_weights=weights.as_posix())
    return pairs


def main():
    for game in ("ttt", "gomoku"):
        run_dataset(f"p_neural_pairs_{game}", configurations(game))


if __name__ == "__main__":
    main()

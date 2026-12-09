# Preliminary 50-game Tic-tac-toe dataset

This is a fixed-configuration preliminary run, not a completed parameter sweep or held-out comparison of five UCT variants.

- Run: `20261130-104618-a0b15734`.
- Engine commit: `ca8401b27033a72dda493281494a350d0575b493`.
- Configuration: `configs/paper/ttt_50_standard.json` at the repository root.
- MCTS: standard UCT, c=1.4, 1,000 iterations/decision, random rollout.
- Opponent: depth-9 Alpha-Beta, move ordering on, TT and iterative deepening off.
- Fifty games, seeds 50042–50091, 25 games per side, one match worker.
- Measured CLI wall time: 10.953 seconds, including report generation.
- MCTS outcome: 0 wins, 49 draws, 1 loss; no technical failures.

`ttt50_games.jsonl` preserves all raw matches. `ttt50_matches.csv` maps results to MCTS identity after side swaps. `ttt50_summary.json` contains settings, environment, aggregates, the raw-log SHA-256, a root example, and the loss-rate Wilson interval. All final boards and outcomes were checked by replaying the raw records through the engine.

Reproduce from the repository root:

```powershell
uv run deletemyai run configs/paper/ttt_50_standard.json --jobs 1 --output runs/paper/preliminary-ttt50
```

Generate the summary and chart from the actual new run directory:

```powershell
uv run python -m scripts.report_ttt50 runs/paper/preliminary-ttt50/<run-id> --wall-seconds <measured-command-seconds>
```

The wall-time argument is an externally measured observation; the analysis script does not independently time the simulation. Rerunning regenerates these preliminary dataset files and `paper/figures/ttt50_outcomes.pdf` / `.png`. Seeded outcomes should repeat when the same implementation completes without timeout; timing depends on the machine and load.

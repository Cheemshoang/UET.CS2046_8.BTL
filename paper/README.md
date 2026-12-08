# IEEE paper sources

Build from this directory with:

    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

This requires a LaTeX distribution with IEEEtran, BibTeX, and the packages declared in main.tex (including algorithmic and booktabs). The repository environment uses MiKTeX with latexmk and Perl. Shell escape is not required. Overleaf can compile the source bundle with main.tex as the main document.

The submission source bundle contains main.tex, references.bib, this README, tables, and PDF figures. Keep these relative paths when extracting it. Auxiliary build files and a precompiled PDF are not required to build the source bundle. Raw experiments are stored separately in the repository.

Repository deliverables are `paper/main.pdf`, `output/paper-source.zip`, and `output/paper-data.zip`. The source bundle was tested by extraction and a clean local build. The data bundle preserves the repository-relative paths of configs, archived logs, summaries, certificates, analysis scripts, and the paper plan; use the matching repository engine commit to rerun simulations.

## Reproducing figures and tables

From the repository root, install the existing plotting extra, then regenerate the assets:

    uv sync --extra plot
    uv run python -m scripts.render_paper_results
    uv run python -m scripts.render_heuristic_results

The renderer uses verified summaries under paper/data/experiments, the matched-position search-cost dataset, and the Xiangqi opening-cost calibration. Complete normal games are replayed before aggregation; partial or technically faulty cohorts are excluded from strength charts. Repeating a run is not necessary just to rebuild the PDF.

Each archived experiment provides its resolved settings, seeds, side schedule, source run, commit, raw-log SHA-256, JSON summary, CSV aggregates, and compressed move logs. See paper/data/experiments/README.md and docs/paperplan.md from the repository root for commands and protocol changes. Pilot data under paper/data/pilots and fixed-position calibration under paper/data/xiangqi_cost are separate from the main match counts.

All main cohorts use 50 games with 25 games per side. The Xiangqi extension uses the budget declared before its match outcomes: standard UCT, c=1.4, 64 iterations, rollout cutoff 8, and the engine's 120 capture-free-ply limit. The earlier 30/60 setting is retained only as an opening-cost calibration point. These settings are not separately tuned Xiangqi optima.

## Scope of the evidence

Tic-tac-toe's exact state-value certificate is separate from sampled match results. The all-action baseline verifies its 1,000-iteration policy. The new heuristic-tree study verifies the selected c=1.4, 100-iteration policy across both sides, resetting RNG seed 42 at every decision. Each certificate applies to its fixed policy and budget. Xiangqi uses the implemented experimental draw rules; repetition results do not establish tournament-rule equivalence.
## Neural extension and presentation

Training-checkpoint figures use aggregate tournament summaries and can be rebuilt with python -m scripts.plot_neural_evidence. The new three-engine round robin includes per-match replay logs and fixed NNUE weight hashes.

Build main.tex and supplement.tex separately with latexmk -pdf. In slides/, build talk.tex and notes.tex separately with latexmk -xelatex. The speaker notes use the Arial font for Vietnamese. The slides source bundle retains the sibling figures/ and tables/ directories.

## Heuristic-tree study

The updated study contains 2,400 games in 48 side-balanced cohorts. Its datasets use the h_ prefix under paper/data/experiments. The main paper uses these results, while the supplement retains the earlier baselines and training-checkpoint evidence.

Run or resume the campaign from the repository root with:

    python -m scripts.run_heuristic_study

Completed verified datasets are reused. To collect a fresh repeat of a particular configuration, run the existing CLI with its config, for example:

    python -m src.cli run configs/paper/heuristic/h_validation_gomoku.json --output runs/repeat-gomoku --jobs 4

Regenerate the new figures, tables, and results text with:

    python -m scripts.render_heuristic_results

The Xiangqi reference configurations are h_xiangqi_ab.json and h_xiangqi_rollout.json in configs/paper/heuristic. They preserve the fixed opponents, seeds, search budgets, side schedules, and draw limits for subsequent NNUE comparisons. Search configurations and weight hashes accompany the results.

## Pure-NNUE Xiangqi follow-up

The separate `h_neural_pairs_xiangqi.json` protocol fixes the shipped Pure-RL 8.5-hour Xiangqi checkpoint at `src/neural/weights/pure_rl/nnue_xiangqi.nnue`, PVS depth 4, quiescence, and a nominal top-16 candidate cap. It schedules 50 games against depth-3 alpha-beta and 50 against heuristic-tree MCTS at 64 iterations and rollout cutoff 8, with 25 games per side in each pairing. These are configured-budget comparisons, not equal-time trials. Pure NNUE uses the raw network logit scaled by 400 without an additive handcrafted static score; search still uses ordering and candidate filtering.

Run from the repository root, using the existing installed simulation dependencies and native C++ backend:

    python -c "import json; from pathlib import Path; from scripts.run_heuristic_study import run_dataset; run_dataset('h_neural_pairs_xiangqi', json.loads(Path('configs/paper/heuristic/h_neural_pairs_xiangqi.json').read_text()))"
    python -m scripts.render_xiangqi_neural_results

The renderer requires complete replay-verified cohorts and checks every NNUE decision's native backend and evaluation mode. It writes `xiangqi_neural_results.tex`, the three-engine Xiangqi figure, the W/D/L and thinking-time table, and `data/xiangqi_neural_study.json` with the checkpoint hash and source provenance. The earlier alpha-beta--MCTS pairing is reused as an explicitly labeled reference; the Tic-tac-toe and Gomoku results retain their earlier hybrid NNUE checkpoints. To collect a new repeat rather than reuse an archive, run the CLI with the same config and a new output directory, then aggregate it under a new dataset name.

The completed follow-up recorded 50 wins, no draws, and no losses against each opponent, with no technical failures. All 3,650 NNUE decisions used the native pure evaluator and completed depth 4. The main study now contains 2,500 games in 50 cohorts; including the separately retained 2,450-game classical baseline gives 4,950 archived main games. The four pilot games are excluded. Fresh PDF and follow-up validation are recorded in `data/xiangqi_neural_validation.json`; `data/validation.json` retains the historical classical-baseline checks.

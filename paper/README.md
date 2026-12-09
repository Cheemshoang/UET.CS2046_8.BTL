# Current paper and slides: tabular revision (2026-12-09)

Result charts and their confidence-interval displays have been replaced by
LaTeX tabular tables of W/D/L and score. Tables stay in the corresponding
section rather than floating to the end. Section III-C now contains:
1. PVS configuration and NNUE architecture/checkpoint provenance.
2. Pure-RL training protocol and the archived training-loss line plot.
3. Internal PVS verification and direct Pure NNUE--PVS Heuristic results.

Regenerate the current tables and loss figure from the repository root:

    python -m scripts.render_tabular_results
    python -m unittest tests.test_tabular_results

The result tables use `paper/data/equal_time_statistics.csv` (5,400 internal
and 7,200 external games; 150/100 games per internal/external condition).
The existing raw-log collector remains `scripts/render_equal_time_results.py`;
its former charts are no longer included in the paper or slide source bundles.

At the user's request, the loss plot reads `nnue_loss` and `actual_train_hours`
from `docs/milestones_summary.csv`. It uses 15 unique trained checkpoints,
excludes generation-zero placeholder losses and collapses repeated Tic-tac-toe
rows. Both axes are linear; lines connect actual points without smoothing or
regression. This is an archived milestone summary, not a per-generation trace
of the evaluated Pure-RL 7.5/8.5-hour checkpoints.

Build `main.tex` with `latexmk -pdf`; build `slide.tex`, `slides/talk.tex` and
`slides/notes.tex` with `latexmk -xelatex` from their respective directories.
`output/paper-source.zip` and `output/slides-source.zip` contain current sources.
`output/paper-data.zip` remains local and ignored because it exceeds GitHub's
100-MiB blob limit. No data ZIP is added to Git by this revision.

Full replay was previously completed for the first 1,800 internal games only;
the other record checks cover counts, results, openings and side balance.
Training hardware details were supplied by the authors.

The sections below document historical experiments and remain provenance only;
their match counts, Elo estimates and fixed budgets are not the current primary
analysis.

---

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

The three-engine comparisons include per-match replay logs and fixed NNUE weight hashes.

Build main.tex and supplement.tex separately with latexmk -pdf. In slides/, build talk.tex and notes.tex separately with latexmk -xelatex. The speaker notes use the Arial font for Vietnamese. The slides source bundle retains the sibling figures/ and tables/ directories.

## Heuristic-tree study

The updated study contains 2,200 games in 44 side-balanced cohorts. Its datasets use the h_ prefix under paper/data/experiments. The main paper uses these results, while the supplement retains the earlier baselines and additional heuristic-tree evidence.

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

The renderer requires complete replay-verified cohorts and checks every NNUE decision's native backend and evaluation mode. It writes `xiangqi_neural_results.tex`, the three-engine Xiangqi figure, the W/D/L and thinking-time table, and `data/xiangqi_neural_study.json` with the checkpoint hash and source provenance. The earlier alpha-beta--MCTS pairing is reused as an explicitly labeled reference; the earlier Tic-tac-toe and Gomoku hybrid checkpoints remain archived as upgrade references. To collect a new repeat rather than reuse an archive, run the CLI with the same config and a new output directory, then aggregate it under a new dataset name.

The completed follow-up recorded 50 wins, no draws, and no losses against each opponent, with no technical failures. All 3,650 NNUE decisions used the native pure evaluator and completed depth 4. At that stage, the main study contained 2,500 games in 50 cohorts; including the separately retained 2,450-game classical baseline gives 4,950 archived main games. The four pilot games are excluded. Fresh PDF and follow-up validation are recorded in `data/xiangqi_neural_validation.json`; `data/validation.json` retains the historical classical-baseline checks.


## Pure NNUE and external Gomoku calibration

The follow-up compares the Pure-RL Tic-tac-toe (0.25h) and Gomoku (7.5h) checkpoints with the archived hybrid NNUE results. Each new pairing retains the same opponent, search budgets and match seeds: 50 games, 25 per side. Run `python -m scripts.run_pure_nnue_study` from the repository root. The complete new datasets add 200 games in four cohorts.

`python -m scripts.run_gomocup_study` collects 200 Gomoku reference games (150 for the common-opponent primary view and 50 for sensitivity): Alpha-Beta depth 2 and heuristic-tree MCTS at 5000 iterations each face EULRING 2016 for 50 games; Pure NNUE depth 4 faces EULRING 2016 and PELA 2023 for 50 games each. The budget revision selects complete scheduled cohorts; excluded source games stay in the original run folder and in data/gomocup_excluded_100.jsonl.gz, with provenance in data/gomocup_budget_revision.json; they are not counted as primary calibration. Official reference ratings are 1268 and 1549 in the **Freestyle15** table accessed 2026-12-08. Do not substitute the Freestyle20 table or a chess Elo scale. The snapshot and downloaded binary hashes are in `data/gomocup_anchors.json`; third-party executables stay in ignored `runs/external_engines/`.

Reference engines receive 200 ms per move and restart on each decision, receiving the full current board. Local engines retain their configured search budgets. The resulting Elo estimates describe this local protocol; they are not official Gomocup entries. Intervals condition on fixed reference ratings and model assumptions. Deterministic repeated openings and different hardware/time controls limit transfer to tournament strength. Tic-tac-toe uses an internal Bradley-Terry scale with Alpha-Beta fixed at 1000 and 150 games (50 archived AB-MCTS plus 100 new Pure NNUE games). All are draws, giving equal Elo with no estimated strength difference; this is not a world rating. Exhaustive fixed-policy non-loss verification accompanies it.

If a run is interrupted, preserve its folder and use `python -m scripts.resume_paper_run <run-folder> <dataset-name>`. This validates the existing successful prefix, runs only missing games and replays completed cohorts before aggregation. The resumed batches record their interruption in metadata; elapsed wall time across the interruption is not reported as runtime.

After all four comparison and calibration datasets are complete, run `python -m scripts.render_pure_nnue_results`. It rejects incomplete cohorts, technical failures, fallback moves, mismatched checkpoint hashes and changed opponent settings. It writes the three-engine score matrices, hybrid-to-Pure score comparison, externally calibrated Gomoku Elo plot and paper tables. Ratings at 0% or 100% are shown as one-sided bounds rather than finite estimates. Together with the 100-game Xiangqi reference test below, these new 500 games bring the study to 2800 recorded games in 56 cohorts (2500 comparisons, 150 primary Gomoku reference games, 100 primary Xiangqi reference games and 50 Gomoku sensitivity games); the separate classical baseline adds 2150 archived games.


`python -m scripts.run_xiangqi_elo_study` runs exactly 100 additional games for the fixed Pure NNUE Xiangqi checkpoint, 50 each against Fairy-Stockfish 14 at nominal UCI_Elo 1500 and 2000 (25 per side). The reference uses one thread, 32 MiB hash and 200 ms per move, and restarts with the full position per decision. Its executable hash and protocol probe are saved in `data/xiangqi_elo_reference.json`. This is an engine-relative **nominal** Elo estimate, not a validated world Xiangqi rating or the Gomocup scale. Tables and the separate-scale Elo figure are generated by `scripts.render_pure_nnue_results`. Protocol failures invalidate games; no random fallback is accepted.


## Updated Beamer presentation

`slide.tex` is the canonical Copenhagen Beamer source (14pt, 16:9, Vietnamese). The updated deck has 24 slides: 21 main slides and 3 backup slides. It covers Pure NNUE, incremental accumulators, the Gomoku score increase from 28% to 62%, the 150-game common-EULRING Gomoku view, and the 100-game nominal Xiangqi reference test. Internal, Gomocup-calibrated and nominal engine-relative Elo are labeled separately. The notes PDF has 23 pages because the outline has no speaker note.

Build `paper/slides/talk.tex` and `paper/slides/notes.tex` with XeLaTeX (Arial required), or compile `paper/slide.tex` directly from `paper/`. The slide-only plots can be regenerated from verified paper results with `python -m scripts.render_slide_results`; no new matches are required. Deliverables are `paper/slide.pdf`, `paper/slides/talk.pdf`, `paper/slides/notes.pdf`, and `output/slides-source.zip`.


## UCT policy scope

The active runtime, web controls, study configs and documents retain only `standard`, `no_sqrt` and `no_log`. Tree filtering and rollout remain independent settings. The revised study retains whole 50-game cohorts without changing any game decisions. Five variant datasets now contain 150 games each; 500 games outside the retained policies are excluded from current counts and kept in the ignored original-archive backup. `data/uct_scope_revision.json` records the original hashes, retained counts and archive locations. The current paper has 2800 recorded games (2500 comparisons, 250 primary calibration and 50 reference-sensitivity games); including the 2150-game classical baseline gives 4950 primary archived games. Historical validation files describe their original scope; `data/uct_removal_validation.json` records the current checks.

The legacy `bias_weight` argument is accepted solely so existing archived configs can still be replayed. None of the three active UCT formulas uses it. Existing Pure NNUE and Elo results retain their original experiment-source hashes; the scope update changes no NNUE checkpoints or recorded outcomes.


## Common-reference Elo view

The primary Gomoku Elo figure now uses EULRING 2016 for all three players: exactly 50 games per player, 25 per side, 150 total. Pure NNUE scores 25/0/25 and has estimated Elo 1268 on this reference. This view was selected after inspecting the two-reference results and is an exploratory reanalysis, not a new independent validation. The 50 Pure NNUE games against PELA remain in the original 200-game archive and the paper's reference-sensitivity paragraph: 6/0/44, and pooled two-reference Elo 1248.3 +/-78.2. No game records or outcomes are deleted or changed. The study still contains 2800 recorded games: 2500 comparisons, 250 primary calibration games (150 Gomoku + 100 Xiangqi) and 50 Gomoku sensitivity games. Earlier references to 200 Gomoku calibration games describe the collected archive, not the current primary figure.


### VS Code / LaTeX Workshop

Open the repository folder in VS Code. Workspace settings provide separate pdfLaTeX and XeLaTeX recipes. `slide.tex`, `slides/talk.tex` and `slides/notes.tex` declare their root and the `latexmk (XeLaTeX)` recipe in magic comments; `main.tex` uses the default pdfLaTeX recipe. If VS Code has not refreshed its configuration, run **Developer: Reload Window**, reopen `paper/slide.tex`, and run **LaTeX Workshop: Build LaTeX project** (Ctrl+Alt+B). The same recipe has been tested from the repository root; XeLaTeX and Arial must be installed.

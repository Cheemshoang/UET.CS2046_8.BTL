# Bounded paper experiments

The e-prefixed datasets contain the classical baseline study (2,450 games in 49 cohorts). The h-prefixed datasets contain the heuristic-tree study (2,400 games in 48 cohorts). Together they provide 4,850 main games in 97 cohorts across 26 datasets. Preliminary games, pilots, and exhaustive state checks remain separate.

The new study is run or resumed with python -m scripts.run_heuristic_study and rendered with python -m scripts.render_heuristic_results. Its fixed configurations are under configs/paper/heuristic, and paper/data/heuristic_study.json records source and evaluated-weight hashes for later comparisons.


These datasets are separate from `../ttt50_*`, the preliminary fixed-configuration run. The target design and current completion status are in `docs/paperplan.md` at the repository root.

Each completed dataset contains `summary.json` (settings, run, commit, environment, per-agent/per-side outcomes and timing), `aggregates.csv`, and the complete `games.jsonl.gz`. The summary records the uncompressed log's SHA-256.

Normal games are replayed through the engine before aggregation. Technical games remain in raw data and are counted separately; figure generation rejects incomplete or technically faulty cohorts. Engine code is unchanged at commit `ca8401b27033a72dda493281494a350d0575b493`.

Tuning uses seeds 42–91. Held-out UCT comparisons use 10042–10091, rollout comparisons 20042–20091, and E1 uses 30042–30091 / 30142–30191. Each main configuration has 50 games, 25 per side. Pilot records under `runs/paper/pilot-*` are excluded.

## Reproduction

Run from the repository root. The wrapper saves command output and wall time, and stops its own process tree if its limit expires:

```powershell
uv sync --extra plot
uv run python -m scripts.run_bounded_experiment configs/paper/e2_tune_ttt.json --output runs/paper/e2 --seconds 600 --jobs 4
```

Use the actual run path and measured wall time printed by the wrapper:

```powershell
uv run python -m scripts.summarize_paper_run runs/paper/e2/<run-id> e2_ttt --wall-seconds <observed-seconds>
```

Do not include timed-out partial runs in figures. Analysis validates definitions, identities, side swaps, seed ranges, terminal boards, outcomes, and MCTS visit conservation. `tests/test_paper_statistics.py` checks identity mapping, technical-loss handling, parameter-selection ties, and wall-clock interruption.

Selected settings are in `../selected_params.json`; resolved E4/E5 configurations use those settings. The manifest `../experiment_manifest.json` lists completed datasets. Missing datasets are unrun or deferred, not zero-valued results.

`e5s_gomoku` is a separate 250-game sensitivity study at 1,000 iterations, decided after diagnosing expansion-only search in primary E5 at 100 iterations. It keeps c=1.4 and the E5 seed schedule, so it is not an independent replication or another tuning grid. Do not pool its outcomes with primary E5. The Gomoku rollout comparison uses 300 iterations for both players to permit root revisits; this adjustment was recorded before collecting its outcomes.

Hardware and runtime are recorded in `../environment.json`. On Windows, the wall-limit test and bounded runs require permission to terminate their own process trees; run them outside a sandbox that blocks `taskkill`. A sandbox-only test attempt encountered a temporary log-file lock; the same five tests passed with process-tree termination permitted.

## Certificates, costs, and figures

The E12 follow-up (`e12_ttt`, `e12_gomoku`) compares each rollout separately against the unchanged alpha-beta baseline. Each game has two 50-game cohorts: random and heuristic MCTS with identical c, iteration budget, cutoff, opponent, and seed schedule 60042–60091. Tic-tac-toe uses c=0.5/I=500 versus depth 9; Gomoku c=1.4/I=300 versus depth 2/top-8/radius 1. Pilots use 910042–910043 and remain excluded. These are fresh cohorts, not pooled with E4/E5/E6. The renderer produces `paper/tables/heuristic_ab_rows.tex` and the supplementary `paper/figures/heuristic_vs_ab.pdf`/PNG. The complete table stays in the paper; the Xiangqi opening-cost plot occupies the fourth main figure.

- `../search_corpus.json` fixes the matched-position corpus. `../search_cost.csv` stores observations; `../search_cost_summary.json` averages nodes and median-of-three times. Run `python -m scripts.benchmark_search` after both E1 pilot datasets exist, without competing CPU benchmarks.
- `../ttt_state_values.csv` is the exhaustive position-value certificate. `../ttt_verification.json` records exact solving and fixed-policy MCTS verification; run `python -m scripts.verify_ttt` after selecting 3×3 parameters. These are not additional sampled games.
- `../e11_root_example.json` stores the first held-out standard-MCTS decision, including its board, seed, selected move, and candidate statistics.
- Run `python -m scripts.render_paper_results` to regenerate figures and table rows from verified summaries. Score intervals use 2,000 side-stratified bootstrap resamples, RNG 4242. An all-draw sample gives a degenerate bootstrap interval and does not establish zero loss probability.

Wall time depends on load and worker count. Outcomes and node counts should reproduce under the same implementation and seeds when no timeout occurs.

## Xiangqi calibration on 2026-12-01 (E13)

`paper/data/xiangqi_cost/` is a fixed-position timing dataset, not an additional match cohort. `protocol.json` saves all three states at plies 0/4/8 (legal continuation seed 70042), model settings and reset decision seed 42. `decisions.jsonl` records all 36 decisions; `cost.csv` preserves raw timing and root-revisit diagnostics. The summary stores its SHA-256. Run `python -m scripts.benchmark_xiangqi` sequentially without other CPU benchmarks only when collecting a new timing dataset. The observed run took 414.527 seconds.

The renderer also produces `search_efficiency.pdf`/PNG from the already archived E9 summary, without rerunning its benchmark, and `xiangqi_opening_cost.pdf`/PNG from E13. Xiangqi error bars show the range of the three position medians, not a confidence interval or playing-strength comparison. Do not compare minimax node visits with MCTS nodes as equal computational units. The E12 fixed-opponent rollout figure remains available as a supplementary asset; its complete numerical table stays in the paper.

E7/E8 pilot/main configs now use standard UCT c=1.4, 64 iterations and cutoff 8, declared before full-match outcomes to permit root revisits among 44 opening actions while fitting CPU cost. The game retains max_halfmoves=120. The older 30/60 setting is a separate calibration point and is not pooled with those matches. Pilots use 920042/920142; main seeds remain 40042/40142. Only accepted complete 50-game main cohorts belong in outcome charts.

E8 (`e8_xiangqi`) completed 50 games in 5,169.111 seconds: heuristic 12W/32D/6L, score 56%, side-stratified 95% bootstrap interval 48–64%. All 32 draws are repetitions; `../xiangqi_draw_causes.json` preserves the replay classification. There were no technical failures. Mean bot thinking times were 248.646 ms for random and 6,912.738 ms for heuristic. These conditional match averages include four-worker contention and different encountered states; E13 supplies the separate matched-position timing evidence.

E7 (`e7_xiangqi`) completed 50 games in 5,598.124 seconds (93 minutes 18 seconds), versus the pilot estimate of 58–88 minutes. Depth-three alpha-beta uses ordering, a nominal top-16 candidate cap, TT enabled, and iterative deepening disabled. Heuristic MCTS lost all 50 normal games, 25 per side; all 1,071 MCTS decisions revisited root children. Mean thinking times were 14,893.693 ms for alpha-beta and 5,335.597 ms for MCTS, at different configured search budgets rather than equal CPU time. `xiangqi_vs_ab.pdf`/PNG exports the outcomes and conditional match times. The main paper includes the E7 numerical row in the fixed-opponent table; this separate graph is supplementary.

The classical baseline archive contains 2,450 games in 49 side-balanced cohorts across 13 datasets. The preliminary 50 games remain separate (2,500 total recorded study matches). E13, exhaustive verification, and all pilots are excluded from those match counts. The original 2,000-game design is complete under the declared Xiangqi 64/8 revision; E5-S adds 250 games and E12 adds 200.

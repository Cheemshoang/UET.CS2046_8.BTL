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

The renderer uses verified summaries under paper/data/experiments, the matched-position search-cost dataset, and the Xiangqi opening-cost calibration. Complete normal games are replayed before aggregation; partial or technically faulty cohorts are excluded from strength charts. Repeating a run is not necessary just to rebuild the PDF.

Each archived experiment provides its resolved settings, seeds, side schedule, source run, commit, raw-log SHA-256, JSON summary, CSV aggregates, and compressed move logs. See paper/data/experiments/README.md and docs/paperplan.md from the repository root for commands and protocol changes. Pilot data under paper/data/pilots and fixed-position calibration under paper/data/xiangqi_cost are separate from the main match counts.

All main cohorts use 50 games with 25 games per side. The Xiangqi extension uses the budget declared before its match outcomes: standard UCT, c=1.4, 64 iterations, rollout cutoff 8, and the engine's 120 capture-free-ply limit. The earlier 30/60 setting is retained only as an opening-cost calibration point. These settings are not separately tuned Xiangqi optima.

## Scope of the evidence

Tic-tac-toe's exact state-value certificate is separate from sampled match results. Exhaustive MCTS non-loss verification applies only to the stated 1,000-iteration policy with RNG reset to 42 for each decision. It does not guarantee every seed, rollout, or budget. Xiangqi uses the implemented experimental draw rules; repetition results do not establish tournament-rule equivalence.
## Neural extension and presentation

The classical archive uses engine ca8401b. The neural figures use the reported tournament summaries at 7943ef2. Rebuild them from the repository root with python -m scripts.plot_neural_evidence in the plotting environment. Per-match neural logs are unavailable in this archive.

Build main.tex and supplement.tex separately with latexmk -pdf. In slides/, build talk.tex and notes.tex separately with latexmk -xelatex. The speaker notes use the Arial font for Vietnamese. The slides source bundle retains the sibling figures/ and tables/ directories.

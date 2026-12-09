# Equal-time benchmark results

The complete dataset contains 5,400 internal games and 7,200 external games.

| Dataset | Location | Games |
| --- | --- | ---: |
| Internal, first run, 144 workers | deliver1800/games.jsonl.gz | 1,800 |
| Internal, second run, 360 workers | extra1800/games.jsonl.gz | 1,800 |
| Internal, third run, 360 workers | third1800/games.jsonl.gz | 1,800 |
| External, 200 ms | external-complete.tar.gz | 2,400 |
| External, 500 and 1,000 ms | external-500-1000.tar.gz | 4,800 |

Extract each external archive into its own directory with `tar -xzf`.
The first archive contains four datasets under `runs/`. Their game counts are
400 in external_xiangqi, 400 in gomoku_external60, 400 in external_added,
and 1,200 in external_batch2. The second archive contains 2,400 games each
in runs/external_500 and runs/external_1000.

Each game stores its opening and subsequent moves for replay, plus per-move
timings and available search metrics. All 12,600 JSON records were read locally.
All external conditions have 100 games, comprising 50 color-reversed opening
pairs per engine and reference at each time control. External retry records
preserve the failed attempts. Full replay validation has only been completed
for the first 1,800 internal games.

The frozen Pure NNUE checkpoints are Gomoku 7.5h and Xiangqi 8.5h.
External references are EULRING 2016 (1268), PELA 2023 (1549), CARBON 2017
(1624), and Fairy-Stockfish 14 at nominal UCI_Elo settings 1350, 1800 and 2050.
Fairy-Stockfish ratings are nominal engine settings.

external_elo_7200.csv contains anchored maximum-likelihood estimates using
all three references per game and a half-game draw prior at their mean rating.
The uncertainty column is the larger side of a 95% percentile interval from
10,000 opening-pair bootstrap resamples. The 200 ms samples are stratified by
their two batches. Reference ratings are treated as fixed.

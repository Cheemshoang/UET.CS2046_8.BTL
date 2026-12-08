# NNUE và các đối thủ cổ điển

Các số liệu checkpoint dưới đây được giữ từ lần đánh giá trước. Kết quả cờ tướng 100 ván mới nằm trong `paper/data/experiments/h_neural_pairs_xiangqi/summary.json`.

| Game | Phương pháp | Checkpoint | Elo | Score (%) |
| --- | --- | --- | --- | --- |
| gomoku | Anchor: MCTS Standard + Random (64 sims) | anchor | 596.9 | 0.0 |
| gomoku | Anchor: MCTS ProgBias + Heuristic (64 sims) | anchor | 596.9 | 0.0 |
| gomoku | Anchor: Python Alpha-Beta + Heuristic | anchor | 887.8 | 2.8 |
| gomoku | Baseline: C++17 PVS + Heuristic (No NNUE) | anchor | 1407.5 | 30.6 |
| gomoku | C++17 PVS+PureNNUE @ 0h | 0h | 1136.9 | 11.1 |
| gomoku | C++17 PVS+PureNNUE @ 0.25h | 0.25h | 1375.2 | 27.8 |
| gomoku | C++17 PVS+PureNNUE @ 0.5h | 0.5h | 1186.6 | 13.9 |
| gomoku | C++17 PVS+PureNNUE @ 1h | 1h | 1407.5 | 30.6 |
| gomoku | C++17 PVS+PureNNUE @ 1.5h | 1.5h | 1407.5 | 30.6 |
| gomoku | C++17 PVS+PureNNUE @ 2h | 2h | 1470.1 | 36.1 |
| gomoku | C++17 PVS+PureNNUE @ 2.5h | 2.5h | 1470.1 | 36.1 |
| gomoku | C++17 PVS+PureNNUE @ 3h | 3h | 1407.5 | 30.6 |
| gomoku | C++17 PVS+PureNNUE @ 3.5h | 3.5h | 1531.5 | 41.7 |
| gomoku | C++17 PVS+PureNNUE @ 4h | 4h | 1531.5 | 41.7 |
| gomoku | C++17 PVS+PureNNUE @ 4.5h | 4.5h | 1439.1 | 33.3 |
| gomoku | C++17 PVS+PureNNUE @ 5h | 5h | 1439.1 | 33.3 |
| gomoku | C++17 PVS+PureNNUE @ 5.5h | 5.5h | 1439.1 | 33.3 |
| gomoku | C++17 PVS+PureNNUE @ 6h | 6h | 1439.1 | 33.3 |
| gomoku | C++17 PVS+PureNNUE @ 6.5h | 6.5h | 1593.2 | 47.2 |
| gomoku | C++17 PVS+PureNNUE @ 7h | 7h | 1470.1 | 36.1 |
| gomoku | C++17 PVS+PureNNUE @ 7.5h | 7.5h | 1593.2 | 47.2 |
| gomoku | C++17 PVS+PureNNUE @ 8h | 8h | 1531.5 | 41.7 |
| gomoku | C++17 PVS+PureNNUE @ 8.5h | 8.5h | 1562.2 | 44.4 |
| xiangqi | Anchor: MCTS Standard + Random (64 sims) | anchor | 207.0 | 1.9 |
| xiangqi | Anchor: MCTS ProgBias + Heuristic (64 sims) | anchor | 329.8 | 3.7 |
| xiangqi | Anchor: Python Alpha-Beta + Heuristic | anchor | 1190.6 | 34.3 |
| xiangqi | Baseline: C++17 PVS + Heuristic (No NNUE) | anchor | 1862.5 | 75.9 |
| xiangqi | C++17 PVS+PureNNUE @ 0h | 0h | 452.3 | 6.5 |
| xiangqi | C++17 PVS+PureNNUE @ 0.25h | 0.25h | 1230.0 | 36.1 |
| xiangqi | C++17 PVS+PureNNUE @ 0.5h | 0.5h | 1170.3 | 33.3 |
| xiangqi | C++17 PVS+PureNNUE @ 1h | 1h | 1322.2 | 40.7 |
| xiangqi | C++17 PVS+PureNNUE @ 1.5h | 1.5h | 1437.6 | 47.2 |
| xiangqi | C++17 PVS+PureNNUE @ 2h | 2h | 1526.8 | 52.8 |
| xiangqi | C++17 PVS+PureNNUE @ 2.5h | 2.5h | 1526.8 | 52.8 |
| xiangqi | C++17 PVS+PureNNUE @ 3h | 3h | 1468.2 | 49.1 |
| xiangqi | C++17 PVS+PureNNUE @ 3.5h | 3.5h | 1497.9 | 50.9 |
| xiangqi | C++17 PVS+PureNNUE @ 4h | 4h | 1453.0 | 48.1 |
| xiangqi | C++17 PVS+PureNNUE @ 4.5h | 4.5h | 1596.4 | 57.4 |
| xiangqi | C++17 PVS+PureNNUE @ 5h | 5h | 1742.3 | 67.6 |
| xiangqi | C++17 PVS+PureNNUE @ 5.5h | 5.5h | 1623.5 | 59.3 |
| xiangqi | C++17 PVS+PureNNUE @ 6h | 6h | 1555.1 | 54.6 |
| xiangqi | C++17 PVS+PureNNUE @ 6.5h | 6.5h | 1663.5 | 62.0 |
| xiangqi | C++17 PVS+PureNNUE @ 7h | 7h | 1781.8 | 70.4 |
| xiangqi | C++17 PVS+PureNNUE @ 7.5h | 7.5h | 1663.5 | 62.0 |
| xiangqi | C++17 PVS+PureNNUE @ 8h | 8h | 1781.8 | 70.4 |
| xiangqi | C++17 PVS+PureNNUE @ 8.5h | 8.5h | 1781.8 | 70.4 |
| xiangqi | C++17 PVS+PureNNUE @ 9h | 9h | 1650.2 | 61.1 |
| xiangqi | C++17 PVS+PureNNUE @ 9.5h | 9.5h | 1689.8 | 63.9 |
| tic_tac_toe | Anchor: MCTS Standard + Random (64 sims) | anchor |  | 33.3 |
| tic_tac_toe | Anchor: MCTS ProgBias + Heuristic (64 sims) | anchor |  | 50.0 |
| tic_tac_toe | Anchor: Python Alpha-Beta + Heuristic | anchor |  | 50.0 |
| tic_tac_toe | Baseline: C++17 PVS + Heuristic (No NNUE) | anchor |  | 50.0 |
| tic_tac_toe | C++17 PVS+PureNNUE @ 0h | 0h |  | 50.0 |
| tic_tac_toe | C++17 PVS+PureNNUE @ 0.25h | 0.25h |  | 50.0 |

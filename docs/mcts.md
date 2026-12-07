# Strategy MCTS + UCT

Triển khai từ [đề PDF](taskonclass.pdf), phần Bài 1: MCTS/UCT, phần thưởng thắng/hòa/thua và thống kê W, N tại gốc. Mã nằm ở `src/strategies/mcts.py`, không gọi tìm kiếm Minimax trong quá trình tìm nước. Có thể dùng lại các bộ lọc ứng viên chiến thuật của trò chơi.

## Bốn bước mỗi iteration

1. **Selection:** đi từ gốc xuống nhánh có UCT lớn nhất khi nút không còn nước chưa mở rộng.
2. **Expansion:** lấy ngẫu nhiên một nước chưa thử trong danh sách ứng viên, tạo một nút con. `tree_policy="all"` giữ mọi nước hợp lệ; `"heuristic"` lọc ứng viên tại gốc và mỗi nút mới. Mỗi iteration mở tối đa một nút.
3. **Rollout:** chơi thử tiếp từ nút được chọn. `rollout_policy="random"` chọn ngẫu nhiên; `"heuristic"` dùng kiến thức chiến thuật. Khi hết `max_rollout_steps` mà ván chưa kết thúc, dùng lượng giá tĩnh quy đổi bằng `tanh` về `[-1, 1]`. ConnectN random với đủ ngân sách dùng bitboard để chơi đến hết ván.
4. **Backpropagation:** tăng visits cho mọi nút trên đường đi; cộng 1 nếu thắng, 0.5 nếu hòa, 0 nếu thua theo player lưu ở nút. Với lượng giá liên tục, thưởng là `0.5 + 0.5 * value_p1 * player`.

Mỗi nút con lưu player là bên đã đi nước dẫn tới nó. Vì vậy khi đối thủ chọn giữa các nút con, UCT tối ưu phần thưởng của đối thủ, không hợp tác với bên gốc. Gốc lưu phần thưởng theo player đến lượt tại trạng thái gốc.

```text
UCT(i) = W_i / N_i + c * sqrt(ln(N_parent) / N_i)
```

Nhánh chưa thăm có điểm vô hạn và được ưu tiên mở rộng. `W` ở đây là tổng phần thưởng, gồm cả 0.5 cho hòa, không chỉ đếm số ván thắng tuyệt đối.

Sau hết ngân sách, chọn nước có **N lớn nhất**, hòa N thì chọn tọa độ nhỏ nhất. Không chọn theo UCT cuối hoặc W/N lớn nhất, vì các ước lượng ít mẫu còn có thể quá lạc quan. Các nút chưa được mở rộng khi ngân sách thấp hơn số nước không có trong bảng metrics.

## Ba vị trí dùng heuristic

- **Cây tìm kiếm (`tree_policy`):** lọc những nước được phép mở thành nhánh. Tic-tac-toe dùng `tic_choices` (thắng, chặn, tạo/chặn fork, rồi ưu tiên vị trí); Gomoku dùng top-8 gần quân trong bán kính 1; cờ tướng dùng top-16. Hai trò lớn dùng lại `candidates`, giữ các ngoại lệ chiến thuật sẵn có như phòng thủ fork Gomoku và đỡ chiếu cờ tướng. Ứng viên luôn thuộc danh sách nước hợp lệ đầu vào; nếu lọc không còn nước thì dùng lại danh sách đó. Trò chơi khác giữ mọi nước hợp lệ.
- **Chọn nhánh (`uct_variant="progressive_bias"`):** cộng prior heuristic giảm dần theo visits vào UCT. Các biến thể UCT khác không dùng prior này.
- **Chơi thử (`rollout_policy`):** hướng dẫn các nước trong ván mô phỏng sau nhánh vừa chọn. Chính sách này độc lập với `tree_policy`; đổi cách lọc cây không tự đổi rollout.

Ví dụ X phải chặn bốn quân O: với `tree_policy="all"`, MCTS có thể thử một nước khác rồi rollout phát hiện O thắng; với `"heuristic"`, bộ lọc chỉ giữ các nước chặn trước khi mở nhánh. Nếu X có nước thắng ngay thì ưu tiên thắng trước. Lọc cứng có thể bỏ sót nước tốt, nên không áp dụng bảo đảm hội tụ của cây đầy đủ cho chế độ này.

## Cấu hình và lệnh chạy

```json
{
  "name": "MCTS + UCT",
  "strategy": "src.strategies.mcts:MCTSAgent",
  "params": {"c": 1.4, "tree_policy": "heuristic", "rollout_policy": "heuristic"},
  "budget": {"iterations": 1000, "timeout_seconds": 10}
}
```

Đây là object player đặt trong `players` của config trận; xem [strategy guide](strategy-guide.md) cho schema đầy đủ.

- Constructor mặc định `c = sqrt(2)`. Preset chọn 1.4, thuộc tập hệ số trong đề. `c` phải hữu hạn và không âm.
- Mặc định `tree_policy="all"`, `rollout_policy="random"`, `uct_variant="standard"`; bỏ `tree_policy` giữ nguyên đường tìm kiếm cũ. Chỉ nhận `"all"` hoặc `"heuristic"` cho `tree_policy`.
- Mặc định nếu thiếu `iterations` là 1000; chấp nhận số nguyên từ 1 tới 1,000,000. Giới hạn này là validation, không hứa có thể chạy xong trong mọi timeout.
- Worker cưỡng chế `timeout_seconds`. Nếu quá hạn, bot thua kỹ thuật; không âm thầm trả nước từ một search dở hoặc giảm số iteration.
- Cây được tạo mới ở mỗi lượt, RNG lấy từ seed runner; kết quả quyết định tái lập khi không chạm timeout.

```powershell
uv run deletemyai run --game all --opponent mcts
uv run deletemyai run configs/minimax-vs-mcts.json
uv run deletemyai run configs/gomoku-minimax-vs-mcts.json
uv run python -m unittest discover -s tests -p "test_mcts.py" -v
```

`--game all --opponent mcts` tạo một HTML gồm hai ván mỗi trò: 3×3 (1000 iteration), Gomoku (300 iteration), cờ tướng (200 iteration), c = 1.4, seed đầu 42, đổi bên qua từng ván. Lệnh không có `--opponent` giữ nguyên Minimax vs Minimax. Muốn MCTS tự đấu nhau, đặt cả hai player thành `MCTSAgent` trong config; runner không cần sửa.

## Pilot lọc cây

Chạy [cấu hình pilot](../configs/mcts-tree-policy-pilot.json) bằng runner sẵn có:

```powershell
python -m src.cli run configs/mcts-tree-policy-pilot.json --output runs/tree-policy-pilot --jobs 1
```

Mỗi trò có hai chế độ `all`/`heuristic`, mỗi chế độ 2 ván đổi bên, seed 80042–80043: tổng 12 ván. MCTS đều dùng rollout heuristic và UCT standard; chỉ thay `tree_policy` trong từng cặp đối chiếu.

| Trò | Alpha-Beta | MCTS |
|---|---|---|
| Tic-tac-toe | Depth 9 | c=0.5, 500 iterations, rollout tối đa 9 nước |
| Gomoku | Depth 2, top-8, radius 1 | c=1.4, 300 iterations, rollout tối đa 16 nước |
| Cờ tướng | Depth 2, top-16, TT | c=1.4, 64 iterations, rollout tối đa 8 nước |

Alpha-Beta bật move ordering, tắt iterative deepening. Timeout 120 giây/nước cho cả hai bên. Log `games.jsonl` lưu cấu hình và metrics, `summary.csv` lưu kết quả/thời gian, `report.html` cung cấp replay. Báo thắng–hòa–thua của MCTS và lỗi kỹ thuật riêng. Đây là pilot với cùng iterations giữa hai chế độ MCTS, không phải so sánh cùng CPU time; 2 ván mỗi chế độ chưa đủ kết luận sức mạnh thống kê.

## Tìm cấu hình mạnh hơn — 04/12/2026

Giữ nguyên Alpha-Beta Gomoku depth 2/top-8/radius 1, ordering bật, TT và iterative deepening tắt. Mọi cấu hình MCTS đều lọc cây và rollout heuristic. Vòng sàng lọc dùng seed 90042–90045, đổi bên:

| Cấu hình | c | UCT | Iterations | Rollout tối đa | Thắng/hòa/thua |
|---|---|---|---|---|---|
| reference | 1.4 | standard | 300 | 16 | 3/0/1 |
| focused_short | 0.25 | standard | 1000 | 4 | 4/0/0 |
| focused_static | 0.25 | standard | 1000 | 1 | 3/0/1 |
| biased_short | 0.25 | progressive_bias | 1000 | 4 | 2/0/2 |

Chọn `focused_short` trước khi kiểm tra trên seed mới 100042–100061. Kết quả kiểm tra: **19 thắng, 0 hòa, 1 thua / 20 ván (95%)**, đi trước 10/10 thắng, đi sau 9/10 thắng, không có lỗi kỹ thuật. Toàn bộ ván đã replay và kiểm tra visits. Khoảng Wilson 95% cho tỷ lệ thắng là khoảng 76,4–99,1%; mẫu này không bảo đảm tỷ lệ thắng trước đối thủ khác hoặc ở ngân sách khác. Không gộp 4 ván sàng lọc vào 20 ván kiểm tra.

Chạy lại bằng `python -m src.cli run configs/mcts_heuristic_validation_gomoku.json --output runs/mcts-strength/validation-gomoku --jobs 2`. Cấu hình sàng lọc nằm trong `configs/sweeps/mcts_heuristic_tune_gomoku.json`. Run kiểm tra gốc nằm ở `runs/mcts-strength/validation-gomoku/20261204-143307-c075ad6e/`; `strength-summary.json`/CSV lưu kết quả theo cả hai bên và `report.html` chứa replay. Trong các ván này, MCTS tốn trung bình 2,381 giây/nước, Alpha-Beta 15,192 mili giây/nước; `budget-comparison.json` lưu số đo này. Thời gian có ảnh hưởng tranh CPU khi đồng thời chạy thử cờ tướng và đến từ các thế cờ khác nhau; không phải so sánh cùng CPU time. Chỉ thay cấu hình MCTS, không sửa mã engine hoặc làm yếu Alpha-Beta trong vòng thử này.

Cờ tướng chỉ chạy sàng lọc: seed 90042–90043, đổi bên, Alpha-Beta depth 2/top-16/TT và `max_halfmoves=120` giữ nguyên như pilot. Cấu hình nằm trong `configs/sweeps/mcts_heuristic_tune_xiangqi.json`:

| Cấu hình | c | UCT | Iterations | Rollout tối đa | Thắng/hòa/thua |
|---|---|---|---|---|---|
| reference | 1.4 | standard | 64 | 8 | 1/1/0 |
| focused_static | 0.25 | standard | 128 | 1 | 1/0/1 |
| biased_static | 0.25 | progressive_bias | 128 | 1 | 0/1/1 |

Chưa tìm được cấu hình cờ tướng mới vượt bản tham chiếu trong mẫu nhỏ này. `reference` thắng 50%, score rate có tính hòa là 75%; không gọi đó là tỷ lệ thắng 75%. Ván hòa reference dài 321 nước và chạm 120 nước không bắt quân. Chưa chạy 20 ván kiểm tra độc lập cho cờ tướng. Run sàng lọc là `runs/mcts-strength/tune-xiangqi/20261204-142715-17c658b3/`.

Tổng vòng thử mới có 42 ván (16 Gomoku sàng lọc, 20 Gomoku kiểm tra, 6 cờ tướng sàng lọc), đều replay đúng và không có lỗi kỹ thuật; tách riêng khỏi pilot 12 ván. `runs/mcts-strength/results.json` tổng hợp từng giai đoạn, lưu protocol, thay đổi phạm vi kiểm tra và SHA-256 mã nguồn engine để kiểm chứng không đổi thuật toán hoặc đối thủ giữa các lượt chạy. Không gộp tỷ lệ thắng của các giai đoạn/cấu hình khác nhau.

## Kết quả và giới hạn

- Mỗi lượt log có `iterations`, `nodes`, `c`, `rollout`, `uct_variant`, `tree_policy` và `candidates`. `root_legal_count` đếm mọi nước hợp lệ ở gốc; `root_candidate_count` đếm ứng viên sau lọc, kể cả những nước chưa kịp mở nhánh. Mỗi ứng viên đã mở có `move`, `wins` (W), `visits` (N), `score` (W/N) và `uct` tại thời điểm kết thúc search.
- Tổng N của các nước gốc bằng iteration. `nodes` là số nút cây đã tạo, bao gồm gốc; với Minimax, nodes đếm lượt thăm search. Không coi hai số này là cùng một đơn vị chi phí thuật toán.
- HTML xếp hạng ứng viên MCTS theo visits và hiển thị W, N, W/N; ứng viên Minimax vẫn hiển thị điểm lượng giá. Thời gian đo gồm worker/IPC và khởi tạo lượt đầu.
- MCTS mặc định dùng mọi nước hợp lệ; chế độ cây heuristic lọc theo từng trò như trên. Minimax Gomoku dùng ứng viên top-k và depth giới hạn. Trận mẫu kiểm tra tích hợp, không phải benchmark công bằng về tài nguyên hay bằng chứng thuật toán nào luôn mạnh hơn.
- Đề yêu cầu kiểm chứng không thua trên Tic-tac-toe. Test hiện kiểm tra cơ chế MCTS, thế chiến thuật và đối đầu có seed; không chứng minh MCTS hữu hạn bất bại. Giữ mọi ván thua trong log thay vì che bằng fallback Minimax.
- Pilot lọc cây được tách khỏi các cấu hình khảo sát trong `configs/sweeps/`; không gộp kết quả của các ngân sách khác nhau.

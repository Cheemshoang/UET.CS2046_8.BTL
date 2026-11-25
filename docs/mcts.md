# Strategy MCTS + UCT

Baseline triển khai từ [đề PDF](taskonclass.pdf), phần Bài 1: MCTS/UCT, rollout ngẫu nhiên, phần thưởng thắng/hòa/thua và thống kê W, N tại gốc. Mã nằm ở `src/strategies/mcts.py`, không gọi Minimax trong quá trình tìm nước.

## Bốn bước mỗi iteration

1. **Selection:** đi từ gốc xuống nhánh có UCT lớn nhất khi nút không còn nước chưa mở rộng.
2. **Expansion:** lấy ngẫu nhiên một nước chưa thử, tạo một nút con. Mỗi iteration mở tối đa một nút.
3. **Rollout:** mặc định random xáo trộn các ô trống và đặt quân luân phiên tới terminal. Có policy heuristic thắng ngay → chặn thắng ngay → điểm gần quân tốt nhất. Cả hai đều chạy tới kết quả thật, không cắt ngắn hoặc thay đổi expansion của cây.
4. **Backpropagation:** tăng visits cho mọi nút trên đường đi; cộng 1 nếu thắng, 0.5 nếu hòa, 0 nếu thua theo player lưu ở nút.

Mỗi nút con lưu player là bên đã đi nước dẫn tới nó. Vì vậy khi đối thủ chọn giữa các nút con, UCT tối ưu phần thưởng của đối thủ, không hợp tác với bên gốc. Gốc lưu phần thưởng theo player đến lượt tại trạng thái gốc.

```text
UCT(i) = W_i / N_i + c * sqrt(ln(N_parent) / N_i)
```

Nhánh chưa thăm có điểm vô hạn và được ưu tiên mở rộng. `W` ở đây là tổng phần thưởng, gồm cả 0.5 cho hòa, không chỉ đếm số ván thắng tuyệt đối.

Sau hết ngân sách, chọn nước có **N lớn nhất**, hòa N thì chọn tọa độ nhỏ nhất. Không chọn theo UCT cuối hoặc W/N lớn nhất, vì các ước lượng ít mẫu còn có thể quá lạc quan. Các nút chưa được mở rộng khi ngân sách thấp hơn số nước không có trong bảng metrics.

## Cấu hình và lệnh chạy

```json
{
  "name": "MCTS + UCT",
  "strategy": "src.strategies.mcts:MCTSAgent",
  "params": {"c": 1.4, "rollout": "random"},
  "budget": {"iterations": 1000, "timeout_seconds": 10}
}
```

Đây là object player đặt trong `players` của config trận; xem [strategy guide](strategy-guide.md) cho schema đầy đủ.

- Constructor mặc định `c = sqrt(2)`. Preset chọn 1.4, thuộc tập hệ số trong đề. `c` phải hữu hạn và không âm.
- `rollout` mặc định random; heuristic dùng cùng lượng giá điểm/ứng viên gần quân với Minimax. Random rollout có đường chạy ConnectN riêng, copy board một lần và dùng chung kiểm tra thắng với engine; thứ tự RNG giữ nguyên baseline. Xem [thí nghiệm](experiments.md) cho benchmark và chi phí heuristic.
- Mặc định nếu thiếu `iterations` là 1000; chấp nhận số nguyên từ 1 tới 1,000,000. Giới hạn này là validation, không hứa có thể chạy xong trong mọi timeout.
- Worker cưỡng chế `timeout_seconds`. Nếu quá hạn, bot thua kỹ thuật; không âm thầm trả nước từ một search dở hoặc giảm số iteration.
- Cây được tạo mới ở mỗi lượt, RNG lấy từ seed runner; kết quả quyết định tái lập khi không chạm timeout.

```powershell
uv run deletemyai run --game all --opponent mcts
uv run deletemyai run configs/minimax-vs-mcts.json
uv run deletemyai run configs/gomoku-minimax-vs-mcts.json
uv run python -m unittest discover -s tests -p "test_mcts.py" -v
```

`--game all --opponent mcts` tạo một HTML gồm hai ván 3×3 (1000 iteration) và hai ván Gomoku (300 iteration), c = 1.4, seed đầu 42, đổi bên qua từng ván. Lệnh không có `--opponent` giữ nguyên Minimax vs Minimax. Muốn MCTS tự đấu nhau, đặt cả hai player thành `MCTSAgent` trong config; runner không cần sửa.

## Kết quả và giới hạn

- Mỗi lượt log có `iterations`, `nodes`, `c`, `rollout` và `candidates`. Mỗi ứng viên có `move`, `wins` (W), `visits` (N), `score` (W/N) và `uct` tại thời điểm kết thúc search.
- Tổng N của các nước gốc bằng iteration. `nodes` là số nút cây đã tạo, bao gồm gốc; với Minimax, nodes đếm lượt thăm search. Không coi hai số này là cùng một đơn vị chi phí thuật toán.
- HTML xếp hạng ứng viên MCTS theo visits và hiển thị W, N, W/N; ứng viên Minimax vẫn hiển thị điểm lượng giá. Hiển thị ưu tiên `think_ms` đo trong worker; elapsed gồm IPC, startup được ghi riêng. Log cũ fallback về elapsed.
- MCTS dùng mọi nước hợp lệ trên cả hai bàn; Minimax Gomoku dùng ứng viên top-k và depth giới hạn. Trận mẫu kiểm tra tích hợp, không phải benchmark công bằng về tài nguyên hay bằng chứng thuật toán nào luôn mạnh hơn.
- Đề yêu cầu kiểm chứng không thua trên Tic-tac-toe. Test hiện kiểm tra cơ chế MCTS, thế chiến thuật và đối đầu có seed; không chứng minh MCTS hữu hạn bất bại. Giữ mọi ván thua trong log thay vì che bằng fallback Minimax.
- Đã có `sweep` với preset c/iteration/hai rollout, CSV tổng hợp và PNG/SVG nhúng HTML. Chạy smoke rồi `--pilot` trước khi chạy đủ 50 ván/tổ hợp; công bố trận lỗi riêng và chỉ tính tỷ lệ trên trận kết thúc bình thường. Chưa triển khai engine cờ tướng hoặc chứng minh MCTS hữu hạn bất bại.

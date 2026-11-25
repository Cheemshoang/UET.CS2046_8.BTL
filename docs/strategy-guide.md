# Hướng dẫn thêm strategy

## Trạng thái

Đã có engine, runner, worker có timeout, Minimax thuần/Alpha-beta, [MCTS + UCT](mcts.md) với rollout random/heuristic và HTML replay. Code nằm trực tiếp trong `src/`. Sweep và đồ thị đã có; xem [thí nghiệm Bài 1](experiments.md). RandomAgent riêng, Xiangqi và API chưa triển khai.

Đọc thêm [luồng chạy](execution-flow.md) và [hướng dẫn kiểm thử](testing.md).

## 1. Tạo module bot

Thêm file `src/strategies/my_strategy.py`. Mỗi class là một strategy, được runner nạp bằng `module:Class`; không cần sửa danh sách đăng ký, CLI hoặc viewer.

Interface hiện có trong `src/contracts.py`:

- Khởi tạo bằng `StrategyClass(game=game, **params)`; `params` lấy từ config.
- `select_move(state, legal_moves, budget, rng) -> Decision` chọn một nước, không điều khiển cả trận.
- Nước là tuple `(row, col)`, đánh số từ 0. `Decision(move=..., metrics=...)` chứa nước và dictionary thống kê có thể chuyển sang JSON.
- `game` cung cấp luật để bot mô phỏng các trạng thái tiếp theo. Chỉ runner được cập nhật trạng thái trận thật.
- Runner không gọi bot ở trạng thái terminal hoặc không có nước hợp lệ.

Ví dụ bot ngẫu nhiên tối thiểu có thể tự thêm theo interface hiện tại:

```python
from src.contracts import Decision


class MyStrategy:
    def __init__(self, game):
        self.game = game

    def select_move(self, state, legal_moves, budget, rng):
        return Decision(move=rng.choice(legal_moves), metrics={})
```

Đây là ví dụ adapter, chưa phải thuật toán mạnh. Khi dùng Minimax/MCTS, thay phần chọn nước và trả thêm thống kê; không viết lại luật thắng/thua trong bot.

## 2. Khai báo trận thử

Tạo `configs/my-match.json` sau khi thêm module ở bước 1. Schema hiện tại cho một cấu hình đơn:

```json
{
  "game": {"name": "gomoku", "size": 15, "connect": 5},
  "players": [
    {
      "name": "My strategy",
      "strategy": "src.strategies.my_strategy:MyStrategy",
      "params": {},
      "budget": {"timeout_seconds": 5}
    },
    {
      "name": "Minimax baseline",
      "strategy": "src.strategies.minimax:MinimaxAgent",
      "params": {},
      "budget": {"timeout_seconds": 5}
    }
  ],
  "seed": 42,
  "games": 2,
  "swap_sides": true
}
```

- `players` có đúng hai phần tử. `swap_sides` đổi bên đi trước qua mỗi ván; muốn cân bằng thì chọn số ván chẵn.
- Dùng game `tic_tac_toe`, size 3, connect 3 để thử trên bàn nhỏ; Gomoku dùng cấu hình 15/5 như trên.
- Đưa tham số riêng của thuật toán vào `params`; ngân sách chung ở `budget` có `timeout_seconds`, `depth` cho Minimax hoặc `iterations` cho MCTS. Minimax dùng `max_candidates` trong params cho Gomoku, mặc định 8. MCTS dùng `c` trong params, mặc định sqrt(2), và tìm trên mọi nước hợp lệ.
- `timeout_seconds` là giới hạn lượt do worker cưỡng chế, không tính khởi tạo. Worker chờ ready với timeout riêng 10 giây sau import/constructor. Strategy phải tự tuân thủ giới hạn iteration/depth.
- Minimax nhận `params.alpha_beta` (boolean, mặc định true); false tắt pruning, giữ cùng lượng giá/thứ tự nước. MCTS nhận `params.rollout` (random/heuristic, mặc định random); chỉ đổi rollout, không giới hạn expansion trong cây.
- Schema hiện tại không có trường đường dẫn dữ liệu bên trong config. Tên module như `src.strategies.my_strategy` là Python import path, không phải đường dẫn file; file config và `--output` được giải quyết từ working directory.
- Strategy ngoài `src/` phải import được trong môi trường worker. Khi chưa cần mở rộng, đặt bot trực tiếp trong `src/strategies/`.

## 3. Chạy và xem kết quả

Lệnh chạy từ root repo sau khi đã thêm module và config riêng:

```powershell
uv run python -m unittest discover -s tests -p "test_my_strategy.py" -v
uv run deletemyai run configs/my-match.json
```

Runner in đường dẫn `runs/<run-id>/report.html`. Mở file đó bằng trình duyệt, chọn ván và phát lại từng nước. Kiểm tra cả kết quả lẫn thời gian, nước không hợp lệ và timeout; thắng một ván không chứng minh strategy tốt hơn.

Muốn thử hai bot có sẵn trước khi tự thêm code:

```powershell
uv run deletemyai run --game all
```

Lệnh này chạy hai ván Minimax vs Minimax trên mỗi loại bàn và tạo một HTML có thể chọn giữa 3×3 và Gomoku. `configs/smoke.json` chỉ chứa 3×3; `configs/gomoku.json` chỉ chứa Gomoku.

Thêm `--opponent mcts` để Minimax đấu MCTS. Hai config tương ứng là `configs/minimax-vs-mcts.json` và `configs/gomoku-minimax-vs-mcts.json`; đổi `params.c` và `budget.iterations` tại player MCTS để thử nghiệm.

## 4. Các quy tắc bot phải giữ

- Chỉ trả nước thuộc `legal_moves`; không sửa `state`, danh sách nước đầu vào hoặc file log của runner.
- Dùng `rng` được cấp cho mọi lựa chọn ngẫu nhiên. Không dùng thời gian hiện tại làm seed hoặc dùng random global để ra quyết định.
- Không khởi chạy trận, tạo worker hoặc tính search lúc import module; cần tương thích multiprocessing spawn trên Windows.
- Không giả định luôn đi trước hoặc luôn cầm cùng một bên. Dùng góc nhìn người chơi đúng khi lượng giá và cập nhật MCTS.
- Metrics chỉ chứa dữ liệu JSON hữu hạn; bỏ chỉ số không có thay vì giả giá trị 0. `nodes`, `cutoffs`, `depth`, `iterations` nếu có phải là số nguyên không âm; `candidates` nếu có là list các object gồm `move` hợp lệ và `score` hữu hạn. MCTS bổ sung `wins`, `visits`, `uct` cho mỗi ứng viên; xem mcts.md. Không tự ghi timing vào metrics: worker đo `think_ms` quanh select_move, runner ghi `elapsed_ms` gồm IPC và `worker_startup_ms` riêng.
- Lỗi, timeout hoặc nước sai cho đúng lượt bị ghi là thua kỹ thuật. Worker chỉ cách ly tiến trình và giới hạn thời gian, không bảo vệ máy khỏi code độc hại.

## 5. Trước khi so sánh với bot khác

Thêm `tests/test_my_strategy.py`: kiểm tra nước hợp lệ, không sửa input, tái lập với cùng seed khi cùng ngân sách iteration/depth, đổi bên và thế chiến thuật mà bot tuyên bố xử lý được. Chạy smoke hai ván đổi bên trước khi chạy preset 50 ván.

Không kiểm tra thời gian suy nghĩ bằng ngưỡng mili giây quá sát trong unit test. Ngân sách theo thời gian có thể tạo nước khác giữa các máy; ghi rõ giới hạn này khi báo cáo.

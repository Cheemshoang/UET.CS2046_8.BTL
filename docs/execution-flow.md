# Luồng chạy: đọc code, điều khiển thí nghiệm và thêm strategy

Repo hiện làm một việc: **Python cho hai bot đấu xong → lưu kết quả → tạo HTML để xem lại**. Đã có `sweep` tham số và `compare-minimax`; chưa có server/API hoặc chơi trực tiếp. Có Minimax thuần/Alpha-beta và MCTS + UCT random/heuristic trên 3×3/Gomoku.

Bạn điều khiển **cách chạy bằng config**, **cách bot chọn nước bằng strategy**, **cách xem kết quả bằng viewer**. Thường thêm bot chỉ cần thêm một module Python, một config và test; không cần sửa engine hoặc UI.

## 1. Bắt đầu từ đâu?

Chạy từ root repo:

```powershell
Set-Location D:\DeletemyAI
uv sync
uv run deletemyai run --game all --opponent mcts
```

Lệnh này chạy hai ván 3×3 và hai ván Gomoku giữa Minimax/MCTS, đổi bên đi trước, rồi in đường dẫn `runs/<run-id>/report.html`. Mở file đó bằng trình duyệt. Chọn game/match trong HTML chỉ chọn **dữ liệu đã chạy**, không tạo trận mới.

Muốn thử nhanh một bàn hoặc điều chỉnh bot:

```powershell
uv run deletemyai run configs/minimax-vs-mcts.json
uv run deletemyai run configs/gomoku-minimax-vs-mcts.json
```

| Cách chạy | Bạn đang yêu cầu gì? |
| --- | --- |
| `run` | Preset mặc định: hai Minimax, hai ván 3×3 |
| `run --game gomoku` | Hai Minimax, hai ván Gomoku |
| `run --game all --opponent mcts` | Minimax vs MCTS trên cả hai bàn, chung một HTML |
| `run configs/my-match.json` | Dùng chính config bạn tạo; không dùng preset |
| `compare-minimax configs/minimax-comparison.json` | So hai chế độ pruning trên cùng trạng thái, xuất CSV |
| `sweep configs/uct-sweep.json --dry-run` | Kiểm tra kích thước/validation, chưa đấu |
| `sweep configs/uct-sweep.json --pilot` | Hai ván đổi bên mỗi tổ hợp và ước lượng thời gian đầy đủ; cần analysis extra |
| Thêm `--output runs/my-tests` | Đổi thư mục cha; mỗi run vẫn có thư mục con riêng |

Không kết hợp file config với `--game` hoặc `--opponent`: CLI sẽ báo lỗi. Muốn MCTS vs MCTS hoặc bot tự viết, dùng config. Tên file `my-match.json` trong hướng dẫn là file bạn cần tạo, chưa có sẵn.

## 2. Thứ tự đọc code để nắm quyền điều khiển

Đọc theo thứ tự dưới đây, không cần đọc hết repo trước khi sửa bot:

| Thứ tự | File | Đọc để trả lời câu hỏi |
| --- | --- | --- |
| 1 | [configs/minimax-vs-mcts.json](../configs/minimax-vs-mcts.json) | Ai đấu ai? Bàn nào? Chạy bao nhiêu ván? |
| 2 | [contracts.py](../src/contracts.py) | State và Decision trông như thế nào? |
| 3 | [connect_n.py](../src/games/connect_n.py) | Nước nào hợp lệ? Khi nào thắng/hòa? |
| 4 | [match.py](../src/simulation/match.py) | Ai được đi? Nước bot trả về được kiểm tra ở đâu? |
| 5 | [minimax.py](../src/strategies/minimax.py), [mcts.py](../src/strategies/mcts.py) | Bot chọn một nước như thế nào? |
| 6 | [worker.py](../src/simulation/worker.py) | Bot được khởi tạo, gọi và giới hạn thời gian ra sao? |
| 7 | [config.py](../src/simulation/config.py) | `module:Class` được nạp và config được kiểm tra thế nào? |
| 8 | [cli.py](../src/cli.py), [experiment.py](../src/simulation/experiment.py) | Lệnh được chuyển thành nhiều ván và các file output ra sao? |
| 9 | [export.py](../src/reporting/export.py), [viewer.js](../src/reporting/assets/viewer.js) | Log được đóng gói và phát lại như thế nào? |
| 10 | [sweep.py](../src/simulation/sweep.py), [results.py](../src/analysis/results.py) | Ma trận tham số, mẫu số thống kê và đồ thị tạo thế nào? |

**Muốn sửa thuật toán:** tập trung 2–5. **Muốn đổi một thí nghiệm:** sửa config. **Muốn sửa giao diện:** xem mục 8 và [ui.md](ui.md).

## 3. Config là bảng điều khiển của bạn

Đây là config 3×3 đang dùng được:

```json
{
  "game": {"name": "tic_tac_toe", "size": 3, "connect": 3},
  "players": [
    {
      "name": "Minimax",
      "strategy": "src.strategies.minimax:MinimaxAgent",
      "params": {},
      "budget": {"depth": 9, "timeout_seconds": 10}
    },
    {
      "name": "MCTS + UCT",
      "strategy": "src.strategies.mcts:MCTSAgent",
      "params": {"c": 1.4},
      "budget": {"iterations": 1000, "timeout_seconds": 10}
    }
  ],
  "seed": 42,
  "games": 2,
  "swap_sides": true
}
```

| Bạn muốn thay đổi | Sửa trường nào? | Ý nghĩa thực tế |
| --- | --- | --- |
| Bàn cờ | `game` | Chỉ hỗ trợ `tic_tac_toe` với 3/3 hoặc `gomoku` với 15/5; đổi cả name, size, connect |
| Bot | `players[i].strategy` | Import path `module:Class`, không phải đường dẫn file `.py` |
| Tên trên UI | `players[i].name` | Đổi nhãn; không đổi thuật toán |
| Cách thuật toán hoạt động | `players[i].params` | Truyền vào constructor đúng một lần khi tạo bot mỗi ván |
| MCTS khám phá nhiều/ít | `params.c` | Hệ số UCT, hữu hạn và không âm; mặc định constructor là sqrt(2), preset chọn 1.4 |
| MCTS mô phỏng nhiều/ít | `budget.iterations` | Số vòng MCTS mỗi lượt; preset 3×3 là 1000, Gomoku là 300 |
| Minimax nhìn sâu hơn | `budget.depth` | Độ sâu tối đa mỗi lượt; 9 đủ tìm hết cây 3×3, preset Gomoku là 2 |
| Minimax Gomoku xét rộng hơn | `params.max_candidates` | Số ứng viên gần quân, mặc định 8; không áp dụng cho MCTS hoặc 3×3 |
| Minimax thuần/Alpha-beta | `params.alpha_beta` | Boolean, mặc định true; false chỉ tắt cắt tỉa |
| Chính sách rollout MCTS | `params.rollout` | random mặc định; heuristic thắng/chặn/điểm gần quân, cây vẫn mở mọi nước |
| Giới hạn chờ một lượt | `budget.timeout_seconds` | Quá hạn thì bot thua kỹ thuật, không trả một nước fallback |
| Số ván | `games` | Số nguyên 1–10000; nên dùng số chẵn khi đổi bên |
| Đổi bên đi trước | `swap_sides` | `true`: đảo thứ tự hai bot ở ván 2, 4, ... |
| Chuỗi ngẫu nhiên | `seed` | Seed ván thứ i là `seed + i`, với i bắt đầu từ 0 |

`params` và `budget` khác nhau: worker gọi `StrategyClass(game=game, **params)` để tạo bot; mỗi lượt gọi `select_move(..., budget, rng)`. Ví dụ `c` đặt trong params, iteration đặt trong budget.

Tăng depth/iteration có thể làm bot vượt timeout. Worker sẽ ghi thua kỹ thuật, không tự giảm ngân sách. Một tham số constructor không được class hỗ trợ cũng làm bot lỗi; khi thay class hãy xóa params cũ không phù hợp.

## 4. Theo dấu một lần chạy

```text
Lệnh run
  └─ cli.main()
      ├─ load_config(file) hoặc default_config(game, opponent)
      └─ run_experiment(configs, output)
          ├─ validate_config() trước khi tạo thư mục kết quả
          ├─ ghi config.json và metadata.json
          ├─ với mỗi config, mỗi ván:
          │   ├─ play_match(config, index)
          │   │   ├─ tạo ConnectN và gán hai bot vào đen/trắng
          │   │   ├─ tạo hai BotWorker, chờ ready từng bot với timeout init 10 giây
          │   │   └─ lặp: yêu cầu một Decision → kiểm tra → áp dụng nước
          │   └─ nhận trận hoàn chỉnh, ghi/flush games.jsonl và summary.csv
          └─ export_report() → report.html
```

Hiện **không có `simulation/records.py`**. `match.py` tạo dictionary kết quả, `experiment.py` ghi JSONL/CSV sau mỗi trận; `export.py` đóng gói HTML và cung cấp schema CSV. Với sweep, `load_sweep()` mở rộng config → cùng `run_experiment()` → tổng hợp per-bot trong `analysis/results.py` → CSV/PNG/SVG/HTML. HTML sweep chỉ giữ hai replay đầu mỗi tổ hợp; dữ liệu thống kê và log vẫn đầy đủ. Xem [experiments.md](experiments.md).

Một worker tồn tại suốt một ván, nên instance strategy có thể giữ dữ liệu giữa các lượt. Sang ván mới tạo worker và instance mới. Riêng MCTS hiện tạo lại cây ở mỗi lần `select_move`, chưa reuse tree.

### Trong đúng một lượt

1. `match.py` đọc `state.to_move`, lấy nước hợp lệ từ engine và chọn worker đúng bên.
2. Gửi snapshot, legal moves và một seed lượt được rút từ RNG của ván qua pipe. Worker tạo `random.Random(seed_luot)` và gọi strategy.
3. Strategy tính toán trên snapshot; có thể dùng engine để mô phỏng các trạng thái mới nhưng không thay đổi trận thật.
4. Worker đo `think_ms` ngay quanh select_move và gửi cùng `Decision`. Runner chốt elapsed khi nhận phản hồi, sau đó kiểm tra kiểu dữ liệu, metrics hữu hạn và tính hợp lệ của nước.
5. Nếu hợp lệ, `game.apply_move()` trả state mới; match ghi move, player, think_ms, elapsed_ms và metrics vào history rồi chuyển lượt.
6. Khi thắng/hòa, match trả kết quả. Nếu bot exception, timeout hoặc nước sai, kết thúc bằng `technical_loss`, bên kia thắng và trường `error` ghi nguyên nhân. Worker được thu hồi khi kết thúc ván.

`think_ms` là thời gian thuật toán; `elapsed_ms` gồm thêm IPC và lấy legal moves, không còn gồm startup. `worker_startup_ms` lưu riêng theo đen/trắng. HTML/CSV fallback elapsed cho log cũ. Constructor lỗi/treo cũng là thua kỹ thuật; worker đóng bằng None và chờ một giây trước khi cưỡng chế dừng. Cùng seed giúp tái lập quyết định ngẫu nhiên, không làm thời gian chạy giống nhau giữa các máy.

## 5. Đọc State và Decision mà không bị lẫn tọa độ

`State` là dataclass frozen; `board` là tuple một chiều:

```python
state.board[row * game.size + col]
state.to_move       # 1: đen đến lượt, -1: trắng đến lượt
state.last_move     # None lúc đầu, sau đó là (row, col)
```

- Ô trống là `0`, đen là `1`, trắng là `-1`.
- Python dùng tọa độ từ 0. `(0, 0)` là A1, `(1, 2)` là C2 trên UI; hàng tăng từ trên xuống.
- `game.outcome(state)` trả `None` nếu chưa kết thúc, `0` nếu hòa, `1`/`-1` nếu bên đó thắng. Đừng dùng `if outcome` để phân biệt hết trận, vì hòa là 0.
- `game.legal_moves(state)` trả các tuple `(row, col)`. Bot chỉ trả một nước trong danh sách này.
- `game.apply_move(state, move)` tạo state mới, tự đặt quân theo `to_move` rồi đảo bên; không cần tự viết thao tác đổi lượt trong bot.

Ví dụ lượt đầu 3×3 đặt `(1, 1)`:

```text
Trước: board = (0, 0, 0, 0, 0, 0, 0, 0, 0), to_move = 1
Sau:   board = (0, 0, 0, 0, 1, 0, 0, 0, 0), to_move = -1
       last_move = (1, 1) → UI hiển thị quân đen ở B2
```

`Decision` là câu trả lời cho **một lượt**, không phải state mới hay cả ván:

```python
Decision(move=(1, 1), metrics={"nodes": 12})
```

`metrics={}` vẫn hợp lệ. Nếu báo `nodes`, `cutoffs`, `depth`, `iterations`, chúng phải là số nguyên không âm. Metrics khác phải chuyển được sang JSON hữu hạn; không trả numpy scalar, NaN, infinity hoặc đối tượng cây tìm kiếm.

## 6. Thêm strategy mới: chỉ làm các bước này

### A. Thêm file bot

Tạo `src/strategies/my_strategy.py` với ví dụ tối thiểu có thể chạy:

```python
from src.contracts import Decision


class MyStrategy:
    def __init__(self, game):
        self.game = game

    def select_move(self, state, legal_moves, budget, rng):
        return Decision(move=rng.choice(legal_moves), metrics={})
```

Đây là bot ngẫu nhiên để thử interface. Thay phần chọn nước bằng thuật toán của bạn sau khi đường đi đã hoạt động. Dùng `rng` được truyền vào, không tự seed bằng thời gian. Không chạy trận hoặc tạo process ở cấp module, vì Windows worker sẽ import lại module bằng spawn.

### B. Tạo config riêng

Sao chép một config có sẵn:

```powershell
Copy-Item configs/minimax-vs-mcts.json configs/my-match.json
```

Trong `configs/my-match.json`, giữ bot đầu là Minimax và thay **toàn bộ object bot thứ hai** bằng:

```json
{
  "name": "My strategy",
  "strategy": "src.strategies.my_strategy:MyStrategy",
  "params": {},
  "budget": {"timeout_seconds": 10}
}
```

`src.strategies.my_strategy` trỏ tới file vừa thêm, `MyStrategy` phải trùng chính xác tên class. Không cần sửa `strategy_class()`, CLI hay viewer để chạy bot mới qua config. Cờ CLI `--opponent` chỉ là shortcut cho hai bot có sẵn.

### C. Thêm test nhỏ rồi chạy trận

Tạo `tests/test_my_strategy.py` với test interface sau; sau đó thêm các thế chiến thuật cho thuật toán thật của bạn:

```python
import random
import unittest

from src.games.connect_n import ConnectN
from src.strategies.my_strategy import MyStrategy


class MyStrategyTests(unittest.TestCase):
    def test_legal_seeded_move_without_changing_input(self):
        game = ConnectN()
        state = game.initial_state()
        legal = game.legal_moves(state)
        bot = MyStrategy(game=game)
        first = bot.select_move(state, legal, {}, random.Random(42))
        second = bot.select_move(state, legal, {}, random.Random(42))
        self.assertIn(first.move, legal)
        self.assertEqual(first, second)
        self.assertEqual(state, game.initial_state())
        self.assertEqual(legal, game.legal_moves(state))
```

```powershell
uv run python -m unittest discover -s tests -p "test_my_strategy.py" -v
uv run deletemyai run configs/my-match.json
```

Đây là hướng dẫn tạo file, chưa tự thêm `my_strategy.py`, config hoặc test mẫu vào repo. Đừng coi `Ran 0 tests` là pass. Chi tiết constructor/metrics ở [strategy-guide.md](strategy-guide.md); MCTS có giải thích riêng tại [mcts.md](mcts.md).

## 7. Đọc output để biết bot thực sự làm gì

| File | Khi nào đọc? |
| --- | --- |
| `config.json` | Xác nhận đúng tên bot, c, depth/iteration và seed đã chạy; file lưu **list config** |
| `metadata.json` | Kiểm tra môi trường, thời điểm và danh sách module strategy |
| `games.jsonl` | Debug từng nước và metrics; mỗi dòng JSON là **một trận hoàn chỉnh**, không phải một nước |
| `summary.csv` | So sánh số nước, kết quả, tổng thời gian và nodes giữa các trận |
| `sweep-summary.csv`, `figures/` | Chỉ ở sweep: thống kê mỗi bot/tổ hợp và đồ thị iterations–win rate |
| `report.html` | Xem board, lịch sử nước, thông số search và replay offline |

`result = 1` nghĩa là **đen thắng trong ván đó**, không phải luôn bot đầu tiên của config thắng. Khi đổi bên, đọc `players` đã gán lại trong từng trận; `player_order` cho biết chỉ số bot ban đầu. `result = -1` là trắng thắng, `0` là hòa.

Console dùng Black/White; CSV giữ tên cột legacy `player_x`/`player_o` tương ứng đen/trắng để tương thích. Dữ liệu số của engine không đổi khi đổi cách vẽ quân. Trong sweep, `configuration` là chỉ số config (từ 0); bảng tổng hợp gắn theo `player_order`, không gộp nhầm danh tính bot khi đổi bên.

Với Minimax, nodes là lượt thăm search và score ứng viên là điểm lượng giá. Với MCTS, nodes là số nút cây đã tạo, còn visits là số lần thử; score là W/N. Không so hai loại nodes như cùng một đơn vị chi phí. Bảng HTML MCTS xếp theo visits; điểm W có tính 0.5 cho hòa.

### Phân biệt chạy thành công và bot chơi thành công

- Lỗi đọc config/import thường dừng CLI với exit code khác 0 và dòng `Error:`.
- Bot timeout/crash/nước sai được lưu thành `reason = technical_loss` với `error`. Runner vẫn có thể xuất HTML và trả exit code 0: lệnh chạy xong nhưng bot đã lỗi. Kiểm tra **BOT ERRORS** và log, không chỉ exit code.
- Nếu dừng tiến trình chính giữa ván, chưa có checkpoint ván dở. Các ván đã hoàn thành được flush trong JSONL và CSV từng trận; HTML/CSV tổng hợp chỉ được tạo sau khi toàn bộ run hoàn tất.
- Mỗi run có thư mục riêng, không ghi đè run trước. Muốn gửi replay chỉ cần HTML; muốn tái lập thì giữ thêm config, metadata và log.
- `runs/.../config.json` là list, còn CLI nhận một config object. Khi chạy lại một cấu hình, lấy object tương ứng vào một file `configs/*.json`, không truyền nguyên list vào CLI.

## 8. Muốn sửa gì thì mở file nào?

| Việc bạn muốn làm | Nơi sửa |
| --- | --- |
| Thử c khác, tăng iteration/depth, đổi đối thủ | `configs/*.json` |
| Thuật toán chọn nước mới | Một file mới trong `src/strategies/` và test riêng |
| Heuristic Minimax Gomoku hoặc cách chọn ứng viên | `src/games/evaluation.py`; kiểm tra các test Minimax sau khi sửa |
| Luật thắng/hòa/nước hợp lệ | `src/games/connect_n.py`; ảnh hưởng mọi strategy |
| Logic UCT, rollout hoặc backpropagation | `src/strategies/mcts.py` và `tests/test_mcts.py` |
| Màu, kích thước ô/quân, responsive | `src/reporting/assets/styles.css` |
| Bố cục và controls HTML | `src/reporting/assets/template.html` |
| Cách render quân, chuyển nước và đọc metrics | `src/reporting/assets/viewer.js` |
| Trường cần xuất trong CSV/HTML | `src/reporting/export.py`; nếu là dữ liệu mới thì kiểm tra cả `match.py` |

HTML là snapshot chứa bản sao CSS/JS/data lúc export. Sửa source sẽ áp dụng cho **lần export tiếp theo**; file HTML cũ không tự cập nhật. Không sửa HTML sinh ra để thay đổi thuật toán. Replay Play/Pause và tốc độ chỉ điều khiển cách xem, không làm bot tính nước mới.

## 9. Quy trình làm việc ngắn nhất

1. Chạy một preset đang có để biết đường đi và output bình thường trông như thế nào.
2. Sao chép config, đổi đúng một yếu tố cần thử. Nếu thêm thuật toán, thêm class và test theo mục 6.
3. Chạy test liên quan, rồi hai ván đổi bên. Đọc `reason/error` trước khi so thắng thua.
4. Mở HTML kiểm tra nước đi và metrics. Với thay đổi UI, dùng checklist/layout test trong [testing.md](testing.md).
5. Khi luồng nhỏ đã ổn mới tăng số ván và ngân sách. MCTS hữu hạn có thể thua; một run hai ván chưa phải benchmark hay chứng minh bất bại.

Lệnh kiểm tra toàn bộ Python khi đã thay phần dùng chung:

```powershell
uv run python -m unittest discover -s tests -v
```

API/live và cầu nối agent thuộc giai đoạn 2 trong [implementation-plan.md](implementation-plan.md). Hiện chưa có lệnh `serve`. Mục tiêu của phần đó là thêm input trực tiếp vào match engine, giữ luồng offline ở trên chạy độc lập.

# Đặc tả Nâng cấp Khung & Phát triển Thuật toán (Tic-Tac-Toe, Gomoku & Cờ Tướng)

Tài liệu này đặc tả chi tiết lộ trình nâng cấp khung thử nghiệm (`src/contracts.py`, `src/simulation/`, `src/reporting/`) và phát triển hệ thống thuật toán AI cho ba trò chơi **Tic-tac-toe (3×3)**, **Gomoku (15×15)** và **Cờ tướng — Xiangqi (9×10)**, phục vụ Bài tập lớn môn Trí tuệ nhân tạo, buổi demo vấn đáp và bài báo chuẩn IEEE.

Liên kết tài liệu liên quan:
- [Đề bài gốc](taskonclass.md)
- [Kế hoạch nền tảng ban đầu](implementation-plan.md)
- [Hướng dẫn thêm strategy](strategy-guide.md)
- [Luồng thực thi hiện tại](execution-flow.md)
- [Baseline MCTS + UCT](mcts.md)

---

## 1. Mục tiêu & Nguyên tắc Thiết kế

1. **Tương thích ngược 100%:** Toàn bộ cấu hình JSON cũ (`configs/*.json`) và bộ 20 unit tests hiện có phải tiếp tục chạy pass không cần sửa đổi.
2. **Core 100% Python chuẩn:** Không thêm thư viện runtime bên ngoài vào core engine/simulation (`dependencies = []`). Tối ưu tốc độ bằng biểu diễn Bitboard (`int` Python), Zobrist Hashing và chạy song song đa nhân (`multiprocessing`).
3. **Thư viện vẽ biểu đồ tùy chọn:** Chỉ sử dụng `matplotlib` trong nhóm dependency tùy chọn (`plot`) cho script xuất đồ thị và bảng LaTeX chuẩn báo cáo IEEE.
4. **Đa trò chơi thực thụ:** Tách sự phụ thuộc cứng vào `ConnectN`, mở rộng hợp đồng dữ liệu `Move` và `State` để hỗ trợ cả trò chơi đặt quân (Tic-tac-toe, Gomoku) lẫn trò chơi di chuyển/ăn quân trên bàn chữ nhật 9×10 có luật chiếu và lặp thế cờ (Cờ tướng).
5. **Chế độ chơi trực tiếp gọn nhẹ cho buổi Demo:** Bổ sung `deletemyai serve` dùng `http.server` chuẩn của Python để demo **PvE (Người đấu Bot)**, **PvP**, và **EvE (Bot đấu Bot)** trực tiếp trên trình duyệt cho cả 3 trò chơi, loại bỏ phần cầu nối external Codex phức tạp chưa cần thiết.

---

## 2. Kiến trúc Tổng thể sau Nâng cấp

```mermaid
flowchart TD
    CLI["CLI: deletemyai run / sweep / serve"] --> EXP["Simulation Runner (Đơn luồng & Đa nhân --jobs)"]
    CLI --> WEB["Web Live Server (http.server chuẩn: PvE / PvP / EvE)"]

    EXP --> REG["Game Registry (src/games/registry.py)"]
    WEB --> REG

    REG --> CN["ConnectN (3x3 & Gomoku 15x15 + Bitboard tăng tốc)"]
    REG --> XQ["Xiangqi 9x10 (Luật chuẩn: Chiếu, Lộ mặt tướng, Lặp 3 lần)"]

    EXP --> WRK["BotWorker (Handshake ready + Tách think_ms / ipc_ms)"]
    WEB --> WRK

    WRK --> MM["MinimaxAgent (Thuần / Alpha-Beta / Iterative Deepening + Zobrist TT)"]
    WRK --> MC["MCTSAgent (UCT chuẩn & Biến thể Bonus + Random/Heuristic Rollout)"]
    WRK --> RD["RandomAgent (Baseline thực nghiệm)"]

    EXP --> REP["Reporting: games.jsonl + summary.csv giàu tham số + Offline report.html"]
    REP --> IEEE["scripts/plot_ieee.py (Matplotlib tùy chọn: Đồ thị & Bảng LaTeX IEEE)"]
```

---

## 3. Đặc tả Chi tiết 5 Giai đoạn (Phases)

### Phase 1: Chuẩn hóa Khung Đa Trò chơi & Đo đạc Chính xác

#### 1.1. Môi trường & Cấu hình gói (`pyproject.toml`)
- Hạ `requires-python` từ `">=3.14"` xuống `">=3.11"` để tương thích mọi máy chạy Python 3.11–3.14.
- Giữ `dependencies = []`. Thêm nhóm tùy chọn:
  ```toml
  [project.optional-dependencies]
  plot = ["matplotlib>=3.8"]
  ```

#### 1.2. Mở rộng Hợp đồng Dữ liệu (`src/contracts.py`)
- Hỗ trợ 2 kiểu nước đi:
  - `PlacementMove = tuple[int, int]` — tọa độ `(row, col)` cho Tic-tac-toe và Gomoku.
  - `StepMove = tuple[int, int, int, int]` — tọa độ `(from_row, from_col, to_row, to_col)` cho Cờ tướng.
  - `Move = PlacementMove | StepMove`.
- Mở rộng `State` với các trường có giá trị mặc định để giữ nguyên cách gọi `State(board, to_move, last_move)` ở các test cũ:
  ```python
  @dataclass(frozen=True)
  class State:
      board: tuple[int, ...]
      to_move: int = 1
      last_move: Move | None = None
      halfmove_clock: int = 0
      zobrist: int = 0
      history: tuple[int, ...] = ()
  ```

#### 1.3. Game Registry Động (`src/games/registry.py`, `src/simulation/config.py`, `src/simulation/match.py`)
- Tạo hàm `create_game(game_config: dict)` khởi tạo instance trò chơi dựa theo `game_config["name"]`:
  - `"tic_tac_toe"` $\to$ `ConnectN("tic_tac_toe", size=3, connect=3)`
  - `"gomoku"` $\to$ `ConnectN("gomoku", size=15, connect=5)`
  - `"xiangqi"` $\to$ `Xiangqi(**options)`
  - Hoặc nạp động qua đường dẫn `module:Class` nếu có trường `"class"`.
- Cập nhật `validate_config` và `play_match` gọi `create_game(config["game"])` thay vì gọi cứng `ConnectN(**config["game"])`.
- Bỏ giả định mọi trò chơi đều có trường `"size"` vuông trong `validate_config` (Cờ tướng dùng kích thước cố định 10 hàng × 9 cột).

#### 1.4. Chuẩn hóa Đo Thời gian & Đóng Tiến trình trong `BotWorker` (`src/simulation/worker.py`)
- **Vấn đề hiện tại:** `BotWorker.__init__` gọi `process.start()` nhưng không chờ worker sẵn sàng. Trên Windows (`spawn`), nước đi đầu tiên của mỗi bot bị cộng dồn ~150–400ms thời gian khởi tạo tiến trình Python và import module vào `elapsed_ms`.
- **Giải pháp:**
  1. Khi `_serve` khởi tạo xong `strategy`, gửi tín hiệu `("ready", None)` qua pipe. `BotWorker.__init__` chờ nhận tín hiệu này (với startup timeout) trước khi trả về.
  2. Trong `_serve`, đo `think_ms = round((time.perf_counter() - t0) * 1000, 3)` bọc sát quanh lời gọi `strategy.select_move(...)` và gửi kèm kết quả về `match.py`.
  3. Ghi cả `elapsed_ms` (tổng thời gian gồm IPC) và `think_ms` (thời gian thuật toán thuần túy) vào lịch sử từng nước đi.
  4. Trong `BotWorker.close()`, gửi `None` qua pipe để vòng lặp `_serve` thoát sạch trước khi gọi `terminate()`.

---

### Phase 2: Tối ưu Gomoku & Nâng cấp Hệ Thuật toán (Bài 1 + Bonus)

#### 2.1. Tăng tốc `ConnectN` bằng Bitboard (`src/games/connect_n.py`)
- Duy trì `state.board` dạng `tuple[int, ...]` để tương thích hoàn toàn với mọi test và JSON log hiện có.
- Bổ sung biểu diễn **Bitboard (`int` Python 225-bit cho Gomoku / 9-bit cho 3×3)** và các hàm thao tác nhanh cho vòng lặp tìm kiếm nội bộ:
  - Kiểm tra 5 quân liên tiếp theo 4 hướng bằng phép dịch bit (`&` và `>>`) trong $O(1)$ phép toán số nguyên thay vì quét mảng.
  - Cập nhật mã băm Zobrist trong $O(1)$ bằng phép `^` (XOR).

#### 2.2. Nâng cấp Hàm Lượng giá Mẫu hình Gomoku (`src/games/evaluation.py`)
- Phân loại đầy đủ các mẫu hình chiến thuật trên cả 4 hướng:
  - `FIVE` (5 quân liên tiếp): điểm thắng tuyệt đối.
  - `LIVE_FOUR` (`.XXXX.`): 4 quân mở 2 đầu (không thể đỡ nếu đến lượt).
  - `DEAD_FOUR` / `GAPPED_FOUR` (`OXXXX.`, `XX.XX`, `X.XXX`): 4 quân bị chặn 1 đầu hoặc nhảy cách 1 ô trống.
  - `LIVE_THREE` (`.XXX.`, `.X.XX.`): 3 quân mở có thể phát triển thành `LIVE_FOUR`.
  - `DEAD_THREE`, `LIVE_TWO`, `DEAD_TWO`.
- **Trọng số theo lượt đi (`tempo`):** Tại nút lá, bên đang đến lượt đi có ưu thế khai thác đe dọa trước (ví dụ bên tới lượt có bất kỳ `FOUR` nào sẽ thắng ngay; bên không tới lượt phải có `LIVE_FOUR` hoặc kép `DEAD_FOUR` / `LIVE_THREE` mới đảm bảo thắng).
- **Sinh nước ứng viên (`candidates`):**
  - Hỗ trợ tham số bán kính lân cận `radius` (mặc định `1` hoặc `2`).
  - Lọc cưỡng bức theo thứ tự ưu tiên: (1) Nước tạo `FIVE` thắng ngay $\to$ (2) Nước chặn `FIVE` của đối thủ $\to$ (3) Nước tạo `LIVE_FOUR` hoặc chặn `LIVE_THREE` nguy hiểm $\to$ (4) Top-$k$ nước có tổng điểm công + thủ cao nhất.

#### 2.3. `MinimaxAgent` Hai Chế độ (`src/strategies/minimax.py`)
- **Sửa cắt tỉa tại nút gốc:** Truyền cận `alpha` thu được giữa các nhánh con của nút gốc (khi `alpha_beta=True`) để không bỏ lỡ các nhánh cắt tỉa `beta` ở tầng độ sâu 1.
- **Tham số hóa qua `params`:**
  - `alpha_beta: bool = True`: Khi đặt `False`, chạy thuật toán Minimax thuần túy không cắt tỉa trên cùng thứ tự duyệt nước để thu thập bảng so sánh số nút (`nodes`) và thời gian (`think_ms`) giữa Minimax và Alpha-Beta cho báo cáo IEEE.
  - `move_ordering: bool = True`: Sắp xếp nước đi theo điểm heuristic giảm dần trước khi đệ quy để tối đa hóa số `cutoffs`.
  - `iterative_deepening: bool = False`: Khi bật, duyệt sâu dần từ độ sâu $1 \to d_{\max}$ trong giới hạn thời gian an toàn (`timeout_seconds * 0.85`), luôn dùng nước tốt nhất (Principal Variation) của tầng trước để thử đầu tiên ở tầng sau.
  - `use_tt: bool = False`: Bật bảng băm **Zobrist Transposition Table** lưu `(depth, value, bound_flag, best_move)` với 3 cờ `EXACT`, `LOWER_BOUND`, `UPPER_BOUND`.

#### 2.4. `MCTSAgent` — Heuristic Rollout & Các Biến thể UCT Bonus (`src/strategies/mcts.py`)
- **Tổng quát hóa `_rollout` cho đa trò chơi:**
  - Với game đặt quân (`ConnectN`), dùng chế độ cập nhật nhanh các ô trống.
  - Với game di chuyển/ăn quân (`Xiangqi`), sinh nước hợp lệ động ở mỗi bước và giới hạn độ sâu mô phỏng bằng `max_rollout_steps` (mặc định `225` cho Gomoku, `60` cho Cờ tướng).
  - Khi chạm `max_rollout_steps` mà chưa có kết quả thắng/thua tuyệt đối, quy đổi điểm hàm lượng giá tĩnh về khoảng $[0, 1]$ bằng hàm sigmoid/tuyến tính làm giá trị hoàn trả — minh họa trực tiếp mối liên hệ giữa **Heuristic Rollout / Early Truncation** và **Value Network** theo yêu cầu câu hỏi thảo luận của đề bài.
- **Tham số `rollout_policy`:**
  - `"random"`: Chọn ngẫu nhiên đều trong các nước hợp lệ (baseline chuẩn).
  - `"heuristic"`:
    - Nếu có nước thắng ngay: đi ngay.
    - Nếu đối thủ có nước thắng ngay ở lượt kế: chặn ngay.
    - Ngược lại: chọn ngẫu nhiên có trọng số trong nhóm nước ứng viên lân cận điểm cao (Gomoku) hoặc nước bắt quân có lời / tiến quân (Cờ tướng).
- **Tham số `uct_variant` phục vụ phần Bonus Khảo sát & Cải tiến UCT:**
  1. `"standard"` (UCT chuẩn):
     $$\text{UCT}(i) = \frac{W_i}{N_i} + c \sqrt{\frac{\ln N_p}{N_i}}$$
  2. `"no_sqrt"` (Bỏ căn bậc hai):
     $$\text{UCT}_{\text{no\_sqrt}}(i) = \frac{W_i}{N_i} + c \frac{\ln N_p}{N_i}$$
  3. `"no_log"` (Bỏ logarit tự nhiên):
     $$\text{UCT}_{\text{no\_log}}(i) = \frac{W_i}{N_i} + c \sqrt{\frac{1}{N_i}}$$
  4. `"ucb1_tuned"` (Tự điều chỉnh theo phương sai thực nghiệm $V_i$ của nhánh):
     $$\text{UCT}_{\text{tuned}}(i) = \frac{W_i}{N_i} + c \sqrt{\frac{\ln N_p}{N_i} \min\left(\frac{1}{4}, V_i\right)}, \quad V_i = \bar{X}_i(1 - \bar{X}_i) + \sqrt{\frac{2 \ln N_p}{N_i}}$$
  5. `"progressive_bias"` (Tích hợp prior heuristic $H_i \in [0, 1]$ vào UCT):
     $$\text{UCT}_{\text{pb}}(i) = \frac{W_i}{N_i} + c \sqrt{\frac{\ln N_p}{N_i}} + \frac{w_{\text{bias}} \cdot H_i}{N_i + 1}$$

#### 2.5. `RandomAgent` (`src/strategies/random_agent.py`)
- Chọn ngẫu nhiên đều một nước trong `legal_moves` bằng `rng` được cấp, dùng làm baseline đối chứng.

---

### Phase 3: Engine & Thuật toán cho Cờ Tướng (`Xiangqi` 9×10)

#### 3.1. Biểu diễn Bàn cờ & Quân cờ (`src/games/xiangqi.py`)
- Bàn cờ $10 \times 9$ ($90$ giao điểm), chỉ số `index = row * 9 + col` với `row` $\in [0, 9]$ từ trên xuống dưới, `col` $\in [0, 8]$ từ trái sang phải (khớp với `drawXiangqi` trong `src/reporting/assets/viewer.js`).
- Quy ước bên chơi: **Đỏ (`to_move = 1`)** đi trước, xuất phát ở nửa bàn dưới (`row 5..9`); **Đen (`to_move = -1`)** ở nửa bàn trên (`row 0..4`).
- Mã hóa quân cờ bằng số nguyên có dấu (dương cho Đỏ, âm cho Đen, `0` là điểm trống):
  - `±1`: Tướng (帥 / 將 — General)
  - `±2`: Sĩ (仕 / 士 — Advisor)
  - `±3`: Tượng (相 / 象 — Elephant)
  - `±4`: Mã (傌 / 馬 — Horse)
  - `±5`: Xe (俥 / 車 — Rook)
  - `±6`: Pháo (炮 / 砲 — Cannon)
  - `±7`: Tốt (兵 / 卒 — Soldier)

#### 3.2. Luật Di chuyển & Hợp lệ Toàn cục
- **Tướng (`±1`):** Đi 1 bước ngang/dọc trong cung $3 \times 3$ (`col 3..5`, `row 7..9` cho Đỏ và `row 0..2` cho Đen).
- **Sĩ (`±2`):** Đi 1 bước chéo trong cung $3 \times 3$.
- **Tượng (`±3`):** Đi chéo đúng 2 bước (`±2, ±2`), không được qua sông (`row 5..9` cho Đỏ, `row 0..4` cho Đen), và ô mắt Tượng ở giữa (`±1, ±1`) phải trống.
- **Mã (`±4`):** Đi hình chữ Nhật (`(±2, ±1)` hoặc `(±1, ±2)`), ô cản chân Mã liền kề theo hướng đi thẳng phải trống.
- **Xe (`±5`):** Đi ngang/dọc không giới hạn số ô cho tới khi gặp biên hoặc quân cản (ăn được quân địch đầu tiên).
- **Pháo (`±6`):** Đi không ăn quân giống Xe; khi ăn quân phải nhảy qua **đúng 1 quân ngòi** (quân mình hoặc quân địch) nằm giữa Pháo và mục tiêu.
- **Tốt (`±7`):** Chưa qua sông chỉ đi thẳng tiến 1 bước; sau khi qua sông được đi tiến hoặc ngang trái/phải 1 bước (không bao giờ đi lùi).
- **Luật Lộ mặt Tướng & Chống Tự Chiếu:**
  - Hai Tướng không bao giờ được nằm trên cùng một cột mà không có quân nào chắn ở giữa.
  - Mọi nước đi của bên `p` sau khi thực hiện trên bàn cờ không được để Tướng của bên `p` nằm trong tầm ăn của bất kỳ quân đối phương nào.

#### 3.3. Điều kiện Kết thúc Ván đấu (`outcome`)
- **Thắng / Thua (`±1`):** Trong Cờ tướng, khi bên đến lượt không còn bất kỳ nước đi hợp lệ nào (`len(legal_moves) == 0` — dù đang bị chiếu tức **chiếu bí**, hay không bị chiếu tức **vây bí / hết nước đi**), bên đó đều bị xử **thua** (`outcome = -state.to_move`).
- **Hòa (`0`):**
  - Không có quân nào bị ăn trong `max_halfmoves` nước đi liên tiếp (mặc định `120` plies = 60 hiệp).
  - Trạng thái bàn cờ + lượt đi (xác định qua `zobrist`) lặp lại lần thứ 3 trong cùng ván đấu.

#### 3.4. Lượng giá & Sắp xếp Nước đi Cờ tướng (`src/games/xiangqi_eval.py`)
- **Điểm lực lượng (Material) & Vị trí (Piece-Square Bonus):**
  - Tướng: `100_000`, Xe: `900`, Pháo: `450`, Mã: `400`, Sĩ: `200`, Tượng: `200`, Tốt chưa qua sông: `100`, Tốt qua sông: `200` (cộng thêm điểm khi áp sát cung Tướng).
- **Sắp xếp và lọc nước ứng viên (`candidates`):**
  - Ưu tiên 1: Nước ăn quân được chấm điểm theo quy tắc **MVV-LVA** (*Most Valuable Victim - Least Valuable Attacker*: dùng Tốt ăn Xe được ưu tiên cao nhất).
  - Ưu tiên 2: Nước chiếu Tướng và nước điều động quân chủ lực (Xe, Pháo, Mã).

---

### Phase 4: Pipeline Thực nghiệm Hàng loạt & Xuất Biểu đồ / Bảng IEEE

#### 4.1. Chạy Song song Đa nhân & Cấu hình Sweep (`src/simulation/experiment.py`, `src/cli.py`)
- Mở rộng CLI:
  ```powershell
  python -m src.cli run configs/sweeps/mcts_c_iterations_ttt.json --jobs 4
  ```
- File JSON cấu hình có thể là **1 object đơn** (như hiện tại) hoặc **1 danh sách các object cấu hình** (hoặc khai báo lưới `sweep` tự động nhân tích Descartes các giá trị `c` $\times$ `iterations` $\times$ `rollout_policy`).
- Khi `--jobs > 1`, các ván đấu (`play_match(config, index)`) được phân phối qua `ProcessPoolExecutor` và gom kết quả theo đúng thứ tự cấu hình + chỉ số ván để đảm bảo file `games.jsonl` và `summary.csv` hoàn toàn tất định.

#### 4.2. Mở rộng `summary.csv` (`src/reporting/export.py`)
- Giữ các cột cũ và bổ sung các cột chi tiết phục vụ phân tích thống kê:
  `game, seed, player_x, player_o, x_strategy, o_strategy, x_c, o_c, x_uct_variant, o_uct_variant, x_rollout, o_rollout, x_iterations, o_iterations, x_depth, o_depth, x_alpha_beta, o_alpha_beta, winner, reason, moves, elapsed_ms, think_ms, nodes, x_nodes, o_nodes, x_cutoffs, o_cutoffs`.

#### 4.3. Preset Thực nghiệm & Script Xuất Đồ thị IEEE (`configs/sweeps/`, `scripts/plot_ieee.py`)
- Tạo sẵn bộ cấu hình thực nghiệm khớp đề bài (`≥ 50` ván, `swap_sides: true`):
  1. `configs/sweeps/minimax_vs_alphabeta.json`: So sánh số nút và thời gian giữa `alpha_beta=False` và `alpha_beta=True` trên 3×3 và Gomoku.
  2. `configs/sweeps/mcts_c_iterations_ttt.json` & `mcts_c_iterations_gomoku.json`: Khảo sát $c \in \{0.5, 1.0, 1.4, 2.0\}$ và $\text{iterations} \in \{100, 300, 500, 1000, 2000, 5000\}$.
  3. `configs/sweeps/rollout_random_vs_heuristic.json`: So sánh tỷ lệ thắng và tốc độ hội tụ giữa Random Rollout và Heuristic Rollout.
  4. `configs/sweeps/uct_variants_bonus.json`: So sánh 5 biến thể công thức UCT.
  5. `configs/sweeps/xiangqi_benchmark.json`: Thực nghiệm đối đầu giữa Alpha-Beta, MCTS Random và MCTS Heuristic trên Cờ tướng.
- Script `scripts/plot_ieee.py` đọc thư mục `runs/<run-id>/` và xuất tự động:
  - Hình vẽ `.pdf` và `.png` (300 DPI, kích thước cột báo IEEE) cho đường cong `Iterations vs Win Rate` theo từng hệ số $c$, biểu đồ cột so sánh Rollout và biến thể UCT.
  - File `ieee_tables.tex` chứa mã nguồn bảng LaTeX (`\begin{tabular}...\end{tabular}`) tổng hợp sẵn số liệu để dán thẳng vào báo cáo.

---

### Phase 5: Replay Cờ Tướng & Chế độ Web Live (`deletemyai serve`) cho Buổi Demo

#### 5.1. Hoàn thiện Replay Cờ tướng trên Offline Viewer (`src/reporting/assets/viewer.js`)
- Nâng cấp `drawXiangqi(grid)` để dựng lại trạng thái 32 quân cờ tại bất kỳ lượt `ply` nào bằng cách áp dụng tuần tự các nước đi `[from_r, from_c, to_r, to_c]` từ đầu ván tới `ply`.
- Đánh dấu trực quan cả ô xuất phát và ô đích của nước đi cuối cùng, hiển thị ký hiệu nước đi `Red E3→E4` trong bảng lịch sử và bảng thống kê ứng viên (`W, N, W/N` hoặc `Score`).

#### 5.2. Web Live Server Gọn nhẹ (`src/web/server.py`)
- Khởi chạy bằng lệnh:
  ```powershell
  python -m src.cli serve --port 8000
  ```
- Sử dụng `http.server.ThreadingHTTPServer` chuẩn của Python (chỉ bind `127.0.0.1`), không cài thêm web framework.
- Tính năng phục vụ trực tiếp buổi vấn đáp 10–15 phút trên lớp:
  - Chọn bàn chơi: **3×3 Tic-tac-toe**, **15×15 Gomoku**, hoặc **9×10 Xiangqi**.
  - Chọn chế độ: **PvE (Người đấu Bot)**, **PvP (Hai người chơi)**, hoặc **EvE (Bot đấu Bot trực tiếp)**.
  - Chỉnh nhanh tham số Bot ngay trên giao diện (`depth`, `alpha_beta`, `use_tt`, `c`, `iterations`, `rollout_policy`, `uct_variant`).
  - Trong chế độ PvE: click chọn ô để đặt quân (3×3, Gomoku) hoặc click chọn quân $\to$ chọn ô đích (Cờ tướng); bot trả lời ngay kèm bảng thống kê `W, N, W/N` / `Score` tại nút gốc để giải thích trực tiếp cho giảng viên khi vấn đáp.
  - Nút **Export Offline Replay** tải ngay ván đấu vừa chơi thành file `report.html` độc lập.

---

## 4. Tiêu chí Kiểm thử & Nghiệm thu

| Hạng mục | File kiểm thử | Tiêu chí đạt |
| :--- | :--- | :--- |
| **Tương thích ngược** | `tests/test_*.py` (20 tests hiện có) | Pass 100% không sửa bài test cũ |
| **Minimax vs Alpha-Beta** | `tests/test_strategies.py` | Điểm lượng giá tại gốc bằng nhau tuyệt đối giữa `alpha_beta=False` và `True`; số `nodes` của Alpha-Beta nhỏ hơn nghiêm ngặt |
| **Biến thể UCT & Rollout** | `tests/test_mcts.py` | Tất cả `uct_variant` và `rollout_policy="heuristic"` hoạt động tất định theo seed, bảo toàn $\sum N_i = \text{iterations}$ |
| **Luật Cờ tướng** | `tests/test_xiangqi.py` | Đúng luật đi/ăn của 7 loại quân, cản chân Mã, cản mắt Tượng, ngòi Pháo, cấm lộ mặt Tướng, bắt buộc đỡ chiếu, hết nước = thua, lặp 3 lần = hòa |
| **Web Live & Export** | `tests/test_web.py`, `tests/test_reporting.py` | Tạo ván PvE/EvE cho cả 3 game, đi nước hợp lệ, chặn nước sai và xuất HTML replay mở offline thành công |

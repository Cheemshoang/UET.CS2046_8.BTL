# MY LAB — AI Board Game Arena (Tic-Tac-Toe, Gomoku & Xiangqi)

Khung thực nghiệm và thi đấu AI bằng Python chuẩn cho ba trò chơi **Tic-tac-toe (3×3)**, **Gomoku (15×15)** và **Cờ tướng — Xiangqi (9×10)**, xuất báo cáo CSV/JSONL, bảng LaTeX/đồ thị IEEE và file HTML tự chứa để xem replay offline hoặc đấu trực tiếp trên trình duyệt (`PvE`, `PvP`, `EvE`). Core engine không phụ thuộc thư viện runtime bên ngoài (`dependencies = []`).

## 1. Yêu cầu hệ thống & Cài đặt

Yêu cầu **Python >= 3.11** (tương thích Python 3.11–3.14) và [uv](https://docs.astral.sh/uv/). Chạy từ thư mục gốc repo:

```powershell
uv sync
```

Nếu cần xuất đồ thị `.pdf`/`.png` chuẩn IEEE bằng `matplotlib`, cài thêm nhóm tùy chọn `plot`:

```powershell
uv sync --extra plot
```

## 2. Chạy nhanh Simulation Offline

Chạy preset mặc định trên cả 3 bàn cờ (**Tic-tac-toe**, **Gomoku**, **Xiangqi**):

```powershell
uv run deletemyai run --game all
uv run deletemyai run --game all --opponent mcts
```

Lệnh in ra đường dẫn `runs/<run-id>/report.html`. Mở file này trực tiếp bằng trình duyệt (hoạt động hoàn toàn offline): chọn bàn cờ, ván đấu, dùng Play/Pause, timeline hoặc phím mũi tên trái/phải để xem lại từng nước đi và bảng thống kê ứng viên tại nút gốc (`W, N, W/N` hoặc `Score`).

Chạy riêng từng bàn hoặc file cấu hình:

```powershell
uv run deletemyai run --game tic_tac_toe --opponent mcts
uv run deletemyai run --game gomoku --opponent mcts
uv run deletemyai run --game xiangqi --opponent mcts
uv run deletemyai run configs/smoke.json
```

## 3. Chế độ Web Live Demo (`PvE / PvP / EvE`)

Khởi chạy local server (dùng `http.server` chuẩn, bind `127.0.0.1`) phục vụ demo vấn đáp trực tiếp:

```powershell
uv run deletemyai serve --port 8000
```

Mở `http://127.0.0.1:8000` trên trình duyệt:
- Chọn trò chơi (**3×3 Tic-tac-toe**, **15×15 Gomoku**, **9×10 Xiangqi**).
- Chọn chế độ **PvE (Người đấu Bot)**, **PvP (Hai người chơi)** hoặc **EvE (Bot đấu Bot)**.
- Tùy chỉnh trực tiếp chiến lược (`Minimax / Alpha-Beta`, `MCTS + UCT`, `Random`), độ sâu/số vòng lặp (`depth` / `iterations`), hệ số khám phá `c`, `rollout_policy` (`random` / `heuristic`) và biến thể UCT (`standard`, `no_sqrt`, `no_log`, `ucb1_tuned`, `progressive_bias`).
- Bấm **Export Offline Replay** bất kỳ lúc nào để tải về file `report.html` tự chứa.

## 4. Chạy Thực nghiệm Hàng loạt (Sweeps) & Xuất Bảng/Đồ thị IEEE

Hỗ trợ chạy song song đa nhân bằng `--jobs` và tự động nhân lưới cấu hình (`configs/sweeps/*.json`, mỗi cấu hình $\ge 50$ ván, `swap_sides: true`):

```powershell
uv run deletemyai run configs/sweeps/minimax_vs_alphabeta.json --jobs 4
uv run deletemyai run configs/sweeps/mcts_c_iterations_ttt.json --jobs 4
uv run deletemyai run configs/sweeps/mcts_c_iterations_gomoku.json --jobs 4
uv run deletemyai run configs/sweeps/rollout_random_vs_heuristic.json --jobs 4
uv run deletemyai run configs/sweeps/uct_variants_bonus.json --jobs 4
uv run deletemyai run configs/sweeps/xiangqi_benchmark.json --jobs 4
```

Xuất bảng LaTeX (`ieee_tables.tex`) và biểu đồ `.pdf`/`.png` (300 DPI) từ thư mục kết quả:

```powershell
uv run python scripts/plot_ieee.py runs/<run-id>
```

Đo trực tiếp số nút/nhánh cắt tỉa Minimax thuần vs. Alpha-Beta trên cùng trạng thái bàn cờ và kiểm chứng vét cạn tính không thua trên Tic-tac-toe 3×3:

```powershell
uv run deletemyai compare-minimax configs/minimax-comparison.json
uv run deletemyai verify-ttt
```

Chạy đối đầu hai chế độ SOTA mở rộng (**Đế chế CPU: `PVS + Quiescence + SOTA NNUE (C++17)`** vs. **Đế chế GPU: `Gumbel Sequential Halving + Dual-Head AlphaZero ResNet`**) và huấn luyện **League Self-Play RL** nhiều giờ (hỗ trợ `--hours` và `--resume`):

```powershell
uv sync --extra nn
python scripts/build_cpp.py
# Treo máy 1 lệnh duy nhất chạy cuốn chiếu theo chặng mốc với đồng hồ GPU độc lập cho từng game
# (Gomoku = 24h GPU riêng, Cờ Tướng = 24h GPU riêng, 3x3 dừng ở 15p -> tổng ~48h15p;
# tự đóng băng cặp resnet+nnue bất biến tại đúng 0h,0.5h,1h,2h,3h,6h,12h,24h/game và xuất bảng Elo):
python scripts/train_league_rl.py --game all --hours 24
# Nếu tạm dừng giữa chừng (kể cả khi dừng sau 24h đầu đã xong mốc 12h cả 2 game), chạy nối tiếp:
python scripts/train_league_rl.py --game all --hours 24 --resume
# Chấm giải vòng tròn Cross-Milestone Bradley-Terry Elo sau khi train xong:
python scripts/evaluate_milestones.py --cross-milestone --games all --games-per-pair 4
uv run deletemyai run --game all --opponent pvs_nnue
uv run deletemyai run --game all --opponent gumbel_resnet
uv run deletemyai run configs/sweeps/sota_comparison.json --jobs 4
```

## 5. Thuật toán & Kiểm thử

- **`ConnectN` (3×3 & Gomoku 15×15):** Tối ưu kiểm tra thắng 4 hướng bằng phép dịch **Bitboard** $O(1)$, băm **Zobrist** $O(1)$ và hàm lượng giá mẫu hình chiến thuật (`FIVE`, `LIVE_FOUR`, `DEAD_FOUR`, `GAPPED_FOUR`, `LIVE_THREE`, ...) có trọng số theo lượt đi (`tempo`).
- **`Xiangqi` (Cờ tướng 9×10):** Đầy đủ luật di chuyển/ăn quân của 7 loại quân, cản chân Mã, cản mắt Tượng, ngòi Pháo, cấm lộ mặt Tướng, bắt buộc đỡ chiếu, hết nước đi = thua, hòa khi lặp thế cờ 3 lần (Zobrist history) hoặc đạt `max_halfmoves`. Lượng giá lực lượng + vị trí (Piece-Square) và sắp xếp nước đi theo **MVV-LVA**.
- **`MinimaxAgent`:** Hỗ trợ cả Minimax thuần (`alpha_beta=False`) và cắt tỉa Alpha-Beta (`alpha_beta=True`), sắp xếp nước đi (`move_ordering`), tìm kiếm sâu dần có kiểm tra thời gian thực trong đệ quy (`iterative_deepening`), và bảng băm Zobrist (`use_tt`).
- **`MCTSAgent`:** Hỗ trợ `rollout_policy` (`random` với Bitboard tăng tốc trên `ConnectN`, hoặc `heuristic` với Early Truncation quy đổi điểm lượng giá về $[-1, 1]$) cùng 5 biến thể công thức UCT (`standard`, `no_sqrt`, `no_log`, `ucb1_tuned`, `progressive_bias`).

Chạy toàn bộ bộ kiểm thử (`unittest` chuẩn):

```powershell
uv run python -m unittest discover -s tests -v
```

## 6. Tài liệu chi tiết

- [Đặc tả nâng cấp hệ thống](docs/upgrade-spec.md)
- [Hướng dẫn thêm strategy](docs/strategy-guide.md)
- [Luồng chạy và cấu trúc log](docs/execution-flow.md)
- [Chi tiết MCTS + UCT](docs/mcts.md)
- [Hướng dẫn kiểm thử và nghiệm thu](docs/testing.md)
- [Thiết kế UI replay](docs/ui.md)

# MY LAB

Hai bot Python đấu nhau trên Tic-tac-toe 3×3 hoặc Gomoku 15×15, xuất HTML tự chứa để xem replay. Không cần server, Node hoặc thư viện runtime bên ngoài.

## Chạy nhanh

Python 3.14 và [uv](https://docs.astral.sh/uv/) được yêu cầu. Chạy từ root repo:

```powershell
uv sync
uv run deletemyai run --game all
```

Lệnh in đường dẫn `runs/<run-id>/report.html`. Mở file bằng trình duyệt; chọn bàn 3×3/Gomoku và ván, dùng Play/Pause, timeline hoặc tiến/lùi để xem từng nước. HTML có sẵn dữ liệu và assets, vẫn mở được khi ngắt mạng. Không tính nước mới trong trình duyệt.

Chỉ chạy một loại bàn hoặc dùng config riêng:

```powershell
uv run deletemyai run --game tic_tac_toe
uv run deletemyai run --game gomoku
uv run deletemyai run configs/smoke.json
uv run deletemyai run configs/gomoku.json
```

Mỗi preset có hai ván và đổi bên đi trước. `--output <folder>` đổi thư mục chứa kết quả. Mỗi run tạo config, metadata, log JSONL, summary CSV và HTML riêng.

Cho **Minimax đấu MCTS + UCT** trên cả hai loại bàn:

```powershell
uv run deletemyai run --game all --opponent mcts
```

Hoặc chạy một config để chỉnh `c`, iteration, seed và số ván:

```powershell
uv run deletemyai run configs/minimax-vs-mcts.json
uv run deletemyai run configs/gomoku-minimax-vs-mcts.json
```

3×3 mặc định 1000 iteration/lượt, Gomoku 300, c = 1.4; hai ván đổi bên. HTML hiển thị W, N, W/N tại gốc của các lượt MCTS. Xem [MCTS + UCT](docs/mcts.md) để đối chiếu đề và giới hạn của baseline.

## Thuật toán và kiểm thử

Hiện có **Minimax thuần/Alpha-beta** (`params.alpha_beta`, mặc định true) và **MCTS + UCT với rollout random/heuristic** (`params.rollout`, mặc định random). Minimax trên 3×3 mặc định depth 9 tìm đầy đủ; Gomoku mặc định depth 2, tối đa 8 nước ứng viên gần quân ở mỗi nút, luôn ưu tiên nước thắng/chặn ngay. MCTS mở rộng mọi nước hợp lệ, chọn nhánh bằng UCT và chọn nước cuối theo visits lớn nhất. Ngân sách MCTS hữu hạn nên vẫn có thể thua.

```powershell
uv run python -m unittest discover -s tests -v
```

Test gồm luật, Minimax không thua với seed kiểm tra trước mọi phản hồi 3×3 ở cả hai bên, chiến thuật Gomoku, công thức UCT, góc nhìn phần thưởng MCTS, visits, worker timeout/crash/nước sai, đấu hai thuật toán, log và HTML offline. Xem [hướng dẫn test](docs/testing.md) cho kiểm tra UI thủ công.

## Tài liệu và UI

- [Thêm strategy](docs/strategy-guide.md)
- [Luồng chạy và output](docs/execution-flow.md)
- [Kế hoạch đầy đủ](docs/implementation-plan.md)
- [Thí nghiệm, sweep và cách đọc số liệu](docs/experiments.md)

UI theo bố cục tham chiếu: bàn cờ bên trái; playback, thẻ bot, bảng ứng viên và lịch sử bên phải. Dùng nền tối, điểm nhấn vàng và bàn màu gỗ. Có ba lựa chọn 3×3, Gomoku và Xiangqi. Cờ tướng hiện là giao diện bàn khai cuộc 9×10, sẽ nối engine sau. Nhãn giao diện dùng tiếng Anh, quân cờ tướng giữ chữ Hán. Xem [thiết kế UI và kiểm tra layout](docs/ui.md).

So sánh thuật toán trên cùng trạng thái và chạy sweep nhỏ:

```powershell
uv run deletemyai compare-minimax configs/minimax-comparison.json
uv sync --extra analysis
uv run --extra analysis deletemyai sweep configs/sweep-smoke.json
uv run deletemyai sweep configs/gomoku-uct-sweep.json --dry-run
```

Sweep xuất CSV tổng hợp, PNG/SVG và HTML có đồ thị offline; có `--pilot` để chạy hai ván mỗi tổ hợp trước ma trận đầy đủ 4.000 ván. Worker tách startup, think time và IPC; UI ưu tiên `think_ms`, vẫn đọc log cũ. Xem [hướng dẫn thí nghiệm](docs/experiments.md) trước khi tăng ngân sách, nhất là heuristic Gomoku.

Chưa triển khai engine Xiangqi, API, chơi trực tiếp PvP/PvE hoặc agent Codex. Worker chỉ giới hạn thời gian, không phải sandbox chạy code không tin cậy.

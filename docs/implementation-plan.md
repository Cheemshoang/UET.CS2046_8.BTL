# Kế hoạch triển khai: simulation offline và nền tảng thi đấu live

Hướng dẫn đi kèm: [thêm strategy](strategy-guide.md), [luồng chạy simulation](execution-flow.md), [chạy test và nghiệm thu](testing.md).

## Tiến độ bản cơ bản

Đã có engine 3×3/Gomoku, một strategy Minimax với Alpha-beta, hai bot đấu offline, worker timeout, log/CSV và HTML replay tự chứa. `uv run deletemyai run --game all` chạy hai ván mỗi bàn và tạo một báo cáo có bộ chọn game. Đã thêm test cho luật, Minimax, lỗi worker và HTML. Bản này gộp render bàn và replay vào `viewer.js`, chưa cần tách `board.js`.

Đã bổ sung [MCTS + UCT](mcts.md) với rollout ngẫu nhiên theo `docs/taskonclass.pdf`. Chạy `uv run deletemyai run --game all --opponent mcts` để đấu Minimax với MCTS trên cả hai bàn, đổi bên và xuất HTML có W, N, W/N tại gốc.

Đã hoàn thiện các bước cải tiến Bài 1 dưới đây. Các phần phía dưới vẫn giữ lộ trình đầy đủ; RandomAgent riêng và toàn bộ API/live ở giai đoạn 2 chưa triển khai. JSONL và CSV từng trận được flush sau mỗi trận hoàn tất, chưa checkpoint/phục hồi trận dở.

### Cải tiến Bài 1 đã triển khai

1. Worker gửi ready sau import/constructor, timeout init riêng 10 giây; log startup/think/elapsed riêng, lỗi init thành thua kỹ thuật đúng bot và đóng worker bình thường trước terminate/kill. CSV/HTML đọc timing cũ được.
2. `params.alpha_beta` mặc định true; false chạy Minimax thuần với cùng lượng giá/thứ tự/nodes. `compare-minimax` so cùng trạng thái và giữ cửa sổ đầy đủ từng nước gốc.
3. Random rollout ConnectN copy board một lần, dùng chung kiểm tra thắng quanh nước cuối, giữ thứ tự RNG và toàn bộ Decision baseline. Benchmark ba lần/vị trí đã giảm median 33,1–50,4% trên hai fixture Gomoku, vượt tiêu chí 20%.
4. `params.rollout` random/heuristic, mặc định random. Heuristic thắng ngay → chặn → điểm gần quân; không giới hạn expansion MCTS và không đổi lượng giá Minimax.
5. Lệnh `sweep` riêng, preset 40 tổ hợp/game × 50 ván, seed chung/đổi bên, thống kê per-bot với trận lỗi riêng, PNG/SVG và HTML tự chứa. Có `--dry-run`, smoke và `--pilot`; ma trận đầy đủ hai game là 4.000 ván, không tự khởi chạy sau pilot. HTML sweep lấy hai replay đầu/tổ hợp, số liệu và JSONL/CSV đầy đủ.

Chi tiết schema, lệnh, mẫu số, giới hạn timeout heuristic và cách đọc kết quả ở [experiments.md](experiments.md). Nhóm `analysis` là dependency tùy chọn cho Matplotlib; simulation cơ bản vẫn chỉ dùng thư viện chuẩn. Không dùng số trận pilot ít hoặc trận timeout để kết luận sức mạnh thuật toán.

### Nhánh Cờ tướng sau Bài 1

Chốt luật Xiangqi, hòa/lặp thế trước, không mặc định ngưỡng “60 nước” từ ảnh. Sau đó thêm game factory và contract move nguồn–đích/state lịch sử; tách lượng giá theo game; rollout sinh nước hợp lệ sau từng bước và giới hạn độ dài; nối simulator và replay di chuyển/bắt quân, rồi mới API/live. Bitboard, Zobrist, root alpha và lượng giá Gomoku nâng cao vẫn để sau. UI Xiangqi hiện chỉ là preview khai cuộc.

## Lộ trình và mục tiêu

- **Giai đoạn 1:** hai strategy Python đấu offline, xuất JSON/CSV và HTML replay độc lập.
- **Giai đoạn 2:** bổ sung API và web live cho PvP chung máy, PvE, EvE; cho phép hai agent bên ngoài, bao gồm hai phiên Codex, gửi nước đi qua cầu nối.
- Chỉ bắt đầu giai đoạn 2 sau khi nghiệm thu giai đoạn 1. Luồng offline phải tiếp tục chạy độc lập sau khi thêm server.

## Giai đoạn 1 — Simulation offline

Ưu tiên **bot đấu bot hoàn toàn bằng Python**, sau mỗi lần chạy xuất một file HTML độc lập để xem replay và số liệu. Giai đoạn này không cần server, API hoặc kết nối mạng.

```text
Hai strategy + cấu hình
          ↓
     Simulation Python
          ↓
Log từng nước + thống kê
          ↓
      report.html
          ↓
Mở trình duyệt để xem lại
```

Hai strategy có thể do hai con Codex viết ra. Nếu muốn **hai phiên Codex trực tiếp đọc bàn cờ và quyết định từng nước**, đó là adapter agent ở giai đoạn sau.

### Cấu trúc repo giai đoạn 1

Code nằm trực tiếp trong `src/`, không có tầng thư mục `src/deletemyai/`.

```text
DeletemyAI/
├── pyproject.toml
├── uv.lock
├── README.md
├── .gitignore
├── .python-version
├── docs/
│   ├── implementation-plan.md
│   ├── strategy-guide.md
│   ├── execution-flow.md
│   └── testing.md
├── configs/
│   ├── smoke.json
│   ├── minimax-comparison.json
│   ├── uct-sweep.json
│   └── rollout-comparison.json
├── examples/
│   ├── custom_strategy.py
│   └── custom-match.json
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── contracts.py
│   ├── games/
│   │   ├── connect_n.py
│   │   └── evaluation.py
│   ├── strategies/
│   │   ├── random_agent.py
│   │   ├── minimax.py
│   │   └── mcts.py
│   ├── simulation/
│   │   ├── config.py
│   │   ├── worker.py
│   │   ├── match.py
│   │   ├── experiment.py
│   │   └── records.py
│   └── reporting/
│       ├── export.py
│       └── assets/
│           ├── template.html
│           ├── styles.css
│           ├── board.js
│           └── viewer.js
├── tests/
│   ├── test_games.py
│   ├── test_strategies.py
│   ├── test_simulation.py
│   ├── test_reporting.py
│   └── fixtures/
└── runs/                       # Sinh tự động, không commit
    └── <run-id>/
        ├── config.json
        ├── metadata.json
        ├── games.jsonl
        ├── summary.csv
        └── report.html
```

Các package con có `__init__.py`, lược khỏi cây. Chỉ tạo file khi triển khai chức năng tương ứng; chưa tạo module web hoặc adapter agent.

- Dùng `src` làm package Python, với import như `src.contracts` và `src.games.connect_n`.
- Khi triển khai CLI, cập nhật entry point trong `pyproject.toml` từ `deletemyai:main` sang `src.cli:main`; tên lệnh vẫn là `deletemyai`.
- Cấu hình `uv_build` đóng gói package `src` từ root repo, bao gồm assets của reporting; không để build tìm package `deletemyai` theo mặc định cũ.
- Đặt entry point và khởi tạo worker theo cách tương thích multiprocessing spawn trên Windows; không khởi chạy simulation lúc import module.
- Thêm `runs/` vào `.gitignore`. Đường dẫn tương đối trong config được giải quyết từ thư mục chứa config để không phụ thuộc thư mục chạy lệnh.

### Engine, simulation và kết quả

- Python 3.14 và uv; dùng thư viện chuẩn cho CLI, multiprocessing và kiểm thử.
- Một engine Connect-N hỗ trợ 3×3 nối 3 và Gomoku 15×15 nối ít nhất 5, không luật cấm hoặc chặn hai đầu.
- `Game` cung cấp trạng thái đầu, nước hợp lệ, chuyển trạng thái và kết quả. Tọa độ hàng/cột bắt đầu từ 0. Strategy nhận engine khi khởi tạo, thực hiện `select_move(state, legal_moves, budget, rng) -> Decision`; không sửa trạng thái trận thật.
- Config JSON chọn hai strategy bằng `module:Class` (ví dụ `src.strategies.random_agent:RandomAgent`), tham số, game, seed, số ván và ngân sách. Thêm strategy không cần sửa runner hoặc viewer.
- Chuẩn config và ví dụ chi tiết nằm trong [strategy-guide.md](strategy-guide.md): `game`, hai `players`, `seed`, `games`, `swap_sides`; mỗi player có `name`, `strategy`, `params`, `budget`. Khởi tạo strategy bằng `StrategyClass(game=game, **params)`; `Decision` có `move=(row, col)` và `metrics` chuyển được sang JSON.
- `match.py` điều phối lượt và kiểm tra nước; worker process giới hạn thời gian. Timeout, exception hoặc nước sai gây thua kỹ thuật, ghi rõ nguyên nhân. Module strategy là code local được tin cậy; worker không phải sandbox bảo mật.
- Có Random, Minimax, Alpha-beta và MCTS/UCT với rollout ngẫu nhiên/heuristic. Minimax tìm đầy đủ trên 3×3; Gomoku dùng giới hạn độ sâu và ứng viên gần quân. Minimax/Alpha-beta dùng cùng heuristic và thứ tự nước để so sánh công bằng.
- MCTS có đủ selection, expansion, rollout và backpropagation; ưu tiên nhánh chưa thăm, dùng phần thưởng thắng/hòa/thua 1/0.5/0 theo đúng phía người chơi. Chọn nước cuối theo visits lớn nhất, hòa thì theo thứ tự tọa độ.
- Rollout heuristic lấy nước thắng ngay, chặn nước thắng ngay của đối thủ, sau đó chọn nước gần quân hiện có.
- Mỗi lần chạy tạo thư mục riêng. Log có phiên bản, cấu hình, seed, từng nước, thời gian, nodes/iterations, thống kê ứng viên tại gốc và kết quả; không lưu toàn bộ cây.
- Preset bài tập khảo sát `c ∈ {0.5, 1.0, 1.4, 2.0}`, iteration `{100, 500, 1000, 2000, 5000}`, 50 ván mỗi cấu hình, cân bằng bên đi trước. Có preset so sánh Minimax/Alpha-beta và rollout. Preset smoke chạy ít ván để kiểm tra nhanh.

Lệnh chính sau khi triển khai:

```powershell
uv sync
uv run deletemyai run configs/smoke.json
uv run deletemyai run examples/custom-match.json
uv run python -m unittest discover -s tests
```

### HTML viewer và nghiệm thu

- UI hiện đã thay mới theo palette Chess.com do người dùng chỉ định: `#312e2b`, `#262421`, `#81b64c`, `#ebecd0` và `#779556`. Source Caro-Board cũ đã gỡ; chi tiết ở [ui.md](ui.md).
- Grid chia cố định cả hàng lẫn cột thành các ô vuông bằng nhau cho bàn 3 hoặc 15. Quân tròn đen/trắng vẽ bằng CSS, tách khỏi kích thước hàng; đen đi trước. Nhãn màu áp dụng cho bàn, player, lịch sử và trạng thái.
- Bố cục bàn bên trái, sidebar review/lịch sử/metrics bên phải; chuyển thành một cột trên mobile. Giữ JavaScript/CSS thuần để không thêm runtime hoặc bước build frontend.
- HTML nhúng toàn bộ dữ liệu, CSS và JavaScript; mở trực tiếp bằng trình duyệt, không gọi `fetch`, API hoặc CDN.
- Có chọn ván, bàn cờ, lịch sử nước, đánh dấu nước cuối/chuỗi thắng, play/pause, tiến/lùi và tốc độ phát. Hỗ trợ bàn phím, focus rõ ràng và bố cục màn hình nhỏ.
- Sidebar hiển thị strategy, tham số và thống kê từng lượt, gồm bảng W, N, W/N khi có. Phần tổng hợp có thắng/hòa/thua, thời gian, số nút và đồ thị iteration–win rate theo c.
- Viewer chỉ đọc kết quả; không chạy lại AI hoặc tự quyết định luật.
- Kiểm thử luật theo bốn hướng, biên, hòa, chuỗi dài hơn 5 và nước không hợp lệ. Minimax/Alpha-beta cho cùng giá trị trên trạng thái 3×3; Alpha-beta không mở nhiều nút hơn khi dùng cùng thứ tự nước.
- Kiểm thử UCT, góc nhìn phần thưởng, visits, seed tái lập, thế thắng/chặn bắt buộc, bot lỗi/timeout và log khớp trạng thái cuối. Kiểm tra xuất dữ liệu chứa tên bot bất kỳ an toàn.
- Kiểm chứng yêu cầu không thua trên 3×3 theo seed/ngân sách đã ghi, duyệt nhánh đối thủ và lưu phản ví dụ nếu có. Không suy ra bảo đảm chung cho MCTS từ hữu hạn seed.
- Nghiệm thu bằng một custom strategy đấu bot có sẵn; mở `report.html` khi không có server và ngắt mạng, xem được toàn bộ replay cùng thống kê.
- Kiểm tra package cài đặt chứa static assets và lệnh chạy từ ngoài thư mục repo vẫn xuất HTML thành công.
- README và strategy guide mô tả cài đặt, chạy test, chạy preset, thêm bot và ý nghĩa các artifact.

## Giai đoạn 2 — API và thi đấu live

### Mục tiêu và phạm vi

- **PvP:** hai người dùng chung máy và trình duyệt, thay phiên gửi nước qua API; Python vẫn là nguồn quyết định luật.
- **PvE:** người chơi chọn bên, bot Python và ngân sách suy nghĩ; server tự chạy bot khi đến lượt.
- **EvE:** hai bot Python thi đấu trực tiếp, hoặc thay một/hai bên bằng agent bên ngoài. Web hiển thị nước và số liệu khi trận đang diễn ra.
- Hai strategy do Codex viết vẫn chạy như bot Python bình thường. Hai phiên Codex tự quyết định từng nước là hai player loại `external_agent`, mỗi bên chỉ nhận quan sát của trận và gửi nước qua API.
- Không cần tài khoản, database, triển khai Internet hoặc phòng PvP hai máy trong giai đoạn này. Server chỉ bind `127.0.0.1`; giao diện và API cùng origin.

```text
Web người chơi ── HTTP ──┐
                       ↓
                 Session + match engine ──→ log ──→ HTML replay
                       ↑          ↕
Hai agent ngoài ─ HTTP ┘     worker bot Python
```

### Cấu trúc bổ sung và trách nhiệm

Giữ code trực tiếp trong `src/`. Chỉ thêm các phần sau vào cây giai đoạn 1:

```text
docs/
├── api.md                       # Request/response và lỗi
└── agent-guide.md               # Kết nối hai agent và prompt mẫu
configs/
└── live.json                    # Danh sách bot cho phép, deadline, giới hạn phiên
examples/
├── agent_client.py              # CLI observe/move cho agent ngoài
└── agent-match.json             # Hai player external_agent
src/
└── web/
    ├── __init__.py
    ├── server.py                # HTTP routes và static assets
    ├── sessions.py              # Vòng đời phiên, khóa, điều phối lượt
    └── static/
        ├── index.html           # Chọn game, mode, players và ngân sách
        └── live.js              # Gọi API, polling và điều khiển live
tests/
├── test_api.py
├── test_sessions.py
└── test_external_agents.py
```

- Dùng HTTP server đa luồng của thư viện chuẩn cho local demo. Không thêm framework, WebSocket, frontend build hoặc dependency chỉ để polling.
- `sessions.py` quản lý game đang mở và gọi `simulation.match`; không triển khai thêm luật hoặc search trong server.
- Tái sử dụng `reporting/assets/board.js`, `viewer.js` và `styles.css` cho live. Server phục vụ assets đó; export vẫn nhúng cùng mã để HTML offline không phụ thuộc API.
- Trước khi tích hợp live, tách thao tác tạo trận, áp dụng một nước và kết thúc trận thành các hàm dùng chung trong `match.py`. Runner offline vẫn điều phối các hàm này mà không import web.
- Lưu log qua `records.py` sau từng nước được chấp nhận. Trận kết thúc hoặc bị dừng đều xuất được HTML; trận chưa kết thúc hiển thị rõ trạng thái và không được tính như hòa trong số liệu thắng/hòa/thua.

Lệnh dự kiến:

```powershell
uv run deletemyai serve --config configs/live.json
```

### API và điều phối lượt

API dùng JSON dưới `/api/v1`. Quy ước tọa độ, log và thống kê giữ nguyên giai đoạn 1.

| Endpoint | Hành vi |
| --- | --- |
| `GET /api/v1/catalog` | Danh sách game, bot và tham số được phép chọn |
| `POST /api/v1/games` | Tạo trận với game, mode và hai player; trả ID và snapshot |
| `GET /api/v1/games/{id}` | Đọc board, lượt, version, lịch sử, metrics và trạng thái |
| `POST /api/v1/games/{id}/moves` | Gửi nước người chơi kèm version hiện tại |
| `POST /api/v1/games/{id}/control` | `pause`, `resume`, `step` hoặc `stop` |
| `GET /api/v1/games/{id}/export` | Tải HTML replay tới trạng thái hiện tại |
| `GET /api/v1/games/{id}/agent/observation` | Agent đã xác thực lấy quan sát và turn ID |
| `POST /api/v1/games/{id}/agent/decision` | Agent gửi nước, turn ID và thống kê tùy chọn |

- Player có ba loại: `human`, `python_bot`, `external_agent`. Web chỉ được chọn bot theo ID trong catalog; không nhận `module:Class`, đường dẫn hoặc lệnh thực thi tùy ý từ request.
- Tạo trận ở trạng thái paused. Với PvP/PvE, nút bắt đầu kích hoạt điều phối; EvE có thể chạy tự động hoặc `step` đúng một lượt. Một coordinator trên mỗi trận và tối đa một công việc bot đang chạy.
- Khi đến lượt người, coordinator chờ input. Khi đến lượt bot Python, coordinator gửi snapshot tới worker. Khi đến lượt agent ngoài, tạo turn ID và chờ decision tới deadline.
- Snapshot có version tăng khi trạng thái trận thay đổi. Kiểm tra version và áp dụng nước trong cùng khóa; request trùng hoặc dùng version cũ trả `409`, không tạo nước thứ hai.
- Lượt agent có turn ID gắn với snapshot. Nước đến muộn, sai bên hoặc dùng lại turn ID bị từ chối. Không chạy lại worker chỉ vì trình duyệt refresh hoặc polling.
- Trạng thái phiên gồm `paused`, `running`, `finished`, `stopped`; snapshot kèm bên đang chờ và cờ `thinking`. Khi xem lại nước cũ, UI không được gửi nước tới trận thật.
- `pause` dừng trước lượt kế tiếp, cho lượt đã bắt đầu hoàn tất; `step` từ paused xử lý một lượt rồi trở về paused. `stop` kết thúc phiên, hủy công việc đang chờ và bỏ mọi kết quả về muộn.
- Bot Python và agent ngoài thua kỹ thuật khi timeout, lỗi hoặc trả nước không hợp lệ cho đúng lượt hiện tại. Request cũ/sai xác thực không được biến thành nước hoặc khiến một bên thua.
- Lỗi API: `400` cho dữ liệu sai định dạng, `401/403` cho xác thực/quyền agent, `404` cho ID không tồn tại, `409` cho xung đột lượt/version và `422` cho nước không hợp lệ. Frontend hiển thị lỗi và lấy lại snapshot khi cần.
- Poll snapshot mỗi 500 ms khi trận mở; retry lỗi mạng có backoff tối đa 5 giây. Đóng tab không làm bot chạy trùng; coordinator tiếp tục trận tới khi kết thúc, bị dừng hoặc hết deadline.
- Giới hạn request body, kiểm tra kiểu/range tham số và chỉ phục vụ static assets trong thư mục được chỉ định. API thay đổi trạng thái yêu cầu JSON và kiểm tra origin; không bật CORS tùy ý.

### Cầu nối cho hai agent Codex

- Mỗi player ngoài có token riêng do server tạo, gắn với game và bên chơi. Token chỉ cấp một lần cho người tạo trận; không đưa vào snapshot công khai, log hoặc HTML xuất ra.
- `agent_client.py` cung cấp hai lệnh `observe` và `move`. URL server và token lấy từ biến môi trường của từng phiên, tránh đưa token vào đối số dòng lệnh hoặc prompt được lưu.
- Quan sát gồm game/rules, board, bên của agent, bên đến lượt, danh sách nước hợp lệ, lịch sử, trạng thái, turn ID và deadline. Không gửi token, cấu hình nội bộ hoặc thông tin xác thực của bên kia.
- Decision gồm turn ID, tọa độ hàng/cột và metrics tùy chọn. Server kiểm tra rồi chuyển thành `Decision` và áp dụng qua `match.py`; không suy đoán nước từ văn bản tự do.
- Hai phiên agent do người dùng khởi động riêng, mỗi phiên nhận một token và prompt mẫu: lấy quan sát, chờ đúng lượt, chọn nước hợp lệ, gửi một decision, lặp tới terminal. Không chia sẻ cuộc hội thoại hoặc bộ nhớ giữa hai bên.
- Bản đầu không tự khởi động hoặc điều khiển ứng dụng Codex, không phụ thuộc CLI/API riêng của nhà cung cấp và không hard-code tên model. Cầu nối HTTP cho phép agent dùng công cụ của phiên mình để gọi client; việc kết nối Codex thực tế được kiểm tra khi nghiệm thu.
- Mặc định deadline cho agent ngoài là 120 giây/lượt, có thể đặt trong `live.json`; chỉ tính khi lượt đã mở. Không retry tự động một lần gọi model có chi phí. Log thời gian và quyết định; chỉ ghi token usage nếu client cung cấp.
- Chạy hai agent bên ngoài yêu cầu các phiên có quyền gọi client local; model agent có thể cần mạng và phát sinh chi phí riêng. HTML replay của trận vẫn mở offline sau khi trận kết thúc.

### UI live và quy trình sử dụng

- Màn hình tạo trận chọn 3×3/Gomoku, PvP/PvE/EvE, loại player, strategy và ngân sách. PvE chọn bên người chơi; EvE cấu hình hai bên độc lập.
- Bàn cờ, lịch sử, last move, chuỗi thắng và metrics dùng lại viewer giai đoạn 1. Thêm chỉ báo bot đang nghĩ/agent đang chờ, thời gian đã dùng và deadline.
- Có Start/Resume, Pause, Step, Stop và Export HTML. Tạo trận mới nhận ID mới, không ghi đè log trận trước.
- Tách tốc độ phát replay khỏi ngân sách suy nghĩ của bot. Nút về hiện tại đưa người dùng từ lịch sử trở lại live; duyệt lịch sử không thay đổi trạng thái server.
- Refresh trang dùng game ID để nạp lại snapshot. Nếu server khởi động lại, trận live không tự tiếp tục; log đã ghi vẫn được dùng để xuất/xem replay, trạng thái bị gián đoạn được ghi rõ.
- Khi server tắt có kiểm soát, dừng và thu hồi worker, lưu trạng thái stopped rồi đóng tài nguyên. Không có tính năng resume trận đang chạy sau crash trong bản đầu.

### Thứ tự triển khai và nghiệm thu giai đoạn 2

1. Tách các thao tác trận dùng chung và giữ toàn bộ test offline hoạt động.
2. Thêm sessions và API; test bằng HTTP trước khi nối giao diện.
3. Ghép viewer với live transport, hoàn thiện PvP/PvE/EvE bằng bot Python.
4. Thêm external-agent endpoints, token và client mẫu; thử bằng hai agent giả lập trước khi kết nối hai phiên Codex.
5. Hoàn thiện export, tài liệu API/agent, xử lý dừng/refresh/lỗi và nghiệm thu end-to-end.

Các tiêu chí kiểm tra:

- PvP chung máy, PvE ở cả hai bên đi trước/sau, EvE hai bot khác nhau hoàn thành được trên 3×3 và Gomoku.
- Hai request cùng version chỉ có tối đa một nước được chấp nhận; polling/refresh không khởi chạy bot lần nữa. Pause/step/stop đúng hành vi kể cả khi worker đang tính.
- Bot crash/timeout, agent timeout, nước sai và decision đến muộn đều cho kết quả đúng, có nguyên nhân trong log và không làm coordinator treo.
- Hai agent giả lập dùng token khác nhau đấu hết trận; token bên A không gửi được quyết định cho lượt bên B. Token không xuất hiện trong snapshot hoặc HTML.
- Chạy một trận thử với hai phiên Codex riêng, mỗi phiên tự chọn nước qua client; lưu cấu hình, decision và kết quả. Nếu môi trường phiên không cho gọi client, ghi rõ bước tích hợp chưa đạt, không coi test agent giả lập là bằng chứng Codex đã kết nối.
- Export ở giữa trận và cuối trận mở được khi tắt server/ngắt mạng, khớp log và không chạy bất kỳ request API nào.
- Chạy lại preset smoke offline sau khi cài phần live để xác nhận không phụ thuộc server. Kiểm tra package cài đặt chứa cả assets live và replay.

## Giả định và giới hạn toàn bộ kế hoạch

- Code trực tiếp trong `src/`; Python là nguồn quyết định luật và kết quả. Hai giai đoạn dùng chung interface strategy, log và renderer.
- Giai đoạn 1 chỉ simulation offline. Giai đoạn 2 thêm live local và cầu nối agent; chưa triển khai Internet, PvP hai máy, tài khoản, matchmaking hoặc database.
- Cờ tướng, trực quan toàn bộ cây và báo cáo IEEE nằm ngoài hai giai đoạn này. Engine có interface để bổ sung game sau, nhưng không viết trước luật hoặc renderer cờ tướng.
- MCTS hữu hạn vẫn có thể thua; ma trận Gomoku và hai agent model có thể tốn thời gian/chi phí. Ngân sách và timeout phải được ghi trong kết quả, không xem trận lỗi hoặc bị dừng là hòa.

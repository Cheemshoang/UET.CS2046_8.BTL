# Hướng dẫn chạy test và nghiệm thu

## Trạng thái hiện tại

Đã có engine, Minimax/Alpha-beta, MCTS + UCT, worker, config, log và HTML replay; entry point là `src.cli:main`. Có các nhóm test games, strategies, MCTS, simulation và reporting.

Đây là hướng dẫn cho bản cơ bản của [kế hoạch](implementation-plan.md). Test API chỉ được bổ sung khi triển khai sau. Không coi `Ran 0 tests` là đạt nghiệm thu.

## 1. Chuẩn bị môi trường

Cài môi trường từ root repo:

```powershell
Set-Location D:\DeletemyAI
uv sync
uv run python --version
```

Dự án dùng Python 3.14 và `unittest` có sẵn trong Python. Không cần pytest hoặc frontend build. Lần đầu đồng bộ môi trường có thể cần mạng; chạy simulation và mở HTML sau khi cài đặt không cần mạng.

## 2. Chạy unit và integration test

Toàn bộ test:

```powershell
uv run python -m unittest discover -s tests -v
```

Chạy nhóm liên quan đến thay đổi, ví dụ:

```powershell
uv run python -m unittest discover -s tests -p "test_games.py" -v
uv run python -m unittest discover -s tests -p "test_strategies.py" -v
uv run python -m unittest discover -s tests -p "test_mcts.py" -v
uv run python -m unittest discover -s tests -p "test_simulation.py" -v
uv run python -m unittest discover -s tests -p "test_reporting.py" -v
```

Bot tự thêm có test riêng thì dùng pattern `test_my_strategy.py`. Các lệnh này chỉ discovery file đã tồn tại; luôn kiểm tra số test được chạy, kết quả và exit code. Nhóm thất bại phải được sửa trước khi so sánh sức mạnh bot.

| Nhóm test | Nội dung chính |
| --- | --- |
| Games | Ngang/dọc/hai đường chéo, biên, hòa, chuỗi hơn 5, sai lượt, ô đã chiếm, trạng thái terminal |
| Strategies | Nước hợp lệ, không sửa input, seed, đổi bên, thế chiến thuật, Minimax/Alpha-beta cùng giá trị |
| MCTS | Công thức UCT theo PDF, nhánh chưa thăm, góc nhìn phần thưởng, hòa, seed, visits/iteration, nước thắng/chặn và Gomoku |
| Simulation | Nạp module, config sai, đổi bên, worker lỗi/timeout, thua kỹ thuật và log |
| Reporting | Tổng hợp số liệu, trận lỗi không thành hòa, nhúng dữ liệu an toàn, dữ liệu replay khớp log |

Test ghi file phải dùng thư mục tạm; không sửa fixture hoặc đè kết quả thật. Test timeout dùng bot giả cố tình treo với khoảng chờ có dư, không đòi hiệu năng search chính xác theo mili giây.

## 3. Smoke test toàn bộ luồng offline

Sau khi unit/integration test liên quan đã đạt:

```powershell
uv run deletemyai run configs/smoke.json
uv run deletemyai run --game all
uv run deletemyai run --game all --opponent mcts
```

Preset smoke có hai ván 3×3, seed cố định và đổi bên. `--game all` chạy thêm hai ván Gomoku depth 2 để kiểm tra cả hai loại bàn trong cùng HTML. Thêm `--opponent mcts` để đấu hai thuật toán; MCTS dùng 1000 iteration cho 3×3, 300 cho Gomoku, c = 1.4. Chưa có ma trận benchmark 50 ván trong bản này.

Kiểm tra thư mục được runner in ra:

1. Có config, metadata, log, CSV và HTML; không ghi đè run cũ.
2. Log replay tới cuối tạo đúng bàn cờ/kết quả; tổng lượt và số ván khớp CSV.
3. Nếu có thua kỹ thuật, nguyên nhân hiện rõ; không coi smoke sạch lỗi khi bot bị crash hoặc timeout ngoài dự kiến.
4. Mở HTML, chọn ván, tiến/lùi, play/pause, đổi tốc độ; kiểm tra nước cuối và chuỗi thắng.
5. Mở HTML khi không có server và ngắt mạng. Trong Network của trình duyệt không có request API, CDN hoặc tài nguyên phụ; nội dung vẫn hiển thị đủ.
6. Kiểm tra bàn phím/focus và bố cục trên cửa sổ hẹp.

Unit test không thay thế việc mở HTML để kiểm tra giao diện.

### Kiểm tra layout bằng trình duyệt

Có script regression `tests/viewer-layout.cjs` cho môi trường kiểm thử đã có Node, Chrome và module `playwright`:

```powershell
node tests/viewer-layout.cjs runs/<run-id>/report.html
```

Thay `<run-id>` bằng output preset mặc định `uv run deletemyai run --game all --opponent mcts`, có hai ván mỗi game, tên MCTS + UCT và 300 iteration cho Gomoku. Nếu `playwright` nằm trong bộ công cụ ngoài repo, đặt `NODE_PATH` tới thư mục `node_modules` của bộ công cụ đó. Đây là dependency tùy chọn để test, không cần khi chạy simulation hoặc mở replay.

Script mở HTML với mạng tắt, đo từng ô ở 1440/900/768/390/320 px trước và sau khi có quân: kiểm tra bàn/ô vuông, quân tròn, không tràn ngang, không còn X/O trong ô. Đồng thời kiểm tra chuyển game, bước tiến/lùi, Play/Pause, đổi bên và metrics MCTS; lưu ảnh desktop/mobile cạnh HTML. Xem [quy ước UI](ui.md).

## 4. Kiểm tra packaging và thay đổi strategy

- Cài package phải chứa `src` và reporting assets; entry point là `src.cli:main`.
- Chạy executable đã cài từ một thư mục khác bằng đường dẫn config tuyệt đối để phát hiện lỗi phụ thuộc working directory. Có thể dùng đường dẫn đầy đủ tới executable `deletemyai` trong môi trường đã cài thay vì gọi `uv run` ngoài project.
- Thêm strategy mới: chạy test riêng, đấu baseline hai ván đổi bên, kiểm tra HTML; sau đó mới mở rộng số ván.
- So sánh thuật toán với cùng game, đối thủ, ngân sách và lịch đổi bên; ghi seed, c, iteration/depth cùng môi trường.
- Test hiện tại kiểm tra Minimax đầy đủ trên 3×3 ở cả hai bên, seed 42, duyệt mọi nước phản hồi của đối thủ. Gomoku có test lấy nước thắng và chặn bốn quân ở cả hai bên. Không suy ra khả năng bất bại của Gomoku hay MCTS từ các test này.

## 5. Test bổ sung khi triển khai giai đoạn 2

```powershell
uv run python -m unittest discover -s tests -p "test_api.py" -v
uv run python -m unittest discover -s tests -p "test_sessions.py" -v
uv run python -m unittest discover -s tests -p "test_external_agents.py" -v
```

Chỉ chạy các nhóm trên khi đã có implementation. Kiểm tra version/turn ID, request trùng, quyền token, pause/step/stop, refresh không tạo lượt trùng và worker timeout. Sau đó smoke PvP/PvE/EvE, hai agent giả lập và export HTML offline.

Kết nối hai phiên Codex thật là bước nghiệm thu riêng; test agent giả lập không chứng minh đã tích hợp Codex. Chạy lại smoke offline sau thay đổi API để bảo đảm giai đoạn 1 vẫn độc lập.

## Xử lý lỗi thường gặp

| Dấu hiệu | Kiểm tra |
| --- | --- |
| Build tìm package `deletemyai` | Packaging vẫn theo scaffold cũ; cần trỏ tới package `src` |
| CLI không tìm thấy `main` | Entry point hoặc `src/cli.py` chưa được triển khai |
| `ModuleNotFoundError` cho strategy | Sai import path/class, chưa cài môi trường hoặc worker không import được module |
| `Ran 0 tests` | Chưa có test hoặc sai pattern; không tính là pass |
| Worker khởi chạy lặp trên Windows | Có side effect lúc import hoặc thiếu main guard tại entry point |
| HTML trống khi offline | Assets chưa được nhúng, còn `fetch` hoặc lỗi JavaScript; xem Console/Network |
| Bot chạy lại cho kết quả khác | So sánh seed, cấu hình, tie-break và việc chạm timeout theo thời gian thực |

Khi báo lỗi, gửi lệnh chạy, config, phiên bản Python, seed, traceback và run ID; giữ lại log gốc trước khi thay đổi bot.

# Thí nghiệm Bài 1: Minimax, Alpha-beta và MCTS/UCT

Các lệnh chạy từ root repo. `run` vẫn nhận config trận cũ; `sweep` có schema riêng, không đổi interface bot. Chưa triển khai engine Cờ tướng hoặc API/live.

## Chuẩn bị

```powershell
uv sync --extra analysis
uv run --extra analysis deletemyai sweep configs/sweep-smoke.json
```

Simulation chỉ dùng thư viện chuẩn. Extra `analysis` cài Matplotlib để tạo đồ thị PNG/SVG, dùng backend Agg không cần cửa sổ. Thiếu extra thì sweep báo lỗi trước khi tạo run; `run` và `compare-minimax` không cần Matplotlib.

## Đo đúng thời gian

Worker có timeout khởi tạo riêng **10 giây**. Sau khi import và tạo strategy thành công, worker gửi ready; chỉ sau đó runner mới gửi yêu cầu chọn nước. Constructor lỗi hoặc treo khiến bot tương ứng thua kỹ thuật, kể cả khi chưa có nước đi. Các worker đã tạo đều được thu hồi.

- `worker_startup_ms`: hai giá trị theo thứ tự **đen, trắng của ván**, gồm spawn/import/constructor và chờ ready. `null` nếu bot chưa được khởi tạo do bot trước đã lỗi.
- `think_ms`: worker đo ngay quanh `select_move`, không gồm khởi tạo, tạo RNG hoặc IPC.
- `elapsed_ms`: runner đo từ lúc yêu cầu quyết định tới khi nhận phản hồi, gồm IPC và việc lấy legal moves; không gồm kiểm tra Decision và áp dụng nước thật.
- CSV giữ `elapsed_ms`, thêm `think_ms`, `startup_black_ms`, `startup_white_ms`. HTML dùng think time; khi đọc log cũ thiếu `think_ms`, cả HTML và CSV dùng `elapsed_ms`.

Timeout lượt vẫn do `budget.timeout_seconds` quyết định. Worker đóng bằng `None`, chờ một giây rồi terminate/kill khi cần. Các thời gian là phép đo thực, không tái lập chính xác bằng seed; có sai số làm tròn 0,001 ms. Lượt lỗi chưa trả quyết định hợp lệ không có bản ghi move/timing riêng; lỗi vẫn được đếm ở cấp trận.

## Minimax thuần so với Alpha-beta

```powershell
uv run deletemyai compare-minimax configs/minimax-comparison.json
```

Output `runs/minimax-<id>/` có config, metadata và `comparison.csv`: case/game/bên đến lượt/depth, `alpha_beta`, score tối ưu, move, nodes, cutoffs, think_ms. Mỗi cặp dùng cùng trạng thái, seed, độ sâu, lượng giá và thứ tự ứng viên. Chương trình kiểm tra toàn bộ điểm ứng viên gốc bằng nhau, không chỉ nước được chọn.

Trong config trận, `players[i].params.alpha_beta` mặc định `true`; đặt `false` để chạy Minimax thuần. Hai chế độ đếm nodes giống nhau. Giữ cửa sổ đầy đủ ở từng ứng viên gốc để điểm và seeded tie-break chính xác. Gomoku vẫn là depth giới hạn/top-8; không gọi đó là lời giải tối ưu toàn bàn.

## Rollout random và heuristic

```json
"params": {"c": 1.4, "rollout": "heuristic"}
```

`rollout` nhận `random` (mặc định) hoặc `heuristic`. Random giữ nguyên thứ tự row-major trước khi shuffle và lượng RNG tiêu thụ so với bản engine cũ. Bản tối ưu sao chép board một lần, đặt quân trên bản sao và dùng chung kiểm tra chuỗi thắng với engine. `State` và `apply_move` có validation của trận thật giữ nguyên.

Heuristic chọn thắng ngay → chặn thắng ngay → điểm tấn công + phòng thủ cao nhất trong ứng viên gần quân (radius 1); hòa ưu tiên dùng RNG. Dùng lại `point_score`/`nearby_moves`, không đổi lượng giá Minimax. MCTS vẫn mở rộng **mọi nước hợp lệ** trong cây; chỉ chính sách rollout thay đổi. Policy nằm trong config, metrics từng lượt và HTML.

```powershell
uv run deletemyai run configs/rollout-comparison.json
uv run python -m src.analysis.benchmark_rollout
```

Benchmark riêng so ReferenceMCTS dùng engine validated với bản nhanh, ba lần/vị trí, thứ tự chạy đảo luân phiên. Nó assert toàn bộ Decision giống nhau và yêu cầu median giảm ít nhất 20%; unit test không có ngưỡng timing mong manh. Kết quả đo trong đợt triển khai với 1.000 iteration: Gomoku trống giảm **33,1%**, vị trí sáu quân giảm **50,4%**. Đây là số đo máy hiện tại, không phải bảo đảm cho mọi máy.

Heuristic có chi phí khác random: một phép đo riêng trên Gomoku trống/100 iteration mất khoảng 6,3 giây so với 0,037 giây random. Ngân sách 5.000 iteration có thể vượt timeout 10 giây trong preset. Pilot phải công bố lỗi này; không tính timeout thành chiến thắng chơi cờ của đối thủ hoặc tự giảm iterations.

## Sweep tham số

```powershell
# Chỉ kiểm tra cấu hình và kích thước, chưa mô phỏng
uv run deletemyai sweep configs/uct-sweep.json --dry-run
uv run deletemyai sweep configs/gomoku-uct-sweep.json --dry-run

# Hai ván đổi bên mỗi tổ hợp, rồi in thời gian dự kiến cho số ván đầy đủ
uv run --extra analysis deletemyai sweep configs/uct-sweep.json --pilot
uv run --extra analysis deletemyai sweep configs/gomoku-uct-sweep.json --pilot

# Chỉ chạy sau khi đánh giá pilot và chốt timeout/ngân sách
uv run --extra analysis deletemyai sweep configs/uct-sweep.json
uv run --extra analysis deletemyai sweep configs/gomoku-uct-sweep.json
```

Hai preset đầy đủ đều dùng schema:

```json
{
  "base_config": "minimax-vs-mcts.json",
  "player": 1,
  "c": [0.5, 1.0, 1.4, 2.0],
  "iterations": [100, 500, 1000, 2000, 5000],
  "rollouts": ["random", "heuristic"],
  "games": 50
}
```

`base_config` giải quyết tương đối với **file sweep**, `player` là chỉ số 0/1 trong config gốc và phải là MCTSAgent. Mỗi tổ hợp chỉ thay c, iterations, rollout ở player đó; giữ nguyên đối thủ, seed, timeout và phần còn lại của config. `games` phải chẵn; sweep luôn đổi bên. Không có cơ chế tự tăng timeout: muốn khảo sát heuristic lớn, sao chép base config và sweep config, đổi timeout rồi chạy lại toàn bộ pilot để số liệu nhất quán.

Mỗi game có 4 × 5 × 2 = **40 tổ hợp**, 2.000 ván đầy đủ hoặc 80 ván pilot. Cả hai game là **4.000 ván đầy đủ**. Đối thủ 3×3 là Minimax depth 9; Gomoku là depth 2/top-8. Lịch seed mọi tổ hợp giống nhau: ván i dùng seed gốc + i, đảo bên khi i lẻ. Cùng seed không có nghĩa hai thuật toán tiêu thụ RNG hoặc chọn cùng nước.

Pilot in wall time và ước lượng nhân `games_đầy_đủ / 2`. Metadata lưu `full_games_per_configuration`, `estimated_full_seconds`. Ước lượng bao gồm lỗi/timeout quan sát được, không dự báo được thời gian khi đổi timeout, tải máy hoặc độ dài ván; hai ván chưa đủ kết luận sức mạnh. Các pilot trong lượt triển khai chạy cùng một số kiểm thử khác, nên wall time chỉ là ước lượng sơ bộ, không dùng làm benchmark so tốc độ thuật toán.

## Đọc báo cáo và mẫu số

Mỗi sweep tạo:

| File | Nội dung |
| --- | --- |
| `config.json`, `metadata.json` | Toàn bộ config đã mở rộng, môi trường, wall time, tổng trận, chế độ pilot và ước lượng |
| `games.jsonl` | Tất cả trận, một JSON mỗi dòng; có `configuration` và `player_order` |
| `summary.csv` | Một dòng/trận, có configuration và timing; ghi/flush sau mỗi trận |
| `sweep-summary.csv` | Hai dòng/tổ hợp, theo danh tính bot gốc, gồm W/D/L, lỗi, nodes, think_ms và trung bình mỗi nước |
| `figures/*-win-rate.png`, `*.svg` | Đồ thị iterations–win rate, mỗi c một đường, tách game/rollout |
| `report.html` | Replay và bảng đầy đủ, nhúng SVG nên mở offline, không tải ảnh bên ngoài |

`normal_games = wins + draws + losses`; `win_rate = wins / normal_games` (draw/loss tương tự). `error_games` và `technical_wins/technical_losses` ghi riêng. Nếu không có trận kết thúc bình thường, tỷ lệ để trống, đồ thị không vẽ điểm đó. Tổng thời gian/nodes cộng các lượt trả về hợp lệ của từng bot, bao gồm cả phần đã đi trong trận sau đó bị lỗi. Nodes Minimax đếm lượt thăm, MCTS đếm nút cây tạo; không xem chúng là cùng đơn vị chi phí.

Trục iteration luôn giữ mọi mức ngân sách đã khảo sát, kể cả khi toàn bộ trận ở mức đó lỗi. Đồ thị có chú thích khi thiếu điểm vì không có trận bình thường, tránh nhìn nhầm phạm vi khảo sát bị co lại.

Để tránh nhúng toàn bộ log lớn vào trình duyệt, HTML sweep giữ **hai ván đầu mỗi tổ hợp**; có thông báo khi lấy mẫu. Thẻ tổng quan, bảng và đồ thị vẫn tổng hợp **mọi trận**. JSONL và CSV luôn đầy đủ. Lệnh `run` vẫn nhúng mọi ván như trước. Config/metadata ghi trước, JSONL/CSV flush sau mỗi trận; HTML và tổng hợp tạo khi run hoàn tất, chưa phục hồi ván dở.

## Nghiệm thu trước khi dùng số liệu

```powershell
uv run --extra analysis python -m unittest discover -s tests -v
uv run --extra analysis deletemyai sweep configs/sweep-smoke.json
uv run deletemyai run --game all --opponent mcts
```

Sau đó chạy browser regression trong [testing.md](testing.md). Kiểm tra cả offline/export, fallback timing log cũ, playback, số trận đầy đủ và sampling. Pilot có lỗi hoặc mẫu ít không được trình bày như ma trận thực nghiệm 50 ván sạch lỗi.

### Kết quả kiểm chứng ngày 25/11/2026

Môi trường: Python 3.14.0, Windows 11, Matplotlib 3.11.2. Đã chạy:

- 37 Python unit/integration tests: pass, gồm test tạo hình với analysis extra và trục iteration giữ cả mức ngân sách lỗi.
- So sánh Minimax: 12 dòng từ preset, điểm các cặp giống nhau; test còn duyệt mọi trạng thái 3×3 ở depth 2.
- Benchmark rollout: median ba lần trên hai vị trí, Decision giữ nguyên; giảm lần lượt 33,1% và 50,4%.
- Sweep smoke: 16 ván, đủ cả hai policy, không lỗi kỹ thuật; thêm run 8 ván/2 tổ hợp để kiểm tra sampling thật.
- `run --game all` và `run --game all --opponent mcts`: đều hoàn tất bốn ván không lỗi kỹ thuật.
- Browser: ba layout ở năm độ rộng, playback/metrics/export/empty report; thêm SVG, bảng, responsive, tổng đầy đủ khi sampling, timing cũ/mới và export offline. Không có request mạng hoặc lỗi JavaScript.
- Build sdist/wheel thành công; wheel chứa module analysis/sweep và reporting assets.
- Pilot 3×3: 80 ván, 74 hòa, MCTS thua 6, không lỗi kỹ thuật; wall time 110,2 giây, ước lượng 2.000 ván khoảng 45,9 phút với cùng ngân sách. Đã đối chiếu toàn bộ replay/timing bằng engine.
- Pilot Gomoku: 80 ván trong 742,3 giây (12 phút 22 giây). Random: 40 trận bình thường, MCTS thua cả 40. Heuristic: 5 trận bình thường đều thua và **35 trận timeout 10 giây**; không diễn giải 35 timeout thành thua do chơi cờ. Đã đối chiếu toàn bộ replay/timing và nguyên nhân lỗi. Ước lượng 2.000 ván với cùng giới hạn là 18.556 giây (~5 giờ 9 phút), bao gồm lỗi; tăng timeout sẽ đổi chi phí này. Cần chốt lại ngân sách trước thực nghiệm heuristic đầy đủ, không kết luận so sức mạnh từ pilot nhiều lỗi.

Các thay đổi được chia thành Conventional Commits để trace/revert:

| Commit | Phạm vi |
| --- | --- |
| `18fdbd4` | Worker ready, startup/think/elapsed, cleanup và timing exports |
| `2d0f23c` | Minimax thuần/Alpha-beta và phép so cùng trạng thái |
| `4c63b0a` | Fast ConnectN random rollout, baseline và benchmark |
| `d61de73` | Heuristic rollout, policy trong config/log/HTML |
| `7f800d3` | Sweep, thống kê, Matplotlib/HTML, presets và tests |

Artifacts nằm trong `runs/` và được gitignore; giữ chúng nếu cần kiểm toán số liệu, không chỉ giữ HTML. Đây là kiểm chứng implementation và pilot; chưa chạy ma trận đầy đủ 4.000 ván.

## Sau Bài 1

Chốt bộ luật Xiangqi và luật hòa/lặp thế trước; sau đó mới thêm game factory, move nguồn–đích và state lịch sử phù hợp. Tách lượng giá theo game, rollout sinh lại nước hợp lệ mỗi bước và có giới hạn; nối simulator/replay di chuyển và bắt quân, rồi mới API/live. Không mặc định dùng ngưỡng “60 nước” từ ảnh. Bitboard, Zobrist, root alpha và lượng giá Gomoku nâng cao vẫn để sau.

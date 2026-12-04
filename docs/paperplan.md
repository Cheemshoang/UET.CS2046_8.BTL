# Kế hoạch chuẩn bị paper IEEE: Minimax, MCTS và các biến thể UCT

Cập nhật: 02/12/2026, giờ Việt Nam. Nguồn yêu cầu: [taskonclass](taskonclass.md). Hạn nộp trong đề: **10/12/2026**.

Đây là kế hoạch bàn giao và sổ theo dõi thí nghiệm. Trạng thái thực tế nằm ở mục 0; các phần còn lại mô tả thiết kế mục tiêu. Không xem số liệu pilot hoặc đo thử một nước là benchmark chính thức.

**Trạng thái mới nhất (02/12):** đã hoàn tất E7 và E8, không còn thí nghiệm sức chơi nào trong thiết kế đang chờ chạy. E7: heuristic MCTS 0W/0D/50L trước Alpha-Beta depth3, 93 phút 18 giây. E8: heuristic 12W/32D/6L trước random MCTS, score56% (95% CI48–64%), 86 phút 9 giây. Không lỗi kỹ thuật. Archive chính có **2.450 ván/49 cohort/13 dataset**, cộng 50 preliminary là **2.500 ván**; không tính pilot, E9/E10/E13. Đã đủ mục tiêu 2.000 ván gốc theo điều chỉnh Xiangqi 64/8 đã khai báo, cộng E5-S 250 và E12 200. Graph E9/E13 và graph E7/E8 đã xuất; xem phần tiếp tục dưới mục 0.

## 0. Đợt thực nghiệm giới hạn thời gian ngày 30/11/2026

Theo yêu cầu mới: chỉ chạy các nhóm nhẹ trong khoảng **2–3 giờ tổng**, bỏ qua nhóm nhiều giờ; không phải chờ đủ 3 giờ nếu đã thu đủ dữ liệu có ích. Giữ nguyên thuật toán, không tăng sức mạnh bot sau khi xem kết quả. Log và summary mới được lưu ở `paper/data/experiments/`; raw log được nén gzip và có SHA-256. Công cụ `scripts/summarize_paper_run.py` phát lại từng ván và tổng hợp theo cấu hình/định danh bot, thay cho việc trộn cohort bằng exporter cũ.

| Nhóm | Trạng thái hiện tại | Dữ liệu / ghi chú |
| --- | --- | --- |
| Preliminary 3×3 | Đã chạy 50 ván, 10.953 giây | 0 thắng, 49 hòa, 1 thua; `paper/data/ttt50_summary.json`; giữ riêng khỏi tuning |
| E2: tuning 3×3 | Đã chạy đủ 600 ván, 74.213 giây | `paper/data/experiments/e2_ttt/summary.json`; không lỗi kỹ thuật |
| E4: 5 biến thể 3×3 | Đã chạy đủ 250 ván, 26.734 giây | `paper/data/experiments/e4_ttt/summary.json`; c=0.5, I=1000; standard và progressive bias hòa 50/50 |
| E6: rollout 3×3 | Đã chạy đủ 50 ván, 4.302 giây | `paper/data/experiments/e6_ttt/summary.json`; heuristic 2 thắng, 48 hòa, 0 thua; I=500 |
| E3: tuning Gomoku | Đã chạy đủ 600 ván, 22 phút 47 giây | `experiments/e3_gomoku`; không lỗi kỹ thuật; MCTS random thua cả 600 ván trước AB depth 2 |
| E1: Minimax–Alpha-Beta | Đã chạy đủ 100 ván | 3×3: 50 hòa, 281.975 giây; Gomoku: mỗi bot 25 thắng/25 thua, 55.215 giây; `experiments/e1_ttt` và `e1_gomoku` |
| E9: đo cùng trạng thái | Đã hoàn tất | 6 thế 3×3 depth 9, 11 thế Gomoku depth 3, mỗi phép đo 3 lần; mọi root score khớp; `paper/data/search_cost_summary.json` |
| E10: verifier 3×3 | Đã hoàn tất với policy cố định | Giải đủ 5.478 thế/958 terminal, giá trị đầu=0; MCTS c=0.5/I=1000/RNG reset42 không thua sau duyệt mọi phản hồi (226 thế khi đi trước, 727 khi đi sau); `paper/data/ttt_verification.json` |
| E5: biến thể Gomoku | Đã chạy đủ 250 ván, 26.493 giây | `experiments/e5_gomoku`; c=1.4/I=100, mỗi biến thể 0W/0D/50L; không quyết định nào thăm lại nhánh gốc |
| E5-S: độ nhạy Gomoku | Đã chạy đủ 250 ván, 4 phút 26 giây | `experiments/e5s_gomoku`; c=1.4/I=1000; mỗi biến thể 0W/0D/50L; cả 1.224 quyết định đều thăm lại nhánh gốc; không thay E5 hoặc tune lại |
| E6 Gomoku | Đã chạy đủ 50 ván, 42 phút 45 giây | `experiments/e6_gomoku`; c=1.4/I=300; heuristic 40W/0D/10L trước random; không lỗi kỹ thuật; dưới giới hạn 60 phút |
| E7 / E8 Xiangqi | Hoãn trong đợt này | Chi phí heuristic đã đo cao; không mở nhóm nhiều giờ theo yêu cầu |
| E11: root snapshot | Đã lấy từ E4 | Seed 10042, ply1, c=0.5/I=1000; `paper/data/e11_root_example.json`, bảng được sinh từ log |

Đã khóa tham số theo đúng rule P1: **3×3 c=0.5/I=1000**, score tuning 50%; **Gomoku c=1.4/I=100**, mọi cấu hình score 0 nên đây chỉ là kết quả tie-break, không phải bằng chứng mạnh hơn. File `paper/data/selected_params.json` lưu nguồn. Tuning dùng seed 42–91, E4/E5 dùng 10042–10091, E6 dùng 20042–20091, tách preliminary 50042–50091. Nhóm bổ sung E5-S giữ c=1.4 và cùng lịch seed E5, chỉ tăng ngân sách cố định lên 1000, được quyết định sau chẩn đoán expansion-only và trước khi thu kết quả nhóm bổ sung; không được chọn lại cấu hình dựa trên nhóm này.

Kiểm tra đầu đợt: 26 test liên quan game/MCTS/strategy/simulation/reporting đạt; 5 test mới kiểm tra đổi bên, thua kỹ thuật, tie-break, chẩn đoán thăm lại nhánh và dừng tiến trình đạt. Không đánh dấu demo web đã được nghiệm thu. E5-S là 250 ván bổ sung ngoài mục tiêu 2.000 ván ban đầu; phân biệt rõ khi tính tổng.

**Đã khóa dữ liệu đợt đầu:** 1.900 ván thuộc E1–E6 + 250 ván E5-S = **2.150 ván mới/43 cohort**, mỗi cohort 50 ván và 25 ván mỗi bên, không lỗi kỹ thuật. Preliminary 50 ván cũ giữ riêng (tổng dữ liệu thi đấu hiện có 2.200 ván); pilot, E9 và E10 không cộng vào tổng này. Các lượt chạy máy của đợt diễn ra từ khoảng 17:55 đến 19:31 ngày 30/11, giờ Việt Nam (~1 giờ 36 phút kể cả pilot/chuẩn bị giữa các nhóm), không có nhóm kéo dài nhiều giờ. Manifest ánh xạ 9 dataset của đợt đầu về run, commit, số ván và checksum; E12 bên dưới bổ sung thêm 2 dataset. E7/E8 (100 ván dự kiến) chưa chạy, nên không gọi mục tiêu 2.000 ván gốc là hoàn thành.

Các kết luận đã đủ dữ liệu để viết:

- **RQ1:** E9 giảm mean node từ 92.947 xuống 705,8 trên 6 thế 3×3 (131,7 lần), và 260,7 xuống 120 trên 11 thế Gomoku (2,17 lần). Mọi root candidate value khớp; không suy rộng thành cận tăng tốc cho mọi thế.
- **RQ2:** Tuning 3×3 không thắng solver; I=100 thua 13–17 ván/cấu hình, I=5000 hòa hết. c=0.5/I=1000 cũng hòa hết nên được chọn theo rule ưu tiên ít iteration. Gomoku thua toàn bộ lưới nên tham số chọn chỉ là tie-break.
- **RQ3:** E4 lần lượt có số thua standard/no_sqrt/no_log/variance-proxy/progressive-bias là 0/1/5/2/0 trên 50 ván mỗi loại. E5 ở I=100 chưa kích hoạt UCT ở gốc; E5-S ở I=1000 đã kích hoạt nhưng vẫn thua hết. Không gọi các công thức tương đương hay có xếp hạng tổng quát.
- **RQ4:** E6 3×3 heuristic có 2 thắng/48 hòa/0 thua trước MCTS random ở cùng I=500; chỉ hai ván quyết định. Gomoku ở I=300 có 40 thắng/0 hòa/10 thua, score 80% (95% bootstrap theo bên: 68–90%); heuristic thắng 22/25 khi đi trước và 18/25 khi đi sau. Mean time random 172,60 ms/nước, heuristic 10.447,47 ms/nước (~60,5 lần). Đây là đấu trực tiếp hai MCTS, khác đối thủ Alpha-Beta ở E2–E5; không kết luận heuristic đã đánh bại AB.
- **RQ5/RQ6:** Xiangqi chưa có benchmark trong đợt giới hạn này. Chứng nhận 3×3 đã có nhưng chỉ hỗ trợ giá trị game tối ưu=0 và policy MCTS cố định được mô tả, không phải mọi seed.

### Bổ sung E12: rollout heuristic trước Alpha-Beta (yêu cầu mới)

Đăng ký thiết kế trước khi thu kết quả: chạy riêng cho 3×3 và Gomoku, standard UCT, giữ ngân sách rollout đã dùng ở E6 (3×3 c=0.5/I=500; Gomoku c=1.4/I=300), cutoff 225. Alpha-Beta giữ đúng baseline E2/E3: depth 9 cho 3×3; depth 2/top-8/radius 1 cho Gomoku; ordering on, TT off, iterative off. Không chỉnh thuật toán hoặc chọn lại c/I theo kết quả E12.

- Mỗi game: 50 ván heuristic vs AB và 50 ván random vs cùng AB để có đối chứng cùng ngân sách; tổng 200 ván/4 cohort, 25 ván mỗi bên cho từng cohort.
- Seed chính 60042–60091, pilot 910042–910043; cùng lịch seed/đổi bên cho hai rollout, tách khỏi các nhóm cũ. Đây là lịch seed chung theo index, không gọi hai ván đổi bên liên tiếp là paired-seed.
- Config: `configs/paper/e12_heuristic_ab_ttt.json`, `e12_heuristic_ab_gomoku.json`; pilot tương ứng `pilot_e12_ttt.json`, `pilot_e12_gomoku.json`.
- Chạy pilot trước; dùng wrapper giới hạn thời gian, một nhóm nặng tại một thời điểm. Không gộp các đối chứng E12 với E4/E5/E6 vì khác seed/ngân sách hoặc đối thủ.
- Pilot: 4 ván 3×3 sạch lỗi trong 2,904 giây; 4 ván Gomoku sạch lỗi trong 77,601 giây. Ước lượng Gomoku từ thinking time khoảng 10 phút, dự phòng khoảng 20 phút; giới hạn cứng nhóm chính 60 phút. Nguồn dự báo: `paper/data/e12_pilot_eta.json`.
- E12 3×3 đã hoàn tất 100 ván trong 10,620 giây: mỗi rollout 0W/46D/4L, thua đều ở bên đi sau; mean thinking random 20,53 ms, heuristic 20,08 ms. Đã replay/kiểm tra và lưu `paper/data/experiments/e12_ttt`.
- E12 Gomoku đã hoàn tất 100 ván trong 1.032,376 giây (~17 phút 12 giây): mỗi rollout 0W/0D/50L, 25 thua mỗi bên. Mean thinking random 293,94 ms/nước, heuristic 12.558,93 ms/nước. Không lỗi kỹ thuật; đã replay và lưu `paper/data/experiments/e12_gomoku`.
- Đã hoàn tất 200 ván E12/4 cohort, không tính 8 ván pilot. Tổng archive các đợt mới hiện có **2.350 ván/47 cohort/11 dataset**; thêm 50 ván preliminary cũ là 2.400 ván. Đợt đầu vẫn là 2.150 ván như bảng trên; E12 không thay thế E7/E8 còn hoãn.
- Bảng `paper/tables/heuristic_ab_rows.tex` và hình `paper/figures/heuristic_vs_ab.pdf`/PNG được sinh từ summary đã kiểm chứng và đưa vào paper. Hình tuning Gomoku phẳng toàn 0 giữ ở dữ liệu bổ sung. Manifest đã cập nhật đủ 11 dataset.
- Kết luận E12: không quan sát thấy tăng score của heuristic trước AB ở hai ngân sách đã chốt. Gomoku thắng 40/50 trước random MCTS trong E6 nhưng vẫn thua 50/50 trước AB ở E12; lợi ích phụ thuộc đối thủ. Không gọi hai rollout tương đương về sức chơi tổng quát, và không tune lại để xóa kết quả âm. Bốn ván thua 3×3 ở I=500 không phủ định verifier I=1000/reset42.

### Tiếp tục ngày 01/12: các graph còn thiếu

Các nhóm E1–E6, E9–E12 và E5-S đã đủ dữ liệu, không chạy lại. Đợt tiếp tục đã hoàn tất E7/E8 và xuất graph E9 từ dữ liệu cũ. E13 bổ sung đồ thị chi phí mở đầu cờ tướng, không thay thế số liệu sức chơi.

**Khóa điều chỉnh trước khi có kết quả thi đấu cờ tướng:** trạng thái đầu có 44 nước hợp lệ nên 30 iterations không dùng UCT ở gốc. E7/E8 chuyển sang standard UCT c=1.4, **64 iterations, rollout cutoff 8**, giữ luật max_halfmoves=120, không rút ngắn ván thật. Đây là cấu hình mở rộng theo ngân sách CPU, chưa tune để gọi là tối ưu. Cấu hình 30 iterations/cutoff 60 cũ giữ làm điểm hiệu năng trong E13; không trộn hai cấu hình.

| Việc | Cấu hình / dữ liệu | Trạng thái và điều kiện |
| --- | --- | --- |
| E13: chi phí cờ tướng | 3 thế mở đầu cố định ply 0/4/8 từ RNG70042; mỗi model 3 lần tuần tự, RNG quyết định reset42; AB depth3/top16/TT on; MCTS random/heuristic 64/8 và heuristic 30/60 | Đã xong 36 quyết định trong 414,527 giây; protocol/raw/CSV/summary ở paper/data/xiangqi_cost, hash đã kiểm chứng; chỉ báo chi phí, không W/D/L |
| E8: rollout cờ tướng | Random vs heuristic, cùng c=1.4/I=64/cutoff8; 50 ván, 25 mỗi bên, seed40142 | Đã hoàn tất 50 ván trong 5.169,111 giây (86 phút 9 giây), không lỗi; heuristic 12W/32D/6L; dataset experiments/e8_xiangqi |
| E7: cờ tướng vs AB | AB depth3/top16/TT on/ordering on/iterative off; MCTS heuristic c=1.4/I=64/cutoff8; 50 ván seed40042 | Đã hoàn tất 50 ván trong 5.598,124 giây (93 phút 18 giây), không lỗi; MCTS 0W/0D/50L; dataset experiments/e7_xiangqi |
| Graph E9 | search_cost.csv + search_cost_summary.json đã kiểm chứng | Đã xuất search_efficiency.pdf/PNG từ dữ liệu cũ, không chạy lại benchmark |

E8 đã qua pilot: 104 và 137 ply, kết thúc bình thường; tổng elapsed 720,123 giây trên hai ván chạy song song. Dự báo 50 ván/4 worker từ elapsed toàn ván: 4.500,768 giây (~75 phút), dự phòng x1.5 = 6.751,153 giây (~113 phút). Lưu paper/data/e8_pilot_eta.json; main có giới hạn 120 phút. Chọn cấu hình theo tính khả thi và việc kích hoạt UCT, không theo W/D/L pilot. Ưu tiên E8 để có graph rollout cờ tướng; E7 chỉ chạy main nếu pilot và ngân sách còn lại phù hợp.

E8 chính thức đã replay và lưu đầy đủ: 12 thắng/32 hòa/6 thua cho heuristic, score56%, bootstrap95%48–64% bao gồm50% nên chưa kết luận mạnh hơn rõ ràng. Cả32 ván hòa là do lặp; nguồn paper/data/xiangqi_draw_causes.json. Mean thinking random248,65ms, heuristic6.912,74ms (~27,8 lần), mean game length110,68ply; không lỗi kỹ thuật. E7 pilot2 ván đã replay/archived riêng trong paper/data/pilots/e7_xiangqi; tổng elapsed560,486 giây, dự báo50/4worker58–88 phút. ETA lưu paper/data/e7_pilot_eta.json, main nguồn runs/paper/e7-xiangqi/20261201-152720-483e4fe0, giới hạn đo tuyệt đối05:15 để dành45phút QA trước06:00.

**Kết quả cuối E7:** 50 ván đã replay, nén log, kiểm SHA-256 và lưu config/metadata tại `paper/data/experiments/e7_xiangqi`. MCTS thua 25 ván mỗi bên; toàn bộ 1.071 quyết định đều có thăm lại nhánh gốc. Mean thinking AB14.893,69ms/nước, MCTS5.335,60ms/nước; mean game length43,34ply. Đây là hai ngân sách cấu hình khác nhau, không phải cùng CPU time. Runtime thực tế93 phút18 giây vượt ETA pilot58–88 phút nhưng còn xa hạn cho phép. Không tune lại theo kết quả âm. `xiangqi_vs_ab.pdf`/PNG xuất riêng; dòng Xiangqi đã thêm vào bảng fixed-opponent trong paper. `rollout_comparison.pdf`/PNG hiện đủ cả ba game. Hình chi phí `search_efficiency` và `xiangqi_opening_cost` cũng đã có PDF vector/PNG.

**Khóa dữ liệu cuối:** 13 dataset/49 cohort/2.450 ván chính đủ 50 ván/cohort, 25 mỗi bên, không lỗi kỹ thuật; đã kiểm lại mọi hash raw gzip. Engine `src/` không đổi so với commit ca8401b27033a72dda493281494a350d0575b493. Không còn sweep/thí nghiệm nào cần chạy để làm đầy graph của kế hoạch này; demo web và xác nhận thông tin nộp vẫn là việc nghiệm thu riêng.

Đã chạy 12 test Xiangqi/game và heuristic đạt ngày 01/12. Đợt tiếp tục chỉ chạy một nhóm nặng tại một thời điểm, có pilot/ETA và wrapper giới hạn. **Người dùng đã gia hạn đến 06:00 sáng 02/12/2026, giờ Việt Nam (23:00 UTC ngày 01/12), thay trần 2–3 giờ trước đó.** E8 chạy trước, sau đó pilot và main E7; E7 kết thúc khoảng00:00 ngày02/12, sớm hơn nhiều so với hard stop05:15 đã đặt để dành45phút QA. Không có main bị cắt dở, không hạ số ván và không cần chạy cho đủ đến06:00.

## 1. Mục tiêu và các quyết định đã chốt

- Viết paper **tiếng Anh, dự kiến 6–8 trang**, đúng IEEE conference; đề yêu cầu tối thiểu 4–5 trang và abstract không quá 200 từ.
- Có phần bắt buộc và bonus: Minimax/Alpha-Beta, MCTS/UCT, khảo sát `c` và iteration, rollout heuristic, các biến thể UCT và cờ tướng.
- Nộp PDF, nguồn LaTeX có thể biên dịch, GitHub, cấu hình và dữ liệu dẫn chứng; chuẩn bị vấn đáp 10–15 phút và demo Tic-tac-toe.
- **Chọn `c` và iteration bằng UCT standard trước; sau đó giữ nguyên chúng để so sánh 5 biến thể.** Không quét lại toàn bộ lưới cho từng biến thể trong kế hoạch mặc định.
- Chọn tham số **riêng cho 3×3 và Gomoku**, không lấy tham số tốt trên 3×3 rồi gọi là tối ưu cho Gomoku/cờ tướng.
- Mỗi cấu hình thi đấu chính thức có **50 ván, 25 ván mỗi bên**. Đổi bên đã nằm trong 50 ván, không nhân đôi thành 100.
- Mọi thuật toán hiện chạy CPU. `--jobs 4` song song các ván; không dùng GPU và không chia iteration trong một bot lên GPU.
- Với dữ liệu máy hiện tại, dùng **rollout random trong sweep chọn tham số và so sánh biến thể**. Đo heuristic bằng thí nghiệm riêng để tránh sweep heuristic lớn gây timeout và kéo dài nhiều ngày.
- Kế hoạch mặc định dưới đây có **2.000 ván chính thức**, chưa tính pilot, kiểm chứng duyệt nhánh và đo cùng trạng thái. Đây là lựa chọn thiết kế cho hai game, không phải số ván bắt buộc do đề quy định.
- Không mở thêm bài toán AI thực tế hoặc huấn luyện neural network trong phạm vi này.

### Phân biệt các tham số

| Tham số | Điều khiển việc gì? |
| --- | --- |
| `c` | Hệ số khám phá trong công thức chọn nhánh UCT |
| `iterations` | Số vòng Selection–Expansion–Rollout–Backpropagation để chọn **một nước** |
| `games` | Số **trận hoàn chỉnh** để thống kê thắng/hòa/thua |

Ví dụ `c=1.4, iterations=1000, games=50`: chơi 50 trận; mỗi lượt MCTS chạy 1.000 vòng tìm kiếm với `c=1.4`. Bốn giá trị `c` × ba mức iteration tạo 12 cấu hình; 50 ván/cấu hình tạo 600 ván.

## 2. Hiện trạng repo và phần cần hoàn thiện

### Đã có

- Engine 3×3, Gomoku 15×15 thắng ít nhất 5 quân liên tiếp và Xiangqi 9×10.
- `MinimaxAgent`: bật/tắt Alpha-Beta, move ordering, iterative deepening và transposition table.
- `MCTSAgent`: năm biến thể UCT, hai rollout policy, giới hạn rollout và lượng giá khi dừng mô phỏng.
- Runner theo seed, đổi bên, chạy nhiều process, CSV/JSONL, metadata và replay HTML.
- `configs/sweeps/` và `scripts/plot_ieee.py` để làm điểm xuất phát.
- Môi trường hiện có `matplotlib`, MiKTeX với `latexmk`, `pdflatex`, `bibtex`, và công cụ `pdftoppm`/`pdfinfo` của runtime.

### Những điều chưa đủ để đưa thẳng vào paper

- Hai sweep cũ có 80 ván nhưng chia thành 40 cấu hình: chỉ 2 ván/cấu hình.
- Sweep Gomoku cũ có 35 ván thua kỹ thuật vì timeout; không dùng chúng như 35 trận thua do sức chơi.
- Log benchmark cờ tướng E7/E8/E13 đã hoàn tất và lưu theo mục 0. Bản thảo `paper/main.tex` đã có đủ số liệu; còn nghiệm thu demo và thông tin tác giả trước nộp.
- Tài liệu cũ có chỗ không khớp code hiện tại; mô tả phương pháp phải đối chiếu implementation đã khóa.
- `plot_ieee.py` đang cộng thắng=1, hòa=0.5 rồi ghi nhãn lẫn giữa score và win rate; chưa đủ chính xác để xuất hình nộp.
- Script hiện nhóm dữ liệu đồ thị còn thiếu chiều game/đối thủ/cấu hình, nhận diện baseline qua tên; phải sửa trước khi tổng hợp nhiều nhóm thí nghiệm.
- Lần chạy test trong phiên này: **49 test, 47 đạt, 2 lỗi web do socket bị chặn `WinError 10013`**. Chưa thể coi demo web đã được nghiệm thu.
- E10 mới đã duyệt mọi phản hồi cho MCTS standard/random c=0.5/I=1000, reset RNG42 mỗi quyết định; không thua trong phạm vi policy đó. Không suy ra MCTS hữu hạn bất bại với mọi seed/ngân sách.

Không gộp log từ các commit, thuật toán hoặc cấu hình khác nhau để đủ mẫu. Lưu log cũ làm tư liệu, tạo run mới cho paper.

## 3. Câu hỏi nghiên cứu và cách diễn giải

| ID | Câu hỏi | Bằng chứng cần có |
| --- | --- | --- |
| RQ1 | Alpha-Beta giảm chi phí so với Minimax bao nhiêu? | Số nút, cutoffs, thời gian trên cùng trạng thái/cùng depth |
| RQ2 | `c` và iteration ảnh hưởng thế nào đến MCTS? | Đường iteration–win rate, loss/score và chi phí, mỗi `c` một đường |
| RQ3 | Ở cấu hình đã chọn, công thức UCT nào hoạt động tốt hơn? | W/D/L, score, thời gian của 5 biến thể trên seed đánh giá mới |
| RQ4 | Rollout heuristic thay đổi sức chơi và chi phí thế nào? | Random vs heuristic với cùng ngân sách iteration và điều kiện khác |
| RQ5 | Khả năng mở rộng sang cờ tướng và giới hạn hiện tại là gì? | Benchmark Xiangqi và phân tích chi phí/luật giản lược |
| RQ6 | Phạm vi nào hỗ trợ nhận định MCTS không thua trên 3×3? | Đấu với solver và kiểm chứng phản hồi, hoặc phản ví dụ được lưu |

Quy tắc viết kết luận:

- “Tham số được chọn bằng UCT standard trên tập tuning”, không gọi là tối ưu toàn cục hay tối ưu cho mọi biến thể.
- So sánh cùng iteration trả lời câu hỏi ở cùng số vòng tìm kiếm; **không có nghĩa cùng thời gian CPU**.
- Nếu không có thất bại trong 50 ván, chỉ viết không quan sát thấy thất bại trong 50 ván; không suy ra xác suất thua bằng 0.
- Progressive bias là kỹ thuật đã có trong tài liệu; đóng góp ở đây là triển khai/áp dụng/đánh giá, không tự nhận phát minh công thức.
- So sánh heuristic là đánh giá policy hiện thực trong repo; cùng iteration chưa tách được hiệu quả chiến thuật khỏi chi phí triển khai.

## 4. Quy trình chuẩn bị, chọn tham số và đánh giá

### P0. Kiểm tra trước khi chạy dài

1. Chạy test engine, strategy, MCTS, simulation và reporting; xử lý lỗi thuật toán/ghi log trước.
2. Tạo các config dành cho paper trong `configs/paper/`; không chạy mù các preset sweep cũ vì chúng có lưới, rollout và timeout khác kế hoạch này.
3. Khóa commit, cấu hình luật, lượng giá, tie-break và policy; ghi lại phiên bản Python, CPU, RAM, OS, số worker.
4. Thêm thông tin còn thiếu vào metadata/manifest; không ghi token, thông tin tài khoản hay dữ liệu máy không liên quan.
5. Đo pilot hai ván đổi bên cho mỗi cấu hình trước đợt chính; seed pilot bắt đầu 900042, lưu riêng, không cộng vào 50 ván chính.
6. Dùng `jobs=1` để đo hiệu năng thuật toán; sweep sức chơi có thể dùng tối đa 4 worker sau khi pilot trên đúng số worker đó.
7. Ghi thời gian chạy thực tế theo nhóm, thời gian mỗi nước, số nước mỗi ván và lỗi. Dự báo thời gian bằng tổng thời gian pilot, không chỉ nhân thời gian nước mở đầu.

### P1. Chọn tham số bằng UCT standard

Chạy độc lập cho 3×3 và Gomoku:

```text
uct_variant = standard
rollout_policy = random
c ∈ {0.5, 1.0, 1.4, 2.0}
iterations ∈ {100, 1000, 5000}
games = 50 cho từng tổ hợp
swap_sides = true
seed = 42 (runner tạo seed 42..91)
```

- Mỗi game có 4 × 3 × 50 = **600 ván tuning**.
- Đối thủ cố định: Alpha-Beta depth 9 cho 3×3; Alpha-Beta depth 2, `max_candidates=8`, `radius=1` cho Gomoku.
- Đối thủ bật move ordering, tắt iterative deepening và TT trong hai sweep này để giữ baseline đơn giản và nhất quán.
- Không thay độ sâu đối thủ giữa các điểm trên đồ thị.
- Chỉ xếp hạng cấu hình không có thua kỹ thuật. Chọn score `(wins + 0.5*draws)/games` cao nhất; nếu bằng nhau chọn iteration thấp hơn, sau đó `c` gần 1.4 hơn, cuối cùng `c` nhỏ hơn.
- Chốt quy tắc trước khi xem kết quả. Đây là quy tắc chọn thực nghiệm, không khẳng định chênh lệch nhỏ có ý nghĩa thống kê.
- Lưu hai cặp `(c*_ttt, I*_ttt)` và `(c*_gomoku, I*_gomoku)` trong `paper/data/selected_params.json`, cùng rule, run ID, commit, opponent và rollout.
- Không điền trước giá trị “tốt nhất” khi chưa chạy dữ liệu.

### P2. Khóa tham số, đánh giá năm biến thể

Với từng game, dùng cặp tham số đã chọn cho game đó:

```text
c = c* của game
iterations = I* của game
rollout_policy = random
uct_variant ∈ {standard, no_sqrt, no_log, ucb1_tuned, progressive_bias}
bias_weight = 1.0
games = 50 cho từng biến thể
swap_sides = true
seed = 10042 (10042..10091, tách khỏi tuning)
```

- Cả năm biến thể gặp **cùng đối thủ Alpha-Beta của P1**, không cho mỗi biến thể gặp một đối thủ khác nhau.
- Mỗi game **250 ván**, hai game **500 ván**. Chạy lại standard trên seed mới để có baseline đánh giá độc lập.
- Không so score tuning của standard với score đánh giá của biến thể khác như cùng một tập.
- Không mặc định đây là head-to-head với standard. Trục đồ thị phải ghi rõ score/win rate **vs Alpha-Beta baseline**.
- Mọi nhãn/caption công bố `c*`, `I*`, rollout, đối thủ và số ván. Không quét 4 `c` × 3 iteration lần nữa cho từng biến thể.
- Nếu sau này muốn tối ưu riêng từng biến thể, đó là thí nghiệm bổ sung, không thuộc 2.000 ván mặc định.

### P3. Rollout heuristic và cờ tướng

- Rollout: standard UCT, `c=c*` theo game, hai bot random và heuristic đấu trực tiếp, cùng cutoff 225. 3×3 dùng `I_roll=min(I*,500)`; Gomoku dùng `I_roll=min(max(I*,300),500)`.
- Điều chỉnh thiết kế trước khi chạy rollout Gomoku trong đợt giới hạn thời gian: mức 100 nhỏ hơn 225 nước hợp lệ ở gốc, có thể khiến lựa chọn cuối chỉ phá hòa giữa các nhánh thăm một lần. Mức tối thiểu 300 cho phép UCT và reward rollout tham gia vào phân bổ lượt thăm. Thay đổi này không áp dụng cho E5: so sánh biến thể vẫn dùng đúng `I*` đã chọn ở E3. Chỉ mở rollout Gomoku nếu pilot và giới hạn chạy phù hợp thời gian người dùng cho phép; nếu không thì hoãn và giữ ô trống.
- Chạy 50 ván 3×3 và 50 ván Gomoku, seed 20042. Mức rollout 300–500 là lựa chọn kiểm soát CPU/cho phép lựa chọn nhánh, không phải cấu hình tối ưu đã tune cho heuristic.
- Báo W/D/L và thời gian **riêng từng policy**; không gộp cả hai bot vào cùng trung bình làm score tự triệt tiêu về 50%.
- Cờ tướng là thử nghiệm mở rộng chưa tune c: thiết lập thi đấu hiện tại (đăng ký 01/12 trước W/D/L) là `c=1.4`, `iterations=64`, `max_rollout_steps=8`. Thiết kế 30/60 cũ chỉ giữ trong E13 để hiệu chuẩn, không dùng làm cấu hình thi đấu hiện hành.
- Không mặc định dùng preset cờ tướng 300 iteration hiện có: phép đo thử cho thấy heuristic 10 iteration đã mất khoảng 4–5 giây/nước.

## 5. Danh sách task phải chạy và sản phẩm tương ứng

| ID | Task | Cấu hình chính | Số ván | Seed đầu | Sản phẩm |
| --- | --- | --- | ---: | ---: | --- |
| E1 | Minimax vs Alpha-Beta | 3×3 depth 9 và Gomoku depth 3; cùng ordering, TT off, iterative off; Gomoku top-8/radius 1 | 100 | 30042 / 30142 | W/D/L, chi phí; bổ sung đo cùng trạng thái cho RQ1 |
| E2 | Tune MCTS standard 3×3 | 4 `c` × 3 iteration, random, vs Alpha-Beta depth 9 | 600 | 42 | Đồ thị tuning 3×3 và tham số được chọn |
| E3 | Tune MCTS standard Gomoku | 4 `c` × 3 iteration, random, vs Alpha-Beta depth 2/top-8 | 600 | 42 | Đồ thị tuning Gomoku và tham số được chọn |
| E4 | Năm biến thể trên 3×3 | Khóa `c*_ttt`, `I*_ttt`, random, cùng đối thủ E2 | 250 | 10042 | So sánh biến thể trên tập đánh giá |
| E5 | Năm biến thể trên Gomoku | Khóa `c*_gomoku`, `I*_gomoku`, random, cùng đối thủ E3 | 250 | 10042 | So sánh biến thể trên tập đánh giá |
| E6 | Random vs heuristic | 50 ván/game cho 3×3 và Gomoku, `c*`, `I_roll`, standard | 100 | 20042 | So sánh rollout và chi phí |
| E7 | Xiangqi Alpha-Beta vs MCTS | AB depth 3/top-16, TT on, ordering on, iterative off; MCTS standard/heuristic, 64 iteration/cutoff 8 (điều chỉnh 01/12) | 50 | 40042 | Bảng mở rộng cờ tướng |
| E8 | Xiangqi random vs heuristic | Cùng standard, `c=1.4`, 64 iteration, cutoff 8 (điều chỉnh 01/12) | 50 | 40142 | So sánh rollout cờ tướng |
| | **Tổng chính thức** | Không tính pilot và các phép kiểm chứng bên dưới | **2.000** | | |

Phân bổ: E1 100 + tuning 1.200 + biến thể 500 + rollout ConnectN 100 + Xiangqi 100 = 2.000. Nếu chỉ làm chuỗi tuning + biến thể cho một game, riêng chuỗi đó là 600 + 250 = 850 ván.

### E9. Đo Minimax/Alpha-Beta trên cùng trạng thái

- Chỉ đấu hai thuật toán chưa đủ để so chi phí, vì chúng có thể đi qua trạng thái khác nhau.
- Từ hai replay pilot E1 của mỗi game, lấy các trạng thái chưa kết thúc ở ply 0, 2, 4, 6 cho 3×3; ply 0, 4, 8, 12, 16, 20 cho Gomoku. Bỏ trạng thái terminal và khử bản sao theo board/to_move.
- Lưu corpus cùng nguồn replay. Chạy hai thuật toán trên cùng corpus với cùng depth/ordering/ứng viên, `use_tt=false`, `iterative_deepening=false`, RNG 42.
- Đếm nodes/cutoffs và so root value. Chạy đo thời gian ba lần, tuần tự `jobs=1`, báo median mỗi trạng thái; không chạy song song với sweep khác lúc đo.
- Nếu giá trị tìm kiếm khác nhau ngoài sai số số học, dừng phân tích hiệu quả và điều tra implementation trước.
- Đầu ra: `search_cost.csv`, bảng nodes/cutoffs/ms và speedup. Đây là phép đo trạng thái, không cộng vào số ván.

### E10. Kiểm chứng không thua trên 3×3

- Dùng standard/random với `(c*_ttt,I*_ttt)` đã khóa; không thay bằng Minimax fallback để che ván thua.
- Tạo verifier duyệt mọi phản hồi của đối thủ, lần lượt cho MCTS cầm X và O; mỗi lần MCTS quyết định tại một state dùng `random.Random(42)` mới để định nghĩa policy cố định.
- Policy chọn nước phụ thuộc cả `State` hiện tại; memoization dùng state đầy đủ phù hợp với engine. Lưu nước đã chọn để không tính lại search khi không cần.
- Ghi số trạng thái/terminal đã kiểm tra, seed, ngân sách, cấu hình và đường đi phản ví dụ nếu thua. Có thể dừng ngay khi tìm được phản ví dụ và báo rõ kiểm chứng chưa duyệt hết.
- Nếu verifier duyệt xong không thua, kết luận chỉ áp dụng cho policy cố định đó và mọi phản hồi đã duyệt. Không chuyển thành bảo đảm cho mọi seed hoặc mọi ngân sách MCTS.
- Nếu chỉ hoàn thành benchmark mà chưa xong verifier, ghi đây là giới hạn; không đánh dấu yêu cầu “bất bại” đã được chứng minh.

### E11. Bảng thống kê tại nút gốc

- Lấy lượt MCTS standard đầu tiên trong run E4 có ứng viên đã thăm; ưu tiên seed 10042 và giữ nguyên việc chọn mẫu này dù kết quả đẹp/xấu.
- Tái dựng bàn trước nước đi từ replay, xuất hình bàn cờ và bảng tất cả ứng viên gốc đã mở: tọa độ, `W`, `N`, `W/N`, UCT; đánh dấu nước có N lớn nhất và nước thực sự được chọn.
- Ghi game, side, seed, ply, `c`, iteration, rollout, quy ước tọa độ. Không lấy “bảng đầu tiên tìm thấy” mà không xác định nguồn.
- `W` trong code là tổng reward; có hòa hoặc giá trị lượng giá thì không gọi là số lần thắng nguyên. Bảng này minh họa cơ chế, không tự nó chứng minh chọn theo N luôn tốt hơn.

## 6. Cấu hình, timeout và lệnh chạy

### Quy tắc chung

- Tạo config thật bằng `src.simulation.config` hiện có; giữ nguyên API `Decision`, `State`, `MCTSAgent`, runner và schema log trừ phần metadata bổ sung thực sự cần thiết.
- Khai báo rõ `params`, `budget`, game, seed, `games`, `swap_sides`; dùng khóa **`rollout_policy`**, không dùng khóa cũ `rollout` trong config bot.
- Runner hiện dùng seed `base + match_index`; hai ván đổi bên liên tiếp không có cùng seed. Chỉ mô tả là lịch đổi bên cân bằng, không gọi là paired-seed protocol.
- Timeout khởi điểm: E1 120 giây/nước; E2/E4 30 giây; E3/E5/E6 120 giây; E7/E8 120 giây. Pilot phải kiểm tra đúng số worker định chạy.
- Nếu pilot có timeout: cho toàn nhóm so sánh cùng giới hạn mới bằng `max(giới hạn cũ, ceil(3*t_max_thành_công), 2*giới hạn đã timeout)`, tối đa 3.600 giây theo validator; chạy pilot lại và lưu lựa chọn. Một task không qua được pilot thì chưa đủ điều kiện chạy chính thức.
- Không tự giảm iteration hoặc rollout cutoff sau khi xem kết quả. Đổi thuật toán/ngân sách thì tạo đợt thí nghiệm mới, ghi rõ và không gộp log.
- Nếu có lỗi ở run chính: giữ log lỗi, xác định nguyên nhân, chạy lại toàn cấu hình với thiết lập đã sửa. Giữ số lượng/lý do lỗi trong mục reliability; không chỉ thay riêng những ván thua.

### Ví dụ config E2 đầy đủ để triển khai

Đã tạo `configs/paper/e2_tune_ttt.json` theo thiết lập dưới đây; xem file thực tế để có đầy đủ trường cấu hình được dùng:

```json
{
  "game": {"name": "tic_tac_toe", "size": 3, "connect": 3},
  "players": [
    {
      "name": "Alpha-Beta Baseline",
      "strategy": "src.strategies.minimax:MinimaxAgent",
      "params": {
        "alpha_beta": true,
        "move_ordering": true,
        "iterative_deepening": false,
        "use_tt": false,
        "max_candidates": 8,
        "radius": 1
      },
      "budget": {"depth": 9, "timeout_seconds": 30}
    },
    {
      "name": "MCTS Standard",
      "strategy": "src.strategies.mcts:MCTSAgent",
      "params": {
        "c": 1.4,
        "uct_variant": "standard",
        "rollout_policy": "random",
        "max_rollout_steps": 225,
        "bias_weight": 1.0
      },
      "budget": {"iterations": 1000, "timeout_seconds": 30}
    }
  ],
  "seed": 42,
  "games": 50,
  "swap_sides": true,
  "sweep": {
    "players.1.params.c": [0.5, 1.0, 1.4, 2.0],
    "players.1.budget.iterations": [100, 1000, 5000]
  }
}
```

E3 đổi game thành `gomoku`, size 15/connect 5, baseline depth 2, timeout 120. E4/E5 **bỏ sweep `c`/iteration**, điền giá trị đã chọn thật, đổi seed thành 10042 và chỉ sweep `players.1.params.uct_variant` qua năm biến thể. E6 cấu hình hai MCTS có cùng `c*`, `I_roll`, khác `rollout_policy`; E7/E8 dùng Xiangqi và thiết lập ở bảng task. Tên bot chỉ để trình bày, không dùng tên làm logic phân loại dữ liệu.

### Lệnh thực hiện khi config đã được tạo và pilot đã đạt

```powershell
uv sync --extra plot
uv run python -m unittest discover -s tests -v

uv run python -m scripts.run_bounded_experiment configs/paper/e1_minimax_ab_ttt.json --jobs 1 --seconds 900 --output runs/paper/e1-ttt
uv run python -m scripts.run_bounded_experiment configs/paper/e1_minimax_ab_gomoku.json --jobs 1 --seconds 300 --output runs/paper/e1-gomoku
uv run deletemyai run configs/paper/e2_tune_ttt.json --jobs 4 --output runs/paper/e2
uv run deletemyai run configs/paper/e3_tune_gomoku.json --jobs 4 --output runs/paper/e3

# Chỉ tạo/chạy E4–E6 sau khi đã khóa selected_params.json từ E2/E3.
uv run deletemyai run configs/paper/e4_variants_ttt.json --jobs 4 --output runs/paper/e4
uv run deletemyai run configs/paper/e5_variants_gomoku.json --jobs 4 --output runs/paper/e5
uv run python -m scripts.run_bounded_experiment configs/paper/e6_rollout_ttt.json --jobs 4 --seconds 300 --output runs/paper/e6-ttt
uv run python -m scripts.run_bounded_experiment configs/paper/e5s_gomoku_1000.json --jobs 4 --seconds 600 --output runs/paper/e5s
uv run python -m scripts.run_bounded_experiment configs/paper/e6_rollout_gomoku.json --jobs 4 --seconds 3600 --output runs/paper/e6-gomoku
# E7/E8 đã có config 64/8 ngày 01/12; chỉ chạy main sau khi pilot và ETA được chấp nhận.

# Phát lại/kiểm tra một run thực tế rồi mới xuất hình và bảng.
uv run python -m scripts.summarize_paper_run runs/paper/e2/<run-id> e2_ttt --wall-seconds <observed-seconds>
uv run python -m scripts.render_paper_results

# Demo riêng, không chạy cùng lúc với phép đo thời gian E9.
uv run deletemyai serve --port 8000
```

Không chạy lại nguyên khối nếu chỉ cần biên dịch paper; xem mục 0 để tránh chạy lại các cohort đã hoàn tất. E9/E10 đã có `scripts/benchmark_search.py` và `scripts/verify_ttt.py`, với assert kiểm tra giá trị/certificate. Dùng thư mục tạm cho test có ghi file.

## 7. Danh sách chart/bảng phải đủ để viết paper

| Asset | Nguồn | Nội dung bắt buộc | Đưa ở đâu? |
| --- | --- | --- | --- |
| Table I: setup | Config + metadata/manifest | Game/luật, opponent, depth/iteration, policy, `c`, số ván, timeout và CPU | Experimental Setup |
| Table II: search efficiency | E9, hỗ trợ bởi E1 | Cùng trạng thái/depth, nodes, cutoffs, median ms, speedup AB | Results/RQ1 |
| Fig. 1: tuning TTT | E2 | Iteration–win rate (%), bốn đường `c`; panel score/loss nếu win rate đều 0 khi gặp solver | Results/RQ2 |
| Fig. 2: tuning Gomoku | E3 | Iteration–win rate (%), bốn đường `c`, cùng opponent và random rollout | Results/RQ2 |
| Table III: held-out W/D/L | E4/E5 | Mỗi game/biến thể: wins/draws/losses, win rate, score, số lỗi | Results/RQ3/RQ6 |
| Fig. 3: UCT variants | E4/E5 | Hai panel theo game, score rate của năm biến thể; ghi `c*`, `I*`, đối thủ và uncertainty | Results/RQ3 |
| Fig. 4: rollout tradeoff | E6/E8 | W/D/L hoặc score và ms/nước theo policy; tách game/ngân sách | Results/RQ4 |
| Table IV: root statistics | E11 | Bàn trước nước đi + bảng W/N/W÷N/UCT, đánh dấu nước chọn | Methods/Discussion |
| Table V: Xiangqi extension | E7/E8 | W/D/L, score, ms/nước, số nước/ván và lỗi | Results/RQ5 |
| Graph search efficiency | E9 đã có | Mean node visits và mean của median thời gian 3 lần trên cùng corpus; hai trục log; `search_efficiency.pdf`/PNG | Asset bổ sung, không chạy lại benchmark |
| Graph Xiangqi opening cost | E13 ngày 01/12 | 3 thế × 3 lần/model; mean median và khoảng min–max giữa thế, không phải CI hay W/D/L; `xiangqi_opening_cost.pdf`/PNG | Figure chính trong Results; biểu đồ E12 giữ bổ sung, bảng E12 vẫn trong paper |
| Graph Xiangqi vs AB | E7 đã hoàn tất | 0W/0D/50L từ góc nhìn MCTS và mean thinking hai bot; `xiangqi_vs_ab.pdf`/PNG | Graph bổ sung; kết quả và dòng số liệu nằm trong paper |

Có thể ghép các bảng/panel để vừa 6–8 trang, nhưng không bỏ thông tin cần trả lời RQ. Xuất đủ asset riêng để bổ sung GitHub; không nhét mọi bảng trung gian vào paper.

### Hình thức và ý nghĩa thống kê

- `win_rate = wins/G`, `draw_rate = draws/G`, `loss_rate = losses/G`, `score_rate = (wins+0.5*draws)/G`; nhân 100 khi ghi phần trăm. Không dùng nhãn chung “Score / Win Rate”.
- Với cùng một cohort và agent: `wins+draws+losses=G`; đổi bên phải map về cấu hình bot gốc đúng bằng `player_order` và side, không lấy kết quả X làm kết quả player cố định.
- Cohort phải chứa game/luật, agent params/budget, opponent params/budget và giai đoạn tuning/evaluation. Hai bot MCTS cùng trận có hai perspective nhưng không phải hai trận độc lập.
- Trong bảng reliability, báo tổng số ván thử và số thua kỹ thuật riêng. Bảng sức chơi chính lấy cohort hoàn tất sau xử lý lỗi; run lỗi vẫn có manifest, không xóa dấu vết.
- Win rate dùng Wilson 95% CI; score dùng bootstrap theo ván, resample riêng từng bên đi trước rồi gộp 25+25, 2.000 lần với RNG 4242. Ghi rõ CI chỉ mô tả biến thiên của mẫu thực nghiệm, không phải chứng minh thuật toán.
- Trên đồ thị tuning dùng trục iteration theo log hoặc tick đúng 100/1000/5000; không nối thêm điểm chưa đo hoặc tự làm đường trơn.
- Với TTT gặp solver, win rate có thể bằng 0 cho mọi cấu hình; giữ hình đúng số liệu, bổ sung loss/score để thể hiện chất lượng. Không đổi metric sau khi xem dữ liệu rồi gọi là win rate.
- PDF vector cho chart, PNG 300 DPI để xem nhanh; chuẩn bị kích thước khoảng một cột 3.5 inch hoặc hai cột 7.16 inch, chữ đọc được sau khi thu vào trang.
- Figure caption dưới hình, table caption trên bảng; giải thích viết tắt/ký hiệu. Không dùng ảnh chụp màn hình thay chart định lượng.
- Không coi node count MCTS và Minimax cùng đơn vị: MCTS đếm nút cây tạo ra, Minimax đếm lượt thăm search; thời gian còn phụ thuộc rollout và hiện thực.

### Những chỉnh sửa cần có trong công cụ xuất

- Mở rộng `scripts/plot_ieee.py` hiện có, không viết lại cả pipeline hoặc thêm dependency chỉ để vẽ vài biểu đồ.
- Tách hàm tổng hợp khỏi vẽ để kiểm tra bằng fixture nhỏ: thắng/hòa/thua, đổi bên, technical loss, hai game cùng tham số, hai policy/biến thể và đối thủ khác nhau.
- Phân loại bot bằng strategy/params/budget/perspective, không dò từ “Baseline” trong tên.
- Bảng LaTeX phải escape ký tự đặc biệt, xử lý ứng viên chưa thăm/điểm không hữu hạn khi xuất, không ghi `inf` như số UCT hữu hạn.
- Xuất aggregate CSV và source mapping trước khi vẽ; mỗi asset phải truy ngược được đến config, run, filter và mẫu số.
- E6 chỉ có một ngân sách mỗi game: dùng bar/table, không đặt tên là convergence curve hoặc giả tạo đường theo iteration.

## 8. Nội dung paper, lý thuyết và tài liệu tham khảo

Tên làm việc: **An Empirical Study of Minimax and Monte Carlo Tree Search in Board Games**. Chỉ chốt title/abstract sau khi có dữ liệu; không gắn từ “optimal”, “novel” hoặc “unbeatable” khi chưa đủ bằng chứng.

| Phần | Nội dung cần viết | Dự trù |
| --- | --- | --- |
| Abstract + keywords | Bài toán, phương pháp, kết quả chính có số, kết luận; ≤200 từ | 0.3 trang |
| I. Introduction | Bối cảnh, mục tiêu/RQ, đóng góp triển khai và thực nghiệm | 0.6 trang |
| II. Background and Problem Formulation | Game, state/action/terminal/reward; các công trình liên quan | 0.6 trang |
| III. Methods | Minimax/AB, lượng giá, MCTS, UCT/biến thể, rollout và chọn nước cuối | 1.2 trang |
| IV. Experimental Setup | Máy, luật, tuning/evaluation, baseline, seed, metrics và lỗi | 0.8 trang |
| V. Results | Bảng/hình trả lời RQ1–RQ6, số mẫu rõ | 2.0 trang |
| VI. Discussion and Limitations | Cơ chế, độ tin cậy, đánh đổi thời gian/sức chơi và giới hạn | 0.6 trang |
| VII. Conclusion + References | Kết luận theo số liệu và nguồn đã kiểm tra | 0.9 trang |

### Nội dung phương pháp phải khớp code

- Mô tả Minimax/negamax và Alpha-Beta; hàm lượng giá, thứ tự nước, radius/top-k ở Gomoku; giới hạn này khiến tìm kiếm không còn là giải đầy đủ game Gomoku.
- MCTS có bốn bước; reward 1/0.5/0 và góc nhìn player tại từng node; reward heuristic khi rollout bị cắt được ánh xạ từ [-1,1] sang [0,1].
- Định nghĩa `Q_i=W_i/N_i`, `N_p`, `c`; nhánh chưa thăm được ưu tiên; nước cuối chọn theo N lớn nhất, tie-break theo implementation.
- `standard = Q + c*sqrt(ln(Np)/Ni)`; `no_sqrt = Q + c*ln(Np)/Ni`; `no_log = Q + c*sqrt(1/Ni)` theo code hiện tại, không nhầm bỏ log thành thay ln(Np) bằng Np.
- `ucb1_tuned` hiện lấy variance proxy `Q(1-Q)`, chưa lưu second moment. Gọi rõ là hiện thực xấp xỉ, đặc biệt khi reward có hòa/giá trị liên tục; không khẳng định đúng bản UCB1-Tuned dùng phương sai mẫu.
- `progressive_bias = standard + bias_weight*prior/(Ni+1)`; ghi cách chuẩn hóa heuristic prior và `bias_weight=1`.
- Nguồn gốc căn/log: giải thích cận Hoeffding/UCB ở bandit reward bị chặn, rồi cách áp dụng trong UCT. Không bê nguyên bảo đảm regret bandit độc lập sang cây đối kháng hoặc nói `sqrt(2)` tối ưu cho mọi trò chơi.
- Heuristic rollout và static value là liên hệ với value estimation; repo chưa huấn luyện value network, chưa có AlphaZero/PUCT, RAVE hoặc neural MCTS.
- Xiangqi dùng quy tắc hòa/lặp và giới hạn halfmove trong implementation; không gọi là bộ luật thi đấu chính thức đầy đủ nếu chưa xác minh luật trường chiếu/đuổi quân.

### Nguồn để tạo `references.bib`

Ưu tiên đọc bài gốc và xác minh metadata/DOI; không tạo citation giả hoặc dẫn nguồn chưa đọc cho một định lý cụ thể.

1. [Auer, Cesa-Bianchi & Fischer (2002), Finite-time Analysis of the Multiarmed Bandit Problem](https://link.springer.com/article/10.1023/A:1013689704352): UCB, exploration và cơ sở lý thuyết.
2. [Kocsis & Szepesvári (2006), Bandit Based Monte-Carlo Planning](https://link.springer.com/chapter/10.1007/11871842_29): UCT.
3. [Browne et al. (2012), A Survey of Monte Carlo Tree Search Methods](https://repository.essex.ac.uk/4117/): bối cảnh, thuật ngữ và các phương án chọn nước cuối.
4. [Chaslot et al. (2008), Progressive Strategies for Monte-Carlo Tree Search](https://cris.maastrichtuniversity.nl/en/publications/progressive-strategies-for-monte-carlo-tree-search/): progressive bias.
5. Bổ sung nguồn gốc Minimax/Alpha-Beta và value network sau khi kiểm tra tài liệu gốc phù hợp với đoạn được viết; đây là việc cần làm trước bản thảo cuối, không tự điền thông tin chưa xác minh.

Nguồn IEEE định dạng: [IEEE Conference Template trên Overleaf](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn). Nội dung mẫu chỉ là hướng dẫn trình bày, phải xóa khỏi paper nộp.

## 9. Agent, skill và bộ LaTeX phải bàn giao

### Agent/skill dùng cho từng phần

| Vai trò | Agent/skill/công cụ | Trách nhiệm |
| --- | --- | --- |
| Điều phối và viết | Codex agent hiện tại | Đọc đề/code/log, viết tiếng Anh, tạo `.tex`/`.bib`, đối chiếu từng kết luận với dữ liệu |
| Sửa runner/exporter/config | `ponytail:ponytail` (full) | Thay đổi nhỏ nhất đủ dùng, tái sử dụng runner/plotting; test logic thống kê và seed |
| Kiểm tra định dạng PDF cuối | `pdf:pdf` | Đọc skill khi bắt đầu làm PDF, render từng trang ra PNG và kiểm tra hình/bảng/cột/citation |
| Biên dịch IEEE | IEEEtran + pdfLaTeX + BibTeX + latexmk | Tạo PDF từ nguồn LaTeX, giữ chuẩn conference |
| Chart khoa học | matplotlib hiện có | Xuất figure PDF vector/PNG, không dùng AI imagegen để sinh biểu đồ số liệu |

**Không có skill chuyên viết paper IEEE được cài riêng trong danh sách hiện tại.** Codex viết nguồn theo template; skill PDF phụ trách nghiệm thu hiển thị, không bảo đảm nội dung khoa học đúng chỉ nhờ dùng skill.

- Skill Ponytail: `C:/Users/ASUS/.codex/plugins/cache/ponytail/ponytail/5.3.3/skills/ponytail/SKILL.md`.
- Skill PDF: `C:/Users/ASUS/.codex/plugins/cache/openai-primary-runtime/pdf/26.1123.11515/skills/pdf/SKILL.md`.
- Đường dẫn skill phụ thuộc máy và phiên bản; khi làm trên máy khác tìm theo tên trong catalog thay vì chép cứng đường dẫn này.
- Không cần skill `documents:documents` để xuất `.tex`; chỉ dùng nếu sau này yêu cầu thêm Word/Google Docs. Không cần tạo skill mới cho một paper.
- Không cần nhiều agent để hoàn thành. Nếu người dùng yêu cầu chạy agent song song sau này, tách vai trò phân tích số liệu/viết/kiểm tra; chỉ một agent sửa bản thảo chính ở mỗi thời điểm.
- Với công cụ PDF còn thiếu, kiểm tra bundled workspace dependencies trước; môi trường `.venv` hiện chưa có `pypdf`/`pdfplumber`, nhưng đã có Poppler nên có thể render và kiểm tra bằng `pdfinfo`/`pdftotext` sẵn có nếu được xác nhận lúc dùng.
- **PDF paper phải được biên dịch từ LaTeX**, không thay bằng PDF vẽ lại bằng ReportLab. Áp dụng skill PDF ở bước kiểm tra và render.

### Cấu trúc nguồn và dữ liệu

```text
paper/
  main.tex
  references.bib
  README.md                    # compiler, phiên bản, lệnh build, nguồn dữ liệu
  sections/
    introduction.tex
    background.tex
    methods.tex
    setup.tex
    results.tex
    discussion.tex
    conclusion.tex
  figures/                     # PDF vector và PNG preview được chọn
  tables/                      # LaTeX bảng theo asset
  data/
    manifest.json              # experiment -> run/config/commit/asset
    selected_params.json
    aggregates.csv
    search_cost.csv
  IEEEtran.cls                 # chỉ bundle bản chính thức nếu cần để tự chứa
  IEEEtran.bst                 # bản chính thức nếu không dựa vào TeX distribution
configs/paper/                 # JSON tái lập cho E1–E8
runs/paper/                    # log gốc; đang thuộc đường dẫn bị Git ignore
tmp/pdfs/paper/                # ảnh render/layout QA, không phải dữ liệu thí nghiệm
paper/main.pdf                 # PDF đã build/render QA, giữ cạnh main.tex
output/paper-source.zip        # nguồn Overleaf có thể biên dịch
output/paper-data.zip          # log/config/metadata chính thức nếu dung lượng lớn
```

`runs/` hiện bị `.gitignore` bỏ qua. Commit config, aggregate, manifest và asset đã chọn; đóng gói log chính thức trong data archive hoặc GitHub Release phù hợp dung lượng. Không hứa repo đã chứa raw data khi mới chỉ có tên thư mục trong manifest.

### Cấu hình LaTeX mặc định

- Class `IEEEtran`, option `conference`; giữ khổ giấy mặc định của template được chọn, không chỉnh margin/cột/font bằng `geometry`, `fullpage`, `setspace` hay lệnh thu nhỏ toàn bộ tài liệu.
- Ngôn ngữ tiếng Anh; compiler **pdfLaTeX**, bibliography **BibTeX** với style **IEEEtran**. Khi upload Overleaf chọn `main.tex` là main document và pdfLaTeX là compiler.
- Dùng `cite`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `algorithmic`, `url` và font encoding T1. Không thêm package không dùng hoặc gói `caption` thay đổi style IEEE.
- Không đưa thông tin funding giả, author giả hoặc affiliation suy đoán. Chốt tên tác giả, thứ tự, đơn vị và email trước bản nộp; bản draft được đánh dấu chỗ thiếu, bản cuối không còn placeholder.
- Dùng label/ref/cite tự động, caption rõ, bảng không kẻ dọc. Chỉ dùng `table*`/`figure*` khi cần hai cột.
- Không dùng `\vspace` âm hoặc font siêu nhỏ để ép đủ số trang. Rút nội dung hoặc chuyển chi tiết sang dữ liệu bổ sung.

Khung `main.tex` để agent triển khai (các section phải được tạo thật trước khi build):

```latex
\documentclass[conference]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage{cite}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{algorithmic}
\usepackage{url}
\graphicspath{{figures/}}

\begin{document}
\title{An Empirical Study of Minimax and Monte Carlo Tree Search in Board Games}
% Draft only: replace the author block with confirmed information before submission.
\author{\IEEEauthorblockN{AUTHOR TO BE CONFIRMED}
\IEEEauthorblockA{AFFILIATION TO BE CONFIRMED}}
\maketitle

\begin{abstract}
% Write <=200 words after results are verified. No invented numerical results.
\end{abstract}
\begin{IEEEkeywords}
Monte Carlo tree search, UCT, minimax, alpha-beta pruning, board games
\end{IEEEkeywords}

\input{sections/introduction}
\input{sections/background}
\input{sections/methods}
\input{sections/setup}
\input{sections/results}
\input{sections/discussion}
\input{sections/conclusion}
\bibliographystyle{IEEEtran}
\bibliography{references}
\end{document}
```

Mỗi file section bắt đầu bằng `\section{...}` phù hợp. `results.tex` dùng `\input{tables/...}` và `\includegraphics[width=\columnwidth]{...}` với asset thật; không tạo số liệu placeholder trông như kết quả hoàn tất.

### Biên dịch, render và bàn giao

Chạy trong thư mục `paper/` sau khi có nội dung đầy đủ:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex
pdfinfo main.pdf

# Thư mục đích QA phải được tạo trước; prefix tương đối tính từ paper/.
pdftoppm -r 120 -png main.pdf ../tmp/pdfs/paper/page
```

Nếu latexmk không dùng được nhưng TeX/BibTeX sẵn có, build đúng thứ tự:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

- Kiểm tra `IEEEtran.cls`/`.bst` và package thực sự resolve, không coi việc có `pdflatex.exe` là đã biên dịch thành công.
- Đọc log: không undefined citation/reference, missing file/font, lỗi fatal hoặc overfull làm tràn cột. Xử lý warning layout có ảnh hưởng, không chỉ nhìn exit code.
- Render và xem **mọi trang**: hai cột, chữ/công thức, caption, bảng không tràn, hình đọc được, thứ tự float, trang cuối và references. Sau thay đổi layout quan trọng phải render lại.
- Kiểm tra abstract ≤200 từ, dung lượng mục tiêu 6–8 trang, tất cả số trong abstract/conclusion khớp aggregate.
- Giữ PDF đã QA tại `paper/main.pdf`; zip nguồn `output/paper-source.zip` gồm main/bib/figures/tables/README, giữ đường dẫn tương đối. Bản hiện tại viết chung trong main.tex, không cần thư mục sections.
- Test source zip bằng giải nén vào thư mục tạm và build sạch. Overleaf upload là phương án sử dụng nguồn, không tự đăng nhập hoặc publish thay người dùng.
- Chỉ gọi deliverable hoàn tất khi có PDF build được, nguồn tái lập và dữ liệu thực tế. Nếu thiếu công cụ hoặc số liệu, báo rõ phần chưa nghiệm thu.

## 10. Thời gian máy và thứ tự ưu tiên

### Số đo tạm ngày 30/11, trước bộ hiệu chuẩn E13

| Phép đo | Thời gian quan sát |
| --- | ---: |
| Minimax thuần 3×3, depth 9, nước đầu | 10.406 giây |
| Alpha-Beta cùng trạng thái/depth | 0.121 giây |
| MCTS random 3×3, 1.000 iteration, nước đầu | 0.081 giây |
| MCTS random Gomoku, 100 iteration, hai vị trí mẫu | 0.041–0.056 giây |
| MCTS heuristic Gomoku, 100 iteration, hai vị trí mẫu | 3.855–4.476 giây |
| MCTS heuristic Gomoku, 500 iteration, nước đầu | 15.454 giây |
| MCTS random Xiangqi, 10 iteration, hai vị trí mẫu | 0.153–0.176 giây |
| MCTS heuristic Xiangqi, 10 iteration, hai vị trí mẫu | 4.114–4.995 giây |

Đây là phép đo ngắn bằng lệnh tạm, không có corpus/benchmark archive chính thức. Đo lại và lưu log nếu muốn đưa con số vào paper. Không suy ra tốc độ toàn ván chỉ từ nước mở đầu, không so các lần đo này như kết quả có kiểm soát.

- Kế hoạch cũ 3.050 ván dùng sweep Gomoku heuristic có thể kéo dài nhiều ngày; ước lượng “vài đêm” không có đủ cơ sở.
- Thiết kế 30/11 chuyển E3/E5 sang random và giữ ba mức iteration. Phần Xiangqi 30/60 đã được thay bằng 64/8 ngày 01/12 sau hiệu chuẩn chi phí và số nước gốc. Không áp dự báo 3–10 ngày cũ; dùng E13 và pilot toàn ván đã lưu để lập ETA.
- Chưa có runtime đầy đủ cho 2.000 ván mới. Chạy pilot rồi lập ETA cho từng E1–E8; E6–E8 vẫn là các nhóm có nguy cơ chiếm nhiều thời gian nhất.
- Chỉ chạy một nhóm nặng tại một thời điểm, không mở nhiều CLI cùng `--jobs 4` rồi giả định vẫn là bốn worker tổng.
- Nếu tối ưu rollout để chạy nhanh hơn, phải giữ semantics và có test tương đương. Nếu đổi policy/heuristic thì khóa commit mới và chạy lại mọi cohort liên quan.

### Lịch thực hiện dự kiến

| Thời điểm | Việc phải hoàn thành |
| --- | --- |
| 30/11–01/12 | P0, config paper, sửa thống kê, pilot, khóa phương pháp; dựng bộ LaTeX và bibliography |
| 02–04/12 | E1/E2/E3; khóa tham số ngay khi từng game đủ mẫu; khởi chạy E4/E5 theo dependency |
| 04–06/12 | E6/E7/E8, E9/E10/E11; giữ thời gian xử lý lỗi và đợt chạy lại |
| 06–07/12 | Khóa dữ liệu, xuất đủ chart/table, viết Results/Discussion |
| 08/12 | Hoàn thiện tiếng Anh, abstract/conclusion và source mapping |
| 09/12 | Build/render mọi trang, build source zip sạch, kiểm tra demo, tập vấn đáp |
| 10/12 | Dự phòng và nộp theo thông báo lớp |

Nếu ETA pilot không phù hợp lịch: báo lại số giờ dự kiến và phần bị ảnh hưởng trước khi cam kết chạy dài; không tự hạ dưới 50 ván/cấu hình hay âm thầm bỏ cờ tướng/bonus. Ưu tiên hoàn tất phần bắt buộc, nhưng phải ghi rõ bonus nào chưa có dữ liệu nếu không hoàn thành.

## 11. Tiêu chí nghiệm thu và việc cần giao cho lượt triển khai

### Kỹ thuật và dữ liệu

- [x] Config E1–E8, E5-S và E12 đã validate, pilot/main đã hoàn tất. Mục tiêu 2.000 ván gốc đạt theo điều chỉnh Xiangqi64/8; tổng chính2.450 ván gồm450 ván bổ sung.
- [x] Mọi cohort đã hoàn tất đều đủ 50 ván, 25 mỗi bên; pilot/tuning/evaluation tách riêng.
- [x] Khóa tham số theo rule trước E4/E5; lưu `selected_params.json` và config đã resolve.
- [x] Các nhóm hoàn tất có config/metadata/raw gzip/checksum và W/D/L phát lại kiểm chứng; có `environment.json`.
- [x] 5 test tổng hợp/tie-break/timeout đạt khi được phép dừng cây process; renderer kiểm tra CI mẫu toàn hòa, build LaTeX xác nhận bảng xuất được. Không ghi vào fixture/log thật.
- [x] E9 mọi root candidate value khớp; E10 có certificate và phạm vi policy cụ thể; E11 tái dựng bàn/visit conservation từ E4.
- [ ] Bộ test liên quan đạt; hai test web trước đây bị chặn phải được chạy lại ở môi trường cho phép và demo được kiểm tra thực tế.

### Paper và bàn giao

- [x] Bảng/hình đủ tuning3×3/Gomoku, biến thể, rollout cả ba game, fixed-opponent gồm Xiangqi, matched cost và root snapshot. Không còn Xiangqi Deferred; manifest ánh xạ đủ13 dataset về log.
- [x] Mỗi RQ có kết quả hoặc giới hạn nêu rõ; xem kết luận mục 0. Không suy luận điểm bonus.
- [x] Mô tả variance proxy, finite-budget MCTS, top-k Gomoku, cutoff và luật Xiangqi hiện thực; tách chẩn đoán expansion-only khỏi đánh giá công thức UCT.
- [ ] Nguồn tham khảo thật, đã kiểm tra; tác giả/affiliation/email được xác nhận trước bản cuối.
- [x] `paper/main.tex` dùng IEEEtran conference/BibTeX IEEEtran; PDF8 trang, abstract193 từ, đã render xem đủ8 trang và cân cột trang cuối. Không lỗi fatal/overfull/undefined citation/reference; một underfull hbox và một underfull vbox đã xem hình, không ảnh hưởng hiển thị. Không còn kết quả pending/Deferred trong paper. `paper/data/validation.json` ghi kiểm tra cuối.
- [x] `output/paper-source.zip` đã giải nén/build sạch đủ8 trang; render cả8 trang khớp bản đã xem. `output/paper-data.zip` lưu config, log, summary, certificate và script phân tích; hướng dẫn tái lập tại `paper/README.md` và `paper/data/experiments/README.md`. Cần commit/push thay đổi trước khi nộp GitHub; chưa tự publish.
- [ ] Demo 3×3 có phiên bản offline replay dự phòng, thể hiện thuật toán và W/N/W÷N để phục vụ vấn đáp.

**Khi tiếp tục: toàn bộ thí nghiệm trong kế hoạch đã đủ graph; không chạy lại nhóm hoàn tất. Dùng manifest/archive để chỉnh paper, xác nhận thông tin tác giả và nghiệm thu demo web/offline trước nộp. Chỉ mở thí nghiệm mới khi có câu hỏi nghiên cứu và ngân sách mới.**

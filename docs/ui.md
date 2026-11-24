# Match replay UI

Viewer dùng HTML/CSS/JavaScript thuần, nhúng cùng dữ liệu simulation vào một file HTML. Thư mục `third_party` đã được xóa. Renderer nằm trong `src/reporting/assets/`.

## Bố cục

- Bên trái là thanh chọn game/match, trạng thái replay và bàn cờ.
- Bên phải gồm Match Controls & Playback, Players & AI Metrics và Move History.
- Nền `#111318`, panel `#1d2027`, điểm nhấn `#f2bf6b`, bàn `#e8d9b9`/`#bda680`.
- Nhãn, tọa độ và lịch sử dùng tiếng Anh. Chữ Hán chỉ xuất hiện trên quân cờ tướng.
- Khi màn hình hẹp, các panel xếp dưới bàn. Bàn 3×3 và Gomoku giữ ô vuông và quân tròn.

## Ba loại bàn

3×3 và Gomoku đọc replay từ log simulation. Giá trị 1 là Black, -1 là White, 0 là trống. Tọa độ hàng tăng từ trên xuống. Ô nước cuối có viền vàng, chuỗi thắng được đánh dấu.

Xiangqi hiện là UI preview theo phạm vi đã chọn. Bàn có 9 cột, 10 hàng giao điểm, cung, sông ghi River và 32 quân ở vị trí khai cuộc, Black phía trên và Red phía dưới. Chưa có luật, engine hoặc ván đấu cờ tướng. Viewer thông báo trạng thái preview và vô hiệu hóa playback. Bot, số liệu và lịch sử hiện trạng thái chờ.

Chọn game chưa có log trong báo cáo sẽ hiển thị bàn trống và thông báo No saved matches.

## Playback và số liệu

Resume/Play chạy các nước đã lưu, Pause dừng tại vị trí hiện tại, Step tiến một nước, Stop dừng và về đầu. Jump to end tới cuối replay. Timeline, tốc độ, chọn nước trong lịch sử và phím mũi tên đều hoạt động offline. Trạng thái hiển thị lượt đi hoặc kết quả từ log.

Mỗi thẻ bot hiển thị số liệu lượt gần nhất đã xem của bot đó. Bảng ứng viên theo nước đang chọn: MCTS có W, N và W/N; Minimax có score. Số liệu chưa có được hiển thị bằng dấu gạch hoặc thông báo trống.

Export HTML tải một bản HTML tự chứa, mở lại được offline với đủ dữ liệu các game và cùng viewer. Các lần export từ CLI mới dùng renderer hiện tại. Có thể xuất lại log cũ bằng `export_report`.

## Kiểm tra

`tests/viewer-layout.cjs` kiểm tra ba bàn ở các chiều rộng 1440, 900, 768, 390 và 320 pixel, playback, metrics, export/mở lại HTML, báo cáo rỗng, ngôn ngữ và request mạng khi offline. Script lưu ảnh desktop và mobile cạnh file report. Cần Node, Chrome và module Playwright cho kiểm thử trình duyệt. Chạy simulation và mở HTML dùng Python và trình duyệt.

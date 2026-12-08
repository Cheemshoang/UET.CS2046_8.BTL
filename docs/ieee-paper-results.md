# Kết quả dùng trong paper

Paper so sánh Alpha-Beta, MCTS và PVS + NNUE trên Tic-tac-toe, Gomoku và cờ tướng. Các cohort có 50 ván, đổi bên 25/25. So sánh dùng ngân sách depth/iteration được công bố; chưa có đối chiếu cùng thời gian.

Dữ liệu chính gồm 2.400 ván khảo sát cây heuristic và 100 ván cờ tướng dùng Pure NNUE, tách khỏi 2.450 ván baseline cũ. Các file nguồn và cách tái lập nằm trong `paper/README.md`.

| Cặp cờ tướng | Thắng–hòa–thua của NNUE | ms/nước NNUE/đối thủ |
| --- | --- | --- |
| Pure NNUE depth 4 – Alpha-Beta depth 3 | 50–0–0 | 138/1102 |
| Pure NNUE depth 4 – MCTS 64 iterations | 50–0–0 | 140/704 |

Cả 100 replay hợp lệ, không có lỗi kỹ thuật. NNUE dùng checkpoint 8,5 giờ và lượng giá logit thuần; lượng giá cũ của hai game còn lại là hybrid. Không suy rộng kết quả thành bảo đảm luôn thắng.

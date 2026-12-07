# Sổ tay Ôn tập & Bảo vệ Vấn đáp (10–15 Phút)

Tài liệu này tổng hợp ngắn gọn **7 chủ đề cốt lõi** nối liền từ yêu cầu bắt buộc của đề bài lên **2 Đế chế AI Cờ SOTA**, kèm vị trí dòng/hàm tương ứng trong mã nguồn và đáp án chuẩn cho các câu hỏi xoáy của giảng viên.

---

## Tổng quan Kiến trúc Thống nhất trong 2 Engine

Dự án giữ đúng 2 class giao tiếp thống nhất (`MinimaxAgent` và `MCTSAgent`) nhưng mở rộng từ cơ bản lên SOTA:

1. **`MinimaxAgent`** (`src/strategies/minimax.py` + `cpp/engine.cpp`):
   - *Cơ bản:* `alpha_beta=False` (Minimax thuần) $\rightarrow$ `alpha_beta=True` (Alpha-Beta + Heuristic).
   - *SOTA Đế chế CPU (`pvs=True, quiescence=True, eval_mode="nnue"`):* **PVS + Killer Moves + Quiescence Search + mạng thưa `NNUE` (`HalfKA` / `Line-Pattern` + `SCReLU`)** chạy trên lõi C++17 (`src/neural/cpp_engine.dll`, ~13–18 ms/nước ở `depth=4`).
2. **`MCTSAgent`** (`src/strategies/mcts.py` + `src/neural/resnet.py`):
   - *Cơ bản:* 5 biến thể UCT (`standard`, `no_sqrt`, `no_log`, `ucb1_tuned`, `progressive_bias`) $\times$ 2 chính sách rollout (`random`, `heuristic`).
   - *SOTA Đế chế GPU (`uct_variant="gumbel"`, `rollout_policy="resnet"`):* **Gumbel + Sequential Halving tại gốc + PUCT tại nút trong + mạng `Dual-Head AlphaZero ResNet`** chạy theo batch `FP32` trên GPU.

---

## 7 Chủ đề Cốt lõi & Câu hỏi Hỏi Code

### 1. Principal Variation Search (PVS / Null-Window) & Killer Moves
- **Vị trí code:** `MinimaxAgent.select_move` trong `src/strategies/minimax.py` và `SearchCtx::search` trong `cpp/engine.cpp`.
- **Bản chất:** Sau khi đưa nước từ bảng băm Zobrist (`tt_move`) và 2 nước vừa gây cắt tỉa ở cùng độ sâu (`killers[ply]`) lên đầu, nước đầu tiên (`idx == 0`) gần như luôn là biến chính tốt nhất với điểm $\alpha$. Các nước tiếp theo (`idx >= 1`) chỉ cần kiểm tra bằng **cửa sổ rỗng** $(-\alpha-1, -\alpha)$ để chứng minh nhanh chúng $\le \alpha$; chỉ khi nào `alpha < val < beta` mới phải tìm lại bằng $(-\beta, -\alpha)$.
- **Hỏi xoáy:** *Tại sao ở `depth = 2` của chế độ Alpha-Beta cơ bản (`pvs=False`) thì `cutoffs = 0`?*
  - **Đáp:** Ở chế độ cơ bản (`pvs=False`), nút gốc mở cửa sổ `(-inf, +inf)` cho mọi ứng viên để bảng UI hiển thị điểm thật chính xác của tất cả các nước, nên cắt tỉa chỉ diễn ra từ tầng 2 (`depth >= 3`). Khi bật `pvs=True`, ngay tại gốc đã thu hẹp `root_alpha` nên cắt tỉa ngay từ tầng 1.

### 2. Hiệu ứng Đường chân trời (*Horizon Effect*) & Quiescence Search
- **Vị trí code:** Hàm `quiesce` trong `src/strategies/minimax.py` và `SearchCtx::quiesce` trong `cpp/engine.cpp`.
- **Bản chất:** Nếu dừng cứng tại `remaining == 0` ngay sau khi Xe ăn Tốt (`+100`), máy sẽ không thấy nước kế tiếp Pháo đối phương ăn lại Xe (`-900`). Tại `remaining == 0`, `quiesce` tính điểm đứng yên `stand_pat` làm cận dưới $\alpha$, sau đó chỉ duyệt tiếp các nước **ăn quân không lỗ** (trên Cờ tướng) hoặc **chặn đòn Tứ bắt buộc** (trên Gomoku) tối đa 4 bước cho đến khi thế cờ "yên tĩnh".

### 3. Mạng `NNUE` & Thanh ghi Tích lũy Đôi (*Dual-Perspective Accumulator*)
- **Vị trí code:** `src/neural/nnue.py`, `src/neural/nnue_torch.py`, và `eval_nnue_board` trong `cpp/engine.cpp`.
- **Bản chất toán học:** Tầng đầu của NNUE là phép nhân ma trận $W_1 x + b_1$ với vector nhị phân cực thưa $x$ (chỉ các vị trí có quân trên bàn mới bằng `1`). Nhờ tính chất phân phối $W_1(x - e_{\text{đi}} + e_{\text{đến}}) = W_1 x - W_{1,:,\text{đi}} + W_{1,:,\text{đến}}$, ta chỉ cộng những cột tương ứng với quân trên bàn thay vì nhân toàn bộ ma trận `0`.
- **Dual-Perspective `[Acc_Ta, Acc_Địch]`:** Giữ 2 vector song song theo góc nhìn của bên sắp đi và đối phương; khi đổi lượt chỉ cần đảo thứ tự ghép nối 2 nửa mà không mất tính đối xứng tiên thủ (*tempo*).

### 4. Đặc trưng `HalfKA` (Cờ tướng), `Line-Pattern` (Gomoku) & `SCReLU`
- **Vị trí code:** `extract_features` trong `src/neural/nnue.py`.
- **`HalfKA` (`9 × 14 × 90 = 11.340` chiều):** Nhân chỉ số quân cờ với ô đứng của Tướng trong 9 ô Cửu cung. Dù tổng số chiều lên tới `11.340`, trên bàn luôn chỉ có $\le 32$ quân nên số phép cộng vẫn không đổi ($O(1)$), nhưng mạng nắm trực tiếp thế công sát cung Tướng.
- **Mẫu hình đường thẳng tam phân (`Line-Pattern Tuple`):** Quét các cửa sổ 5 ô theo 4 hướng trên bàn Gomoku với mã cơ số 3 (`Trống=0, Ta=1, Địch=2`), giúp tầng 1 nhận diện tức thì Tam/Tứ.
- **`SCReLU`:** $\text{SCReLU}(x) = \min(1, \max(0, x))^2$ — thêm đúng 1 phép bình phương để tạo tương tác phi tuyến bậc hai.

### 5. Cơ sở Toán học UCT & Lý do chọn $\arg\max N_i$ thay vì $\arg\max (W_i / N_i)$
- **Vị trí code:** `uct_score` và `MCTSAgent.select_move` trong `src/strategies/mcts.py`; kiểm chứng bất bại 3×3 trong `src/analysis/verify_ttt.py`.
- **Vì sao UCT có $\sqrt{\ln N / N_i}$?** Xuất phát từ bất đẳng thức tập trung **Chernoff–Hoeffding** cho biến ngẫu nhiên bị chặn trong $[0, 1]$: $\mathbb{P}(\bar{X}_i - \mu_i \ge \varepsilon) \le e^{-2 N_i \varepsilon^2}$. Đặt xác suất sai số giảm theo $N^{-4}$ rút ra bán kính khoảng tin cậy $\varepsilon \propto \sqrt{\ln N / N_i}$ (thuật toán UCB1 cho bài toán *Multi-Armed Bandit*).
- **Vì sao chọn nước cuối theo $N_i$ lớn nhất (*Robust Child*) thay vì $W_i/N_i$ lớn nhất (*Max Child*)?**
  - Nhánh ít lượt thăm (ví dụ mới mở rộng $N_i = 1, W_i = 1 \Rightarrow W_i/N_i = 100\%$) có phương sai ước lượng rất lớn ($\propto 1/\sqrt{N_i}$), dễ ăn may.
  - Nhánh có $N_i$ lớn nhất đã vượt qua kiểm chứng liên tục của công thức UCT qua hàng trăm vòng lặp (khi $N \to \infty$, nhánh tối ưu có $N_{i^*} = \Omega(N)$ còn nhánh kém chỉ tăng cỡ $O(\ln N)$).

### 6. Từ UCT sang PUCT & Gumbel Sequential Halving
- **Vị trí code:** `_select_move_gumbel_or_puct` trong `src/strategies/mcts.py`.
- **PUCT vs. UCT:** $\text{PUCT} = Q(s,a) + c \cdot P_\theta(s,a)\frac{\sqrt{N(s)}}{1 + N(s,a)}$ nhân xác suất gợi ý $P_\theta(s,a)$ từ Policy Head và cộng `1` ở mẫu số, tránh phải đi thử mù quáng toàn bộ 225 ô như UCT.
- **Gumbel + Sequential Halving:** UCT tối ưu *Cumulative Regret* (tổng thưởng trong lúc thử), còn chọn nước cờ cần tối ưu *Simple Regret* (nước đi cuối cùng tốt nhất). Sequential Halving lọc top-$m$ ứng viên nhờ nhiễu Gumbel $g(a) = -\ln(-\ln U_a)$ rồi chia $\lceil \log_2 m \rceil$ vòng, hết mỗi vòng loại nửa dưới yếu hơn để dồn ngân sách vào các nhánh mạnh nhất (cực hiệu quả khi chỉ chạy 32–64 vòng lặp).

### 7. Dual-Head AlphaZero ResNet & League Self-Play RL
- **Vị trí code:** `src/neural/resnet.py` và `scripts/train_league_rl.py`.
- **Mạng 2 đầu ra $(\mathbf{p}, v) = f_\theta(s)$:** Thân mạng gồm các khối `ResidualBlock` ($x + F(x)$) giữ nguyên kích thước mặt bàn cờ 2D; **Policy Head** dẫn đường cho PUCT/Gumbel, **Value Head** ($\tanh \in [-1, 1]$) thay thế hoàn toàn bước Rollout ngẫu nhiên (đáp án hoàn chỉnh cho Câu 5 đề bài!).
- **Hàm mất mát kép:** $\mathcal{L} = (y_t - v_\theta(s))^2 - \boldsymbol{\pi}_{\text{target}}^\top \log \mathbf{p}_\theta(s)$.
- **League Self-Play RL:** Kết hợp tự đấu (`GumbelResNet vs GumbelResNet`), đấu chéo hai đế chế (`C++ PVS+NNUE vs GumbelResNet`) và đấu với các thế hệ cũ (*Hall-of-Fame*) trên **Replay Buffer** có nhân bản đối xứng bàn cờ ($\times 8$ cho Gomoku/3×3, $\times 2$ cho Cờ tướng) để tránh học vẹt vòng tròn (*Strategy Collapse*).

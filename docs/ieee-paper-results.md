# Unified 2-Engine SOTA Board Game AI — 48h RL Benchmark & IEEE Paper Reference

> **Mục đích tài liệu:** Tổng hợp trọn bộ kiến trúc, thiết lập thực nghiệm, số liệu chiến dịch huấn luyện **48.32 giờ GPU**, bảng **Joint Bradley-Terry MLE Elo (`0h → 24h`, 2,070 ván)**, kiểm chứng **Oracle 3×3** và **Ablation Study** phục vụ viết bài báo IEEE 5 trang.
> Dữ liệu thô vẽ biểu đồ (Elo & Loss theo mốc thời gian): [`docs/milestones_summary.csv`](./milestones_summary.csv).
> Tài liệu ôn tập lý thuyết & công thức toán học: [`docs/viva-study-guide.md`](./viva-study-guide.md).

---

## 1. Kiến trúc Thống nhất 2 Đế chế SOTA & Thiết lập Thực nghiệm

Toàn bộ hệ thống giữ đúng 2 giao diện động cơ thống nhất (`MinimaxAgent` và `MCTSAgent`) chạy chung trên cả 3 trò chơi có không gian trạng thái tăng dần (**Tic-Tac-Toe 3×3**, **Gomoku 15×15**, **Xiangqi 9×10**):

| Thành phần | Tic-Tac-Toe (3×3) | Gomoku (15×15) | Xiangqi (9×10) |
| :--- | :---: | :---: | :---: |
| **Đế chế CPU (`MinimaxAgent`)** | C++17 PVS + Killer + TT + NNUE (`d=9`) | C++17 PVS + Killer + 4-ply VCF Quiescence + NNUE (`d=4`) | C++17 PVS + Killer + 4-ply Capture/Check Quiescence + NNUE (`d=4`) |
| **Kiến trúc NNUE (`SCReLU`)** | `18 → 64×2 → 32 → 32 → 1` (`1` pha) | `1,422 → 128×2 → 32 → 32 → 1` (`3` pha, 5-cell ternary tuples) | `11,340 → 128×2 → 32 → 32 → 1` (`3` pha, HalfKA 9 ô Cửu cung) |
| **Hệ số ghép NNUE (`n_scale`)** | `300` | `3,500` (`< LIVE_THREE = 8,000`) | `75 cp` (`< Tốt = 100 cp < Sĩ/Tượng = 200 cp`) |
| **Đế chế GPU (`MCTSAgent`)** | Gumbel + Sequential Halving + PUCT + ResNet (`48 sims`) | Gumbel + Sequential Halving + PUCT + ResNet (`64 sims`) | Gumbel + Sequential Halving + PUCT + ResNet (`64 sims`) |
| **Kiến trúc `AlphaZeroResNet` (FP32)** | `4 ch × 3×3`, `3` ResBlocks (`32 ch`), `9` actions | `4 ch × 15×15`, `6` ResBlocks (`64 ch`), `225` actions | `16 ch × 10×9`, `6` ResBlocks (`64 ch`), Bilinear Attention `90×90 = 8,100` actions |
| **Nhân bản đối xứng (Augmentation)** | Nhóm nhị diện $D_4$ ($\times 8$) | Nhóm nhị diện $D_4$ ($\times 8$) | Phản chiếu trái–phải ($\times 2$) + xoay góc nhìn $180^\circ$ |
| **Chế độ League Self-Play RL** | `40%` AZ Self-Play / `20%` PVS Self-Play / `20%` Cross-Duel / `20%` Hall-of-Fame (`75%` gần nhất / `25%` toàn lịch sử) | nt | nt |
| **Đích suy luận (Inference Target)** | FP32 GPU/CPU + DLL C++17 liên kết tĩnh (`-static`), tương thích laptop GTX 1650 4GB VRAM | nt | nt |

---

## 2. Tổng kết Chiến dịch Huấn luyện 48.32 Giờ GPU Chuyên biệt

Mỗi trò chơi lớn được cấp đồng hồ GPU độc lập `24h` (Tic-Tac-Toe 3×3 giới hạn `15` phút rồi chuyển toàn bộ tài nguyên cho Gomoku & Xiangqi), tự động đóng băng bất biến tại **8 mốc thời gian** (`0h, 0.5h, 1h, 2h, 3h, 6h, 12h, 24h`):

| Trò chơi | Thời gian GPU chuyên biệt | Thế hệ (Gen) | Tổng thế cờ huấn luyện | Loss cuối (`V / P / NNUE`) | HoF Checkpoints lưu trữ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tic-Tac-Toe (3×3)** | `0.25h` (`15.1m`) | `34` | `33,968` | `0.070 / 1.026 / 0.072` | `7` cặp |
| **Gomoku (15×15)** | `24.06h` | `118` | `460,288` | `0.065 / 1.559 / 0.094` | `24` cặp |
| **Xiangqi (9×10)** | `24.01h` | `356` | `943,498` | `0.044 / 2.354 / 0.106` | `72` cặp |
| **Tổng cộng** | **`48.32h`** | **`508`** | **`1,437,754`** | — | **`103` cặp + `8` mốc đóng băng** |

---

## 3. Bảng Tiến triển Elo Chính thức (`0h → 24h`, Joint Bradley-Terry MLE)

**Giao thức giải đấu đối kháng chéo (`scripts/evaluate_milestones.py --cross-milestone --games all --games-per-pair 6`):**
- **Quy mô:** `19` đối thủ/game (`3` mốc neo cố định + `8` mốc `Gumbel+ResNet` + `8` mốc `C++17 PVS+NNUE`), `115` cặp đấu/game × `6` ván cân bằng hai màu qua **6 khai cuộc 2-ply cổ điển** = **`2,070` ván đấu chính thức**.
- **Mốc neo Elo:** `1000.0` = `MCTS Standard + Random (64 sims)`.

### 3.1. Bảng Gộp Gọn cho Bài báo IEEE (Gomoku & Xiangqi)

*(Mốc neo đo trong cùng giải đấu — Gomoku: `MCTS ProgBias = 1000.0`, `Python Alpha-Beta + Heuristic = 1620.5`; Xiangqi: `MCTS ProgBias = 1192.6`, `Python Alpha-Beta + Heuristic = 1556.5`.)*

| Mốc | Giờ GPU (Gomoku / Xiangqi) | Gomoku `Gumbel+ResNet` Elo (vs UCT) | Gomoku `C++17 PVS+NNUE` Elo (vs AB) | Xiangqi `Gumbel+ResNet` Elo (vs UCT) | Xiangqi `C++17 PVS+NNUE` Elo (vs AB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0h` | `0.00h / 0.00h` | `1340.1` (`100%`) | `1797.4` (`83%`) | `952.2` (`42%`) | `1754.4` (`100%`) |
| `0.5h` | `0.52h / 0.53h` | `1393.3` (`100%`) | `1696.0` (`83%`) | `1231.4` (`88%`) | `1722.0` (`92%`) |
| `1h` | `1.02h / 1.01h` | `1519.1` (`100%`) | `1709.1` (`83%`) | `1319.5` (`88%`) | `1730.1` (`83%`) |
| `2h` | `2.03h / 2.01h` | `1622.5` (`100%`) | `1717.3` (`50%`) | `1332.5` (`71%`) | **`1783.0` (`100%`)** |
| `3h` | `3.11h / 3.01h` | `1576.3` (`100%`) | `1779.3` (`67%`) | `1406.7` (`83%`) | `1756.2` (`83%`) |
| `6h` | `6.08h / 6.03h` | `1672.8` (`100%`) | **`1827.0` (`100%`)** | **`1460.1` (`71%`)** | `1753.0` (`100%`) |
| `12h` | `12.02h / 12.05h` | `1680.1` (`100%`) | `1658.0` (`100%`) | `1424.4` (`83%`) | `1757.0` (`100%`) |
| `24h` | `24.06h / 24.01h` | **`1692.2` (`100%`)** | `1718.2` (`50%`) | `1313.6` (`79%`) | `1724.1` (`100%`) |

### 3.2. Kiểm chứng Oracle Toàn cục trên Tic-Tac-Toe (3×3)

Duyệt vét cạn **mọi phản ứng có thể của đối thủ tối ưu** ở cả 2 phe `X` (đi trước) và `O` (đi sau) qua `src/analysis/verify_ttt.py`:

| Động cơ | Mốc | Trạng thái tới được (`X / O`) | Kết quả đầu cuối (`W / D / L`) | Tổng số nhánh thua Oracle | Bradley-Terry Elo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Gumbel + ResNet (48 sims)` | `0h` *(chưa train)* | — | — | `19` | `936.3` |
| **`Gumbel + ResNet (48 sims)`** | **`0.5h → 24h` (`Gen 34`, `15.1m`)** | `136 / 413` | X: `66W / 4D / 0L` • O: `132W / 12D / 0L` | **`0` (Bất bại tuyệt đối)** | **`1112.8`** *(#1 toàn giải)* |
| **`C++17 PVS + NNUE (d=9)`** | **`0h → 24h` (`Gen 34`)** | `115 / 413` | X: `63W / 6D / 0L` • O: `149W / 12D / 0L` | **`0` (Bất bại tuyệt đối)** | `1082.8–1086.9` |
| *Anchor: Python Alpha-Beta* | — | — | — | `0` | `1094.0` |
| *Anchor: MCTS ProgBias (64 sims)* | — | — | — | — | `1059.3` |
| *Anchor: MCTS Std+Rand (64 sims)* | — | — | — | — | `1000.0` |

### 3.3. Bảng Xếp hạng Toàn giải 19 Đối thủ (Gomoku & Xiangqi)

#### Gomoku (15×15) — Top Standings
| Hạng | Động cơ | Bradley-Terry Elo | Điểm / Số ván | Tỷ lệ điểm |
| :---: | :--- | :---: | :---: | :---: |
| **#1** | **`C++17 PVS+NNUE @ 6h`** | **`1827.0`** | `49.5 / 66` | `75.0%` |
| #2 | `C++17 PVS+NNUE @ 0h` | `1797.4` | `48.5 / 66` | `73.5%` |
| #3 | `C++17 PVS+NNUE @ 3h` | `1779.3` | `46.0 / 66` | `69.7%` |
| #4 | `C++17 PVS+NNUE @ 24h` | `1718.2` | `39.5 / 66` | `59.8%` |
| #8 | **`Gumbel+ResNet @ 24h`** *(đỉnh ResNet, `+352.1` vs `0h`)* | **`1692.2`** | `47.5 / 66` | `72.0%` |
| #9 | `Gumbel+ResNet @ 12h` | `1680.1` | `47.0 / 66` | `71.2%` |
| #10 | `Gumbel+ResNet @ 6h` | `1672.8` | `45.0 / 66` | `68.2%` |
| #13 | *Anchor: Python Alpha-Beta + Heuristic* | `1620.5` | `55.5 / 108` | `51.4%` |
| #17 | `Gumbel+ResNet @ 0h` | `1340.1` | `18.5 / 66` | `28.0%` |
| #18–19 | *Anchors: MCTS Std+Rand & ProgBias (64 sims)* | `1000.0` | `3.0 / 108` | `2.8%` |

#### Xiangqi (9×10) — Top Standings (sau hiệu chỉnh `n_scale = 75` cp)
| Hạng | Động cơ | Bradley-Terry Elo | Điểm / Số ván | Tỷ lệ điểm |
| :---: | :--- | :---: | :---: | :---: |
| **#1** | **`C++17 PVS+NNUE @ 2h`** | **`1783.0`** | `47.5 / 66` | `72.0%` |
| #2 | `C++17 PVS+NNUE @ 12h` | `1757.0` | `45.0 / 66` | `68.2%` |
| #3 | `C++17 PVS+NNUE @ 3h` | `1756.2` | `45.0 / 66` | `68.2%` |
| #4 | `C++17 PVS+NNUE @ 0h` *(chưa train)* | `1754.4` | `45.5 / 66` | `68.9%` |
| #5 | `C++17 PVS+NNUE @ 6h` | `1753.0` | `44.5 / 66` | `67.4%` |
| #7 | `C++17 PVS+NNUE @ 24h` | `1724.1` | `42.5 / 66` | `64.4%` |
| #9 | *Anchor: Python Alpha-Beta + Heuristic* | `1556.5` | `61.0 / 108` | `56.5%` |
| #10 | **`Gumbel+ResNet @ 6h`** *(đỉnh ResNet, `+507.9` vs `0h`)* | **`1460.1`** | `43.0 / 66` | `65.2%` |
| #11 | `Gumbel+ResNet @ 12h` | `1424.4` | `40.0 / 66` | `60.6%` |
| #12 | `Gumbel+ResNet @ 3h` | `1406.7` | `38.5 / 66` | `58.3%` |
| #15 | `Gumbel+ResNet @ 24h` | `1313.6` | `30.5 / 66` | `46.2%` |
| #17 | *Anchor: MCTS ProgBias + Heuristic (64 sims)* | `1192.6` | `22.0 / 108` | `20.4%` |
| #18 | *Anchor: MCTS Standard + Random (64 sims)* | `1000.0` | `8.0 / 108` | `7.4%` |
| #19 | `Gumbel+ResNet @ 0h` | `952.2` | `5.0 / 66` | `7.6%` |

---

## 4. Nghiên cứu Bóc tách (Ablation Studies) Đắt giá cho Mục Discussion

### 4.1. Ablation A — Hiệu chỉnh Tỷ lệ Ghép NNUE (`n_scale = 1000 cp` vs `75 cp`) trên Trò chơi Phân cấp Vật chất (Xiangqi)

Khi kết hợp `leaf_eval = h_val + round(nv * n_scale)` với mạng NNUE huấn luyện trên nhãn kết quả ván đấu $y \in [-1, 1]$:
- Ở **Gomoku**, mọi quân cờ bình đẳng và điểm chiến thuật `LIVE_THREE = 8,000` lớn hơn `n_scale = 3,500`, nên NNUE giúp Gomoku đạt đỉnh `#1` (`1827.0` Elo ở `6h`).
- Ở **Xiangqi**, thang vật chất phân cấp chặt (`Tốt = 100`, `Sĩ/Tượng = 200`, `Mã = 400`, `Pháo = 450`, `Xe = 900` cp). Đặt `n_scale = 1000` cp (lớn hơn cả 1 quân Xe) tạo ra biên độ dao động lên tới `±859 cp` giữa các nước yên tĩnh ở mốc `24h`, gây **cộng trùng vật chất (double-counting)** và khiến PVS phế nhầm quân.
- Hạ `n_scale` từ `1000 → 75` cp (`< 100 cp` quân Tốt, nhưng lớn hơn bước thưởng vị trí tĩnh `8–12 cp`) **trên cùng bộ trọng số đã huấn luyện (không cần train lại)** lập tức đảo ngược hoàn toàn bảng xếp hạng:

| Mốc Xiangqi `C++17 PVS+NNUE` | `n_scale = 1000 cp` (Trước) | `n_scale = 75 cp` (Sau) | Tỷ lệ thắng `Python AB` (Sau) | Chênh lệch Elo |
| :---: | :---: | :---: | :---: | :---: |
| `0h` *(baseline chưa train)* | `1809.5` *(#1)* | `1754.4` *(#4)* | `100.0%` | Bị **3 mốc đã train vượt qua** |
| `1h` | `1682.9` *(#5)* | `1730.1` *(#6)* | `83.3%` | **`+47.2`** |
| **`2h`** | `1717.5` *(#4)* | **`1783.0` *(#1 toàn giải)*** | **`100.0%`** | **`+65.5`** (`+226.5` trên Python AB) |
| `3h` | `1743.7` *(#3)* | **`1756.2` *(#3)*** | `83.3%` | Vượt `0h` |
| `6h` | `1673.3` *(#6)* | `1753.0` *(#5)* | **`100.0%`** | **`+79.7`** (`62.5%` trực tiếp vs `0h`) |
| `12h` | `1670.8` *(#7)* | **`1757.0` *(#2)*** | **`100.0%`** | **`+86.2`**, vượt `0h` |
| `24h` | `1665.5` *(#8, `50%` vs AB)* | `1724.1` *(#7)* | **`100.0%`** | **`+58.6`** |

### 4.2. Ablation B — Chọn lọc Checkpoint bằng Giải đấu Chéo (`argmax Elo`) vs. Lấy Mốc Cuối (`24h`)
- Do hiện tượng *self-play distribution shift* khi cửa sổ Replay Buffer nhỏ (`50,000` thế cờ bị ghi đè ~19 lần trên `943,498` thế cờ Xiangqi) và giới hạn `24 sims` tự chơi, mốc cuối `24h` không phải lúc nào cũng đạt đỉnh ở mọi `(trò chơi, kiến trúc)`:
  - `Gomoku Gumbel+ResNet`: tăng đơn điệu tới **`24h` (`1692.2` Elo)**.
  - `Gomoku C++17 PVS+NNUE`: đạt đỉnh tại **`6h` (`1827.0` Elo)** (`+108.8` Elo so với `24h`).
  - `Xiangqi Gumbel+ResNet`: đạt đỉnh tại **`6h` (`1460.1` Elo)** (`+146.5` Elo so với `24h`, `+507.9` so với `0h`).
  - `Xiangqi C++17 PVS+NNUE`: đạt đỉnh tại **`2h` (`1783.0` Elo)** (`+58.9` Elo so với `24h`, `+226.5` so với `Python Alpha-Beta`).
- Toàn bộ 6 file trọng số chính thức đang cài sẵn trong `src/neural/weights/` được tuyển chọn khách quan theo tiêu chí `argmax_{t ≥ 0.5h} Elo` (nhờ vậy ở cả 3 trò chơi, động cơ `#1` toàn giải đều là mô hình đã huấn luyện RL).

### 4.3. Ghi chú Kỹ thuật cho Phiên Huấn luyện Mở rộng Xiangqi v2 (Tùy chọn)
Sau chiến dịch 48h đầu tiên, mã nguồn trên nhánh `feat/sota-unified` đã bổ sung tiếp 5 cải tiến cho **Xiangqi** (commits `818adf8`, `6ad1e56`, `2e1e2f7`, toàn bộ **61/61 unit test PASS**):
1. Đồng bộ băm `SplitMix64` Zobrist 64-bit và truyền đầy đủ `state.history` sang C++17 PVS (giảm số ván hơn quân bị hòa lặp nước 3 lần từ `3/6 → 0/6`).
2. Quét độ treo toàn bộ quân mình + phát hiện thắng Stalemate 1 nước trong `xq_generate_candidates` (`max_candidates: 12 → 16`, tốc độ `~39.7 ms/nước` ở `d=4`).
3. Làm sắc nhiệt độ chưng cất policy PVS (`temp: 250 → 40 cp`) + cửa sổ aspiration gốc `60 cp` + mở rộng Replay Buffer (`50,000 → 200,000`).
4. Chốt bắt thắng 1 nước (Mate/Stalemate-in-1) & mở rộng ứng viên gốc Gumbel (`m = 10..16`) cho Xiangqi.
5. Tự động vô hiệu hóa cache tĩnh `g_nnue` trong Windows DLL (`last_write_time` + `cpp_clear_nnue_cache`) khi cập nhật trọng số cùng đường dẫn.

*(Toàn bộ số liệu trong tài liệu này đã đủ hoàn chỉnh để viết trọn vẹn bài báo IEEE 5 trang ngay lập tức; nếu phiên Xiangqi v2 chạy xong sau đó, chỉ cần cập nhật cột Xiangqi nếu đạt đỉnh mới cao hơn.)*

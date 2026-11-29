# Heuristic của các game: hiện trạng và hướng phát triển

Tài liệu này tổng hợp heuristic trên nhánh `dev`, đối chiếu với code tại commit
`7512c98`. Các phần **đề xuất** bên dưới chưa được triển khai. Việc thêm tài liệu
này không thay đổi thuật toán, cấu hình hoặc kết quả chạy của repo.

## 1. Mục tiêu theo đề bài

[Đề bài](taskonclass.md) yêu cầu Minimax/Alpha-Beta có hàm lượng giá, MCTS/UCT với
rollout random, sau đó thay bằng heuristic đơn giản và đo mức cải thiện. Thực
nghiệm cần khảo sát `c`, số iteration, tỷ lệ thắng, số nút và thời gian; tối thiểu
50 ván mỗi cấu hình, đổi bên đi trước. Cờ tướng là phần mở rộng/bonus.

Trong repo có ba game khác nhau:

| Game | Bàn cờ | Điều kiện thắng cơ bản |
| --- | --- | --- |
| Tic-tac-toe | 3×3 | Ba quân thẳng hàng |
| Gomoku | 15×15 | Ít nhất năm quân thẳng hàng |
| Cờ tướng / Xiangqi | 9×10 | Đối phương mất Tướng hoặc không còn nước hợp lệ |

Luật thắng, luật chiếu và tính hợp lệ của nước đi thuộc engine, không phải
heuristic. Bitboard, Zobrist, Alpha-Beta và bảng lưu thế cờ là kỹ thuật biểu diễn
hoặc tìm kiếm; chúng cũng không phải quy tắc đánh giá nước tốt/xấu.

## 2. Heuristic được dùng ở đâu?

| Thành phần | Vai trò | Code hiện tại |
| --- | --- | --- |
| `point_score` | Chấm một ô đặt quân theo tấn công/phòng thủ | [evaluation.py](../src/games/evaluation.py) |
| `evaluate` | Chấm toàn bộ thế cờ ở lá Minimax hoặc khi rollout dừng sớm | [evaluation.py](../src/games/evaluation.py), [xiangqi_eval.py](../src/games/xiangqi_eval.py) |
| `candidates` | Chọn và xếp nước cho tìm kiếm có giới hạn | Hai module lượng giá ở trên |
| Move ordering | Ưu tiên duyệt nước có triển vọng để tăng hiệu quả cắt tỉa | [minimax.py](../src/strategies/minimax.py) |
| Heuristic rollout | Chọn nước khi mô phỏng cả hai bên trong MCTS | [mcts.py](../src/strategies/mcts.py), `xiangqi_eval.py` |
| Progressive bias | Đưa điểm ưu tiên nước đi vào một biến thể UCT | `mcts.py` |

`evaluate` trả điểm theo góc nhìn **bên đến lượt**: dương là có lợi, âm là bất lợi.
`point_score` nhận rõ bên cần chấm. Điểm các game khác thang đo, không so trực tiếp.

Minimax dùng cùng hàm lượng giá khi bật/tắt Alpha-Beta. MCTS không gọi Minimax
trong rollout. Cây MCTS vẫn mở rộng các nước hợp lệ, không bị giới hạn vào shortlist
heuristic của rollout. Nước cuối cùng được chọn theo visits lớn nhất.

## 3. Tic-tac-toe 3×3 — đã có trong code

### 3.1. Chấm mẫu hình

Hàm chấm xét bốn hướng: ngang, dọc và hai đường chéo. Đầu mở là ô trống ngay ngoài
chuỗi; biên bàn và quân đối thủ đóng đầu chuỗi.

| Mẫu hình | Điểm mỗi hướng |
| --- | ---: |
| Đủ ba quân | 1.000.000 |
| Chưa đủ ba quân, không có đầu mở | 0 |
| Hai quân, hai đầu mở | 500 |
| Hai quân, một đầu mở | 50 |
| Các mẫu ngắn hơn | `10 × số đầu mở` |

`point_score` giả định đặt quân vào ô đang xét, cộng điểm các hướng; nếu một hướng
thắng thì trả ngay 1.000.000. `evaluate` quét các chuỗi hiện có, cộng điểm của bên
1, trừ điểm bên -1 rồi đổi về góc nhìn bên đến lượt. Không có thưởng tempo riêng
cho 3×3 trong code hiện tại.

### 3.2. Thứ tự nước trong Minimax

Minimax xét toàn bộ nước hợp lệ, không cắt top-k trên bàn 3×3. Khi bật
`move_ordering`, thứ tự là:

1. Nước gợi ý từ bảng lưu thế cờ, nếu có.
2. Tổng `point_score(ta) + point_score(địch)` giảm dần.
3. Khi bằng điểm: giữa → góc → cạnh → tọa độ.

Khi nhiều nước có điểm tìm kiếm tốt nhất bằng nhau, chọn bằng RNG có seed.

### 3.3. Rollout heuristic

Thứ tự hiện tại là **thắng ngay → chặn thắng ngay → lấy giữa → random**.
Nếu có nhiều nước thắng/chặn, code lấy nước đầu tiên theo thứ tự legal moves;
không dùng RNG ở hai bước đó.

Chưa có nhận diện fork, chặn fork hoặc ưu tiên góc đối diện. Vì vậy policy này
chưa phải chiến thuật chơi hoàn hảo cho 3×3.

## 4. Gomoku 15×15 — đã có trong code

### 4.1. Điểm mẫu hình

Ký hiệu: `X` là quân của bên đang chấm, `.` là ô trống. Ví dụ chỉ minh họa hình
dạng; điểm thật còn phụ thuộc hai đầu, biên bàn và các hướng giao nhau.

| Hằng số | Ý nghĩa | Điểm cơ sở |
| --- | --- | ---: |
| `FIVE` | Đủ năm quân liên tục | 1.000.000 |
| `LIVE_FOUR` | Bốn liên tục, hai đầu mở; ví dụ `.XXXX.` | 100.000 |
| `DEAD_FOUR` | Bốn liên tục, một đầu mở | 10.000 |
| `GAPPED_FOUR` | Mẫu hiệu dụng bốn quân có một khoảng trống; ví dụ `XX.XX` | 9.000 |
| `LIVE_THREE` | Ba quân, hai đầu mở | 8.000 |
| Ba hiệu dụng có khoảng trống, hai đầu mở | Biến thể đứt của ba hở | 6.000 |
| `DEAD_THREE` | Ba quân, một đầu mở | 500 |
| `LIVE_TWO` | Hai quân, hai đầu mở | 100 |
| `DEAD_TWO` | Hai quân, một đầu mở | 15 |

Mẫu hai/ba quân không có đầu mở được 0 điểm. Với mẫu đứt, code ghép thêm một đoạn
quân qua một ô trống, giới hạn độ dài hiệu dụng ở 4 rồi chấm bằng
`_line_pattern_score`. Đây là bộ nhận diện mẫu viết tay, không phải bộ giải mọi
đe dọa chiến thuật.

### 4.2. Điểm của một nước đặt quân

`point_score` xét mẫu liên tục và mẫu qua một khoảng trống ở cả hai phía của từng
hướng, lấy điểm tốt nhất của hướng rồi cộng bốn hướng. Có thưởng đe dọa kết hợp:

- Ít nhất hai hướng được tính là bốn, hoặc một hướng bốn và một hướng ba hở:
  cộng 50.000.
- Nếu không thuộc trường hợp trên nhưng có ít nhất hai hướng ba hở: cộng 20.000.

Chi tiết ngưỡng hiện tại: một hướng chỉ được đếm vào `fours` khi điểm >= 10.000;
nhánh `live_threes` nhận điểm >= 6.000 nếu không vào `fours`. Vì thế hướng
`GAPPED_FOUR=9.000` đang được đếm trong nhánh sau. Tên nhóm không hoàn toàn trùng
với mẫu hình; cần lưu ý nếu sau này hiệu chỉnh điểm hoặc sửa cách phân loại.

### 4.3. Lượng giá toàn bàn và tempo

`evaluate` quét đầu các chuỗi để hạn chế đếm lại cùng chuỗi liên tục, xét thêm đoạn
qua một ô trống khi phù hợp rồi cộng/trừ điểm hai bên. Bên đến lượt được thưởng
tempo, tức có cơ hội xử lý đe dọa trước:

| Điểm mẫu trước thưởng của bên đến lượt | Điểm sau thưởng |
| --- | ---: |
| >= 9.000 | 500.000 |
| >= 6.000 nhưng < 9.000 | Gấp đôi |
| Thấp hơn | Giữ nguyên |

Điểm cuối quy về góc nhìn bên đến lượt. Công thức có tempo nên không được mặc
định rằng đổi lượt trên cùng bàn sẽ chỉ đổi dấu điểm.

### 4.4. Chọn ứng viên cho Minimax

Bàn trống chọn giữa. Sau đó lấy các ô trống gần quân hiện có trong bán kính
`radius` (mặc định 1). Gọi `A` là điểm tấn công và `D` là điểm đối phương có thể
tạo nếu chiếm ô đó:

1. Có `A >= FIVE`: trả các ô thắng.
2. Có `D >= FIVE`: trả các ô chặn thắng.
3. Có `A >= LIVE_FOUR`: trả các ô đạt ngưỡng tấn công này.
4. Có `D >= LIVE_FOUR`: sắp toàn bộ ứng viên theo `2D + A`, lấy top-k.
5. Trường hợp thường: sắp theo `1.1A + D`, lấy top-k.

Ngưỡng được so với **tổng điểm một nước**, không phải nhãn mẫu riêng từng hướng.
Ở bước 4, danh sách vẫn có thể chứa nước không đạt ngưỡng phòng thủ. Các nhánh
thắng/chặn/threat tấn công không áp giới hạn top-k như nhánh thông thường.

Minimax mặc định `max_candidates=8`. Tắt move ordering trên Gomoku chỉ đổi thứ tự
shortlist sang tọa độ; vẫn dùng bộ chọn ứng viên heuristic, không xét toàn bàn.

### 4.5. Rollout heuristic

MCTS gọi `candidates(limit=5, radius=1)`, sau đó:

- Không có ứng viên: chọn random từ legal moves.
- Một ứng viên: đi nước đó.
- Nhiều ứng viên: chọn **đều** trong tối đa ba nước đầu.

Hiện chưa chọn có trọng số. Nhánh phòng thủ bốn hở có thể trả hai nước phòng thủ
và một nước thường trong top 3, khiến rollout bỏ qua phòng thủ dù shortlist đã
nhận diện nguy cơ. Đây là vấn đề của policy rollout; chưa sửa trong tài liệu này.

## 5. Cờ tướng — đã có trong code

### 5.1. Giá trị quân và vị trí

| Quân | Giá trị cơ sở |
| --- | ---: |
| Tướng | 100.000 |
| Xe | 900 |
| Pháo | 450 |
| Mã | 400 |
| Sĩ | 200 |
| Tượng | 200 |
| Tốt | 100 |

Hàng đánh số 0–9, cột 0–8. Để hai bên dùng chung công thức, hàng tương đối `r`
bằng hàng thật cho bên 1 và `9 - hàng thật` cho bên -1. Thưởng trung tâm cột là
`C = (4 - abs(4 - cột)) × 4`.

| Quân | Giá trị vị trí hiện tại |
| --- | --- |
| Tốt chưa qua sông (`r > 4`) | `100 + (6-r) × 5` |
| Tốt qua sông (`r <= 4`) | `200 + (4-r) × 20 + C`; thêm 25 khi `1 <= r <= 3` và cột 3–5 |
| Mã | `400 + 2C + max(0, (7-r) × 6)`; trừ 15 nếu ở cột 0/8 hoặc hàng tương đối 0/9 |
| Xe | `900 + C`; thêm 25 khi `r <= 4`, ngược lại thêm 10 |
| Pháo | `450 + C` |
| Tướng, Sĩ, Tượng | Giá trị cơ sở |

`evaluate` lấy tổng giá trị bên 1 trừ bên -1. Nếu bên đến lượt đang chiếu đối
phương, bên đó được thêm 60 sau khi quy về góc nhìn của mình.

Chưa có lượng giá riêng cho quân bị treo, đổi quân nhiều bước, số nước cơ động,
cấu trúc bảo vệ Tướng hoặc phối hợp Xe–Pháo–Mã. Việc bắt buộc đỡ chiếu và cấm lộ
mặt Tướng do engine kiểm tra, không phải điểm thưởng/phạt.

### 5.2. Xếp hạng nước cho Minimax

`move_priority` cộng ba thành phần:

- Nếu bắt quân: `5000 + 10 × giá trị cơ sở nạn nhân - giá trị cơ sở quân bắt // 10`.
- Thay đổi giá trị vị trí của quân di chuyển, nhân 3.
- Thêm 20 nếu quân di chuyển là Xe, Pháo hoặc Mã.

Đây là cách ưu tiên MVV-LVA: thích ăn quân giá trị cao bằng quân giá trị thấp.
Nó không chứng minh cuộc đổi quân có lời sau khi đối phương ăn lại.

`candidates` sinh mọi nước hợp lệ, chấm `move_priority`, thử nước để cộng thêm
3.000 nếu chiếu Tướng địch, rồi lấy top-k. Hàm này mặc định 16; số thực tế phụ
thuộc `max_candidates` mà Minimax truyền vào (constructor Minimax mặc định 8,
preset Cờ tướng dùng 16). Trên Cờ tướng, tắt `move_ordering` vẫn đi qua danh sách
đã xếp này.

### 5.3. Rollout heuristic

Mỗi bước phải sinh lại nước hợp lệ vì có di chuyển và bắt quân. Với từng nước:

- Nước bắt quân được chấm `10 × giá trị nạn nhân - giá trị quân bắt // 10`.
- Nước không bắt quân được đưa vào nhóm tiến quân nếu giá trị vị trí tăng.

Thứ tự chọn:

1. Nếu có nước bắt tốt nhất với điểm >= 2.000: luôn chọn trong nhóm đó.
2. Nếu có nước bắt tốt nhất nhưng dưới ngưỡng: chọn nhóm đó với xác suất 80%.
3. Nếu chưa chọn và có nước tăng giá trị vị trí: chọn nhóm này với xác suất 70%.
4. Nếu vẫn chưa chọn: random trong mọi nước hợp lệ, kể cả nước bắt quân.

Các xác suất là điều kiện theo thứ tự, không phải ba nhóm độc lập cộng thành
100%. Trong một nhóm, chọn đều bằng RNG có seed. Policy này chưa kiểm tra quân
vừa ăn có bị bắt lại hay bỏ lỡ nước chiếu hết.

## 6. Heuristic chung trong MCTS

### 6.1. Progressive bias

Chỉ `uct_variant="progressive_bias"` dùng prior heuristic:

```text
UCT = W/N + c × sqrt(ln(N_parent)/N) + bias_weight × prior/(N+1)
```

| Game | Prior hiện tại |
| --- | --- |
| 3×3, Gomoku | `tanh((A + 0.9D) / 5000)` |
| Cờ tướng | `tanh(move_priority / 1000)` |

Prior được tính khi mở rộng nút con, theo bên chọn nước đó. Với Cờ tướng, prior
gọi trực tiếp `move_priority`, không có khoản thưởng chiếu 3.000 của `candidates`.
Prior Cờ tướng có thể âm do mất điểm vị trí; không mặc định nó nằm trong [0, 1].
Ảnh hưởng của prior giảm khi visits tăng. Các biến thể UCT khác không dùng prior;
thay policy rollout không tự động bật progressive bias.

### 6.2. Dừng rollout sớm và lượng giá

Giới hạn mặc định là 225 bước cho ConnectN (cả 3×3 và Gomoku), 60 bước cho Cờ
tướng. Nếu chưa kết thúc khi hết giới hạn:

```text
score_p1 = evaluate(game, state) × state.to_move
value_p1 = tanh(score_p1 / scale)
scale = 2000 với Cờ tướng; 15000 với ConnectN
reward = 0.5 + 0.5 × value_p1 × bên được ghi thưởng
```

`value_p1` theo góc nhìn bên 1, nằm trong [-1, 1]. Kết quả thắng/hòa/thua thật được
ghi thưởng lần lượt 1/0,5/0 theo góc nhìn từng nút. Khi kiểm tra kết quả thật,
code trả kết quả engine trước khi dùng lượng giá.

Với giới hạn mặc định, ConnectN có đủ bước để đi hết các ô trống nên rollout
thường kết thúc bằng kết quả thật. Giới hạn 225 không đồng nghĩa luôn mô phỏng
đủ 225 bước. Random ConnectN dùng đường nhanh bitboard khi giới hạn >= tổng số
ô; heuristic hiện vẫn tạo trạng thái qua `apply_move` mỗi bước.

Heuristic rollout định hướng **hành động**; lượng giá khi dừng sớm ước lượng
**giá trị trạng thái**. Có thể liên hệ phần sau với vai trò value network, nhưng
cả hai hiện đều là quy tắc viết tay, không có mô hình được huấn luyện.

## 7. Hướng phát triển đã chọn — chưa triển khai

Ưu tiên rollout MCTS cho 3×3 và Gomoku, theo hướng chiến thuật nhẹ và giảm chi
phí mỗi mô phỏng. Giữ Minimax làm đối thủ cố định để đo riêng hiệu quả policy.

### 7.1. Policy 3×3 đề xuất

1. Thắng ngay.
2. Chặn đối phương thắng ngay.
3. Tạo fork: sau nước đi có ít nhất hai ô thắng khác nhau cho lượt kế.
4. Chặn fork: chiếm ô fork duy nhất; nếu có nhiều ô, ưu tiên tạo đe dọa buộc
   đối thủ đỡ mà không tạo fork cho họ. Nếu không làm được, giảm số lựa chọn fork
   của đối thủ xuống thấp nhất.
5. Giữa → góc đối diện quân đối phương → góc trống → cạnh trống.

Các nước cùng mức ưu tiên dùng RNG trên danh sách có thứ tự ổn định. Đây là đề
xuất cần kiểm thử, không phải tuyên bố MCTS hữu hạn sẽ không bao giờ thua.

### 7.2. Policy Gomoku đề xuất

Giữ thứ tự thắng → chặn thắng → tạo đe dọa bốn hở → phòng thủ bốn hở → nước
thường. Kiểm tra thắng ngay bằng kết quả bitboard thật; dùng điểm hiện có để
phân loại các nguy cơ còn lại.

- Ở nhánh phòng thủ bốn hở, chỉ chọn trong nhóm nước phòng thủ đã nhận diện;
  không trộn nước thường vào top 3.
- Khi không có tình huống bắt buộc, lấy tối đa năm ứng viên bán kính 1 và chọn
  có trọng số `1 + 1.1A + D`, thay cho chọn đều trong top 3.
- Bàn trống chọn giữa. Chưa thêm tìm kiếm sâu hoặc đổi trọng số của Minimax.

### 7.3. Tối ưu rollout đề xuất

Sao chép bàn một lần, cập nhật trên bản riêng và dùng bitboard kiểm tra thắng.
Duy trì tập ô lân cận Gomoku theo nước mới thay vì dựng lại từ toàn bàn. Chỉ dựng
`State` ở cuối nếu cần lượng giá khi dừng sớm. Đối chiếu với rollout dùng engine
kiểm tra nước đi để tránh đổi kết quả do tối ưu.

### 7.4. Cờ tướng — đề xuất cải tiến tiếp theo

Phần này được bổ sung sau các commit `ae0435f` (rollout ConnectN) và `b90464a`
(Minimax ConnectN). Heuristic Cờ tướng ở mục 5 vẫn là hành vi hiện tại.
Mục 7.4.1–7.4.4 ghi thiết kế ban đầu, mục 7.4.5 mô tả bản đã triển khai.

#### 7.4.1. Ưu tiên chiến thuật và tránh mất quân

Đợt đầu tập trung vào chất lượng chọn nước trong `xiangqi_eval.py`.
Dùng chung kết quả phân tích nước cho Minimax và rollout heuristic MCTS.

| Chỗ hiện tại | Cải tiến đề xuất | Ví dụ cần xử lý |
| --- | --- | --- |
| MVV-LVA thưởng mạnh cho nước ăn quân | Sau mỗi nước thử, xét các nước đáp hợp lệ để biết đối thủ có thể ăn lại hay ăn quân khác giá trị lớn hơn | Xe ăn Tốt rồi bị Mã bắt lại phải bị xếp thấp hơn phương án giữ Xe |
| Nước tăng điểm vị trí có thể làm mất quân | Tính cả thiệt hại vật chất ở nước đáp, kể cả khi nước ban đầu là nước không bắt quân | Xe tiến vào ô đẹp nhưng bị Pháo ăn ngay phải bị giảm ưu tiên |
| Nước chiếu được cộng 3.000 điểm cố định trong shortlist | Xếp thắng thật trước, sau đó xét an toàn và trao đổi vật chất, rồi mới dùng chiếu làm tiêu chí phụ | Nước chiếu mất Xe không tự vượt nước ăn Xe an toàn |
| Top-k có thể bỏ qua nước yên lặng quan trọng | Khi đang bị chiếu, giữ đầy đủ mọi nước đỡ chiếu hợp lệ | Giữ cả nước chạy Tướng, chặn đường chiếu và bắt quân chiếu dù vượt `max_candidates` |
| Rollout có thể bỏ qua thắng một nước | Nhận diện trạng thái thắng sau nước thử trước khi chọn theo điểm | Nước làm đối thủ hết nước hợp lệ được ưu tiên kể cả không bắt quân |

Mỗi nước thử xuất phát từ `legal_moves(state)`. Áp dụng bằng
`apply_trusted_move`, giữ lịch sử và bộ đếm không bắt quân. Đọc `outcome` trước
khi sinh các nước trả lời để phân biệt thắng, hòa và ván còn tiếp. Nước hết nước
của đối phương chỉ là thắng khi engine trả kết quả thắng, vì trạng thái có thể
đã hòa do lặp thế hoặc chạm giới hạn không bắt quân.

Với một nước đang xét, tính đại lượng trao đổi ngắn hạn như sau:

```text
gain = giá trị cơ sở quân vừa bắt, hoặc 0 nếu không bắt quân
reply_loss = giá trị lớn nhất của quân mình mà đối thủ có thể bắt ngay
             bằng một nước đáp hợp lệ, hoặc 0 nếu không có nước bắt
net_gain = gain - reply_loss
```

`reply_loss` xét mọi quân bị đe dọa sau nước đi, bao gồm quân vừa di chuyển và
quân khác bị hở đường bảo vệ. Đây là ước lượng một nước đáp. Những chuỗi ăn lại
ở lượt thứ ba trở đi cần được kiểm chứng riêng khi đo chất lượng.

Đề xuất thứ tự xếp hạng nước theo các tiêu chí liên tiếp:

1. Thắng ngay theo kết quả thật của engine.
2. Tránh để đối phương thắng ngay trong một nước đáp nếu còn lựa chọn an toàn.
3. `net_gain` lớn hơn.
4. Thay đổi giá trị vị trí lớn hơn.
5. Có chiếu đối phương, rồi tọa độ để ổn định thứ tự.

Khi mọi nước đều cho đối phương thắng ngay, vẫn trả một nước hợp lệ tốt nhất
theo các tiêu chí còn lại. Nước hòa phải được xử lý như kết quả thật. Khi so với
nước chưa kết thúc, dùng điểm trung hòa 0 cho hòa và điểm lượng giá của thế sau
nước đi để xác định có nên chấp nhận hòa.

#### 7.4.2. Đưa vào Minimax và Alpha-Beta

- `candidates` xếp bằng kết quả phân tích ở trên trước khi lấy top-k, giữ các
  nước thắng ngay và mọi nước đỡ chiếu ngoài giới hạn top-k thông thường.
- Tìm kiếm tiếp tục dùng `evaluate` vật chất và vị trí ở lá. Lượng giá ở mục 5
  là mốc ban đầu để đo riêng ảnh hưởng của cách chọn ứng viên mới.
- Khi `move_ordering=False`, chọn cùng tập ứng viên rồi sắp theo tọa độ.
  Khi bật, duyệt theo ưu tiên chiến thuật. Hai chế độ dùng cùng hàm lượng giá.
- So sánh Minimax thuần và Alpha-Beta ở cùng depth, cùng thế và cùng tập ứng
  viên. Kiểm tra toàn bộ điểm ứng viên gốc bằng nhau, đồng thời đo nodes/cutoffs.
- Dùng depth 2 để thử chiến thuật, depth 3 để đo hiệu quả cắt tỉa. Cấu hình depth
  của người dùng là giới hạn tìm kiếm khi thực nghiệm.

#### 7.4.3. Đưa vào rollout MCTS

- Thay quy tắc chọn ăn quân xác suất 80% và tiến quân 70% bằng thứ tự chiến
  thuật trên. Khi có nước thắng ngay, chọn một nước thắng bằng RNG được cấp.
- Với ván còn tiếp, lấy tối đa ba nước tốt nhất trong nhóm có cùng mức an toàn
  và `net_gain` cao nhất, chọn đều bằng RNG. Nhờ đó nước mất quân rõ ràng không
  bị bốc chung với nước an toàn chỉ vì đều tăng giá trị vị trí.
- Cây MCTS tiếp tục mở rộng mọi nước hợp lệ. Shortlist này dùng trong rollout.
- Bắt đầu với `max_rollout_steps=60` và phép quy đổi điểm tĩnh hiện có. Ghi riêng
  số bước rollout và số lần phải lượng giá khi hết bước để giải thích thời gian.

#### 7.4.4. Chi phí, kiểm thử và nghiệm thu

Phân tích mỗi nước kèm các nước đáp có chi phí gần `B × B` với `B` là số nước
hợp lệ. Mỗi lượt phân tích chỉ sinh danh sách trả lời một lần cho từng trạng
thái con và dùng lại cho các tiêu chí thắng, ăn lại và mất quân khác.
Benchmark phải đếm số lần sinh nước hợp lệ và thời gian mỗi quyết định.

Các test cần có cho cả Đỏ và Đen:

- Thắng một nước, thắng khi đối thủ hết nước, hòa do lặp thế và hết giới hạn
  không bắt quân khi đang cân nhắc nước đi.
- Xe ăn Tốt bị bắt lại, nước yên lặng làm hở quân khác, nước ăn quân an toàn và
  nước chiếu hy sinh vật chất.
- Đỡ chiếu bằng chạy Tướng, chặn và bắt quân chiếu, kể cả `limit=1`.
- Chân Mã, mắt Tượng, ngòi Pháo, cấm lộ mặt Tướng và quân ghim. Chỉ đếm nước
  bắt của đối phương nếu engine xác nhận hợp lệ.
- Cùng seed cho cùng quyết định, không sửa `State` đầu vào, Minimax và
  Alpha-Beta khớp toàn bộ điểm gốc, rollout còn sinh nước hợp lệ mỗi bước.

Đo trước/sau trên khai cuộc, trung cuộc nhiều quân bắt được, thế chiếu và tàn
cuộc. Dùng MCTS 20 iteration để chạy thử chi phí, sau đó pilot hai ván đổi bên.
Đo cả thời gian mỗi nước, số bước rollout, lỗi kỹ thuật và kết quả trận trước
khi quyết định có chạy bộ 50 ván. Ngân sách iteration/depth của các bản so sánh
phải giống nhau. Ngưỡng timeout phải được công bố cùng kết quả.

Các hướng mở rộng sau vòng đo đầu gồm lượng giá an toàn Tướng, cơ động, phối
hợp Xe–Pháo–Mã và chuỗi trao đổi nhiều bước. Chỉ chốt trọng số sau khi có bộ thế
cờ và số đo riêng cho từng thay đổi.

#### 7.4.5. Bản triển khai theo yêu cầu phát triển trung lộ

Bản code tiếp theo ưu tiên phát triển quân vào trung lộ. Mã nhận thưởng cột
trung tâm tối đa 48, Xe/Pháo tối đa 32. Ba loại quân nhận thưởng xuất quân tối đa
36 khi rời hàng nhà hướng tới sông, trừ 20 khi còn ở cột biên. Thưởng xuất quân
đạt trần sau ba hàng tiến để giảm động cơ lao sâu chỉ vì điểm vị trí.

Điểm xếp nước là giá trị quân vừa bắt cộng thay đổi giá trị vị trí, trừ thiệt
hại lớn nhất qua một nước đáp của đối phương. Nếu bên mình có thể ăn lại ngay
quân vừa bắt, trừ giá trị quân đó khỏi thiệt hại. Cách này tránh coi một cuộc
đổi quân có lợi là mất quân miễn phí. Nước chiếu là tiêu chí phụ sau điểm này.
Thắng thật và tránh thua ngay vẫn được ưu tiên trước điểm vị trí/vật chất.

Minimax phân tích mọi nước hợp lệ trước khi lọc, giữ đầy đủ các nước đỡ chiếu.
Rollout MCTS kiểm tra thắng ngay trên mọi nước hợp lệ, sau đó phân tích nước
đáp cho tối đa sáu ứng viên xếp cao theo điểm rẻ ban đầu. Khi đang bị chiếu,
rollout cũng phân tích mọi nước đỡ chiếu. Sáu ứng viên là giới hạn chi phí cố
định của bản đầu, có thể bỏ lỡ nước phòng thủ tốt nằm ngoài shortlist.

Giới hạn trao đổi hiện tại là một nước đáp và một lần ăn lại trực tiếp. Những
chuỗi đổi quân dài hơn cần được đo riêng. Các thay đổi vị trí áp dụng cả lượng
giá lá Minimax và lượng giá khi rollout MCTS dừng sớm.

## 8. Kiểm chứng và cách đọc kết quả

### 8.1. Test cần có khi triển khai

- 3×3: thắng trước khi chặn, chặn thắng, tạo/chặn fork, nhiều fork, cả hai bên.
- Gomoku: thắng/chặn bốn hướng, sát biên, mẫu đứt, đe dọa giao nhau và thế mà
  shortlist cũ trộn nước không phòng thủ vào top 3.
- Rollout: cùng seed tái lập, không sửa trạng thái đầu, chỉ đi nước hợp lệ,
  thắng/hòa ở bước cuối, chạm giới hạn và đúng góc nhìn phần thưởng.
- Tối ưu: cùng policy và RNG phải cho kết quả bằng bản tham chiếu dùng engine.
- MCTS: bảo toàn số visits và không loại nước hợp lệ khỏi cây vì shortlist.
- Hồi quy: test Minimax, Cờ tướng và giao diện hiện có vẫn qua.

### 8.2. Thực nghiệm dự kiến

1. Lưu mốc heuristic cũ trước sửa. Benchmark bàn trống, giữa ván và thế chiến
   thuật ở 100/1.000 iteration, năm lần mỗi trường hợp, báo median; có random
   làm mốc. Không dùng ngưỡng thời gian dễ dao động trong unit test.
2. Pilot hai ván đổi bên cho mỗi cấu hình; nếu có lỗi kỹ thuật thì dừng trước
   ma trận đầy đủ để báo nguyên nhân và chi phí.
3. Ma trận: 2 game × 2 policy × 4 giá trị `c` × 5 mức iteration × 50 ván =
   **4.000 ván**. Pilot tương ứng **160 ván**.

Thông số dự kiến: `c={0.5,1.0,1.4,2.0}`, iteration
`{100,500,1000,2000,5000}`, UCT chuẩn, seed gốc 42 và cùng lịch seed/đổi bên,
`max_rollout_steps=225`, timeout chung 120 giây/lượt, `jobs=1`. Đối thủ là
Alpha-Beta depth 9 cho 3×3 và depth 2/top-8 cho Gomoku. Đây là thiết lập đề xuất;
các preset trong repo chưa được đổi theo tài liệu này.

Tách kết quả theo game/policy/c/iteration. Ghi W/D/L, tỷ lệ thắng, tỷ lệ không
thua, score rate `(thắng + 0,5 × hòa)/số trận bình thường`, thời gian mỗi nước,
số nút và lỗi kỹ thuật. Không tính timeout thành thua do chơi cờ. Phần biểu đồ
hiện tại cần được điều chỉnh trước khi dùng cho ma trận này vì đang gộp một số
chiều cấu hình và chưa lọc lỗi kỹ thuật khỏi score rate.

Cùng số iteration chưa đồng nghĩa cùng thời gian tính toán. Heuristic có thể
mạnh hơn mỗi mô phỏng nhưng chậm hơn; phải công bố cả chất lượng và chi phí.
Kết quả không cải thiện cũng cần được giữ lại. Với 3×3, báo riêng tỷ lệ hòa và
không thua để tránh chỉ nhìn tỷ lệ thắng trước đối thủ chơi tối ưu.

## 9. Trạng thái tài liệu

Mục 3–6 mô tả mốc gốc `7512c98` để đối chiếu. Rollout ConnectN ở mục 7.1–7.3
đã được triển khai trong `ae0435f`. Heuristic Minimax ConnectN được cập nhật
tiếp trong `b90464a`. Bản Cờ tướng ưu tiên trung lộ ở mục 7.4.5 đã triển khai và
qua bộ 49 test, gồm các test chiến thuật mới cho cả Đỏ và Đen.
Ma trận 4.000 ván ở mục 8 chưa chạy. Các cải tiến Cờ tướng chưa có số đo chất
lượng hoặc thời gian thực thi.

Tham khảo: [đề bài](taskonclass.md), [đặc tả nâng cấp](upgrade-spec.md),
[MCTS baseline](mcts.md). Một số tài liệu baseline mô tả phiên bản trước; khi
xác định hành vi hiện tại, ưu tiên code và mốc commit nêu ở đầu tài liệu.

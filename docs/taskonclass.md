**Bài tập lớn cho học phần AI để đánh giá giữa kỳ**

**Các yêu cầu (có thể điều chỉnh):**

- **Thời hạn làm: 5 tuần (có thể điều chỉnh thêm) (deadline: 10/12/2026)**  
- **Sản phẩm: report viết theo form ieee conference paper (mặc định tiếng Anh) (min 4-5 trang) \+ github repo.**  
- **Hình thức kiểm tra: vấn đáp \+ hỏi code (\~10-15 phút) \+ demo (tic-tac-toe)**  
- **Trần điểm: Làm phần bắt buộc (Bài 1 \+ các nội dung trong phần gợi ý): 8-8.5 điểm. Làm thêm phần bonus: 10 điểm**  
- **Định nghĩa bonus:**  
  - **Phân tích rõ cơ sở toán học/lý thuyết của công thức UCT**  
  - **Thử nghiệm các biến thể công thức UCT khác nhau (bỏ căn, ln,...)**  
  - **Cải tiến công thức UCT**  
  - **Làm thêm cờ tướng**  
  - **Cải tiến thuật toán tính mô phỏng**  
  - **Làm hẳn 1 bài toán mới, ưu tiên bài toán thực tế áp dụng AI (chính là bài 2\)**

**Bài 1 (Bắt buộc):**

Viết chương trình trò chơi Tic-Tac-Toe (5 quân thẳng hàng thì thắng). Yêu cầu:

1. Sử dụng thuật toán MiniMax \+ Cắt tỉa Alpha-beta cho trò chơi trên.  
2. Mở rộng bằng MCTS \+ UCT (Monte Carlo Tree Search \+ Upper Confidence Bound applied to Trees) cho Tic-Tac-Toe, kiểm chứng rằng với Tic-Tac-Toe, thuật toán không bao giờ thua.         

                      ![][image1]

	Trong đó:

- **Số hạng 1 (khai thác):** ưu tiên nước có tỷ lệ thắng cao.  
  - **Số hạng 2 (khám phá):** ưu tiên nước ít được thử. Số hạng này tăng dần khi nút cha được thăm nhiều mà nút con bị bỏ quên.  
  - **c:** hằng số cân bằng giữa hai số hạng. Giá trị lý thuyết là √2; thực tế cần tinh chỉnh.

  Giải thích công thức của thuật toán:

- i: bước đi i trong tổng số các bước có thể thực hiện trong trạng thái hiện tại.  
- W\_i: Số lần mà việc thực hiện bước i sẽ dẫn đến chiến thắng.  
- N\_i: Tổng số lần bước i được thử trong lượt đi ở trạng thái hiện tại.  
- N\_parent: Tổng số bước đã được thử ở trạng thái hiện tại

	Ví dụ áp dụng thuật toán UCT:

1\. Bản chất của UCT: Câu chuyện "Quán ăn ngon"

Hãy tưởng tượng bạn chuyển đến một thành phố mới và muốn tìm quán ăn ngon nhất:

* **Tận dụng (Exploitation):** Bạn đã ăn ở quán A 3 lần và thấy rất ngon. Bạn muốn tiếp tục quay lại quán A để đảm bảo có một bữa ăn ngon (chọn nước đi có tỷ lệ thắng cao nhất hiện tại).  
* **Khai phá (Exploration):** Có quán B bạn chưa từng thử bao giờ. Biết đâu quán B còn ngon hơn quán A? Bạn chấp nhận rủi ro ăn thử quán B (khám phá các nước đi mới, ít được chọn).

  Thuật toán UCT ra đời để **cân bằng hoàn hảo** hai yếu tố này qua công thức tính điểm cho mỗi nước đi:

  $Điểm\ UCT=\frac{{W}_{i}}{{N}_{i}}+c\times \sqrt{\frac{\ln N}{{N}_{i}}}$

* **Phần 1: $\frac{{W}_{i}}{{N}_{i}}$ (Tận dụng: exploit)** — Tỷ lệ thắng hiện tại của nước đi đó (Số trận thắng ${W}_{i}$ / Số lần thử ${N}_{i}$). Phần này lớn nếu nước đi này "ngon".  
* **Phần 2: $c\times \sqrt{\frac{\ln N}{{N}_{i}}}$ (Khai phá: explore)** — $N$ là tổng số lần bạn đã thử nghiệm tất cả các quán ăn, ${N}_{i}$ là số lần thử quán ăn cụ thể này. Nếu một quán ăn **rất ít được thử (${N}_{i}$ nhỏ)**, phần Khai phá này sẽ trở nên **rất lớn**, ép máy tính phải vào thử quán đó xem sao.  
* **$c$ là hằng số** (thường chọn bằng $\sqrt{2}\approx 1.41$), quyết định máy tính thích "an toàn" hay "phiêu lưu".

  Mỗi lần máy tính cần quyết định, nó sẽ tính điểm UCT cho tất cả các lựa chọn có sẵn, và **chọn lựa chọn có điểm UCT cao nhất**.

  ---

  2\. Bốn bước hoạt động của MCTS / UCT

  Thuật toán UCT chạy lặp đi lặp lại hàng nghìn lần qua 4 bước sau để xây dựng một cây quyết định:

1. **Selection (Lựa chọn):** Từ trạng thái bàn cờ hiện tại, máy tính dùng công thức UCT để chọn các nước đi tiếp theo, đi xuống sâu dần cho đến khi gặp một "nút lá" (một nước đi chưa được khám phá hết các nhánh con).  
2. **Expansion (Mở rộng):** Tại nút lá đó, máy tính tạo ra thêm một hoặc nhiều nước đi hợp lệ tiếp theo.  
3. **Simulation (Mô phỏng / Rollout):** Từ nước đi mới tạo, máy tính sẽ **đánh ngẫu nhiên** (cả ta và địch đều đi bừa) cho đến khi trận đấu kết thúc (Thắng, Thua hoặc Hòa).  
4. **Backpropagation (Cập nhật ngược):** Lấy kết quả của trận đấu ngẫu nhiên đó (ví dụ: Thắng \= 1 điểm, Hòa \= 0.5 điểm, Thua \= 0 điểm) rồi cộng ngược lên tất cả các nước đi đã dẫn đến kết quả này. Tăng số lần thử ${N}_{i}$ lên 1, tăng ${W}_{i}$ nếu thắng.

   3\. Thực hiện UCT trên trò chơi Tic-Tac-Toe

   Hãy xem cách UCT vận hành trong một tình huống cụ thể của trò chơi Tic-Tac-Toe.

   **Trạng thái ban đầu (Bàn cờ hiện tại)**

   Đến lượt quân **X** đi. Bàn cờ đang như sau:

   text

   O \| X \| .

   \-----------

    . \| O \| .

   \-----------

    X \| . \| .

   

   Use code with caution.

   Lúc này, quân **X** có 5 vị trí trống để đi (ta gọi là 5 lựa chọn).

   **Giả sử thuật toán đã chạy được một số vòng (N \= 20 lần thử tổng cộng)**

   Cây quyết định hiện tại trong bộ nhớ của máy tính lưu thông số của 5 lựa chọn này như sau (với $c=1.41$):

* **Lựa chọn 1 (Ô giữa dưới):** Đã thử ${N}_{1}=10$ lần, Thắng ${W}_{1}=7$ lần.  
* **Lựa chọn 2 (Ô giữa trái):** Đã thử ${N}_{2}=8$ lần, Thắng ${W}_{2}=2$ lần.  
* **Lựa chọn 3 (Ô dưới phải):** Đã thử ${N}_{3}=1$ lần, Thắng ${W}_{3}=0$ lần.  
* **Lựa chọn 4 (Ô giữa phải):** Chưa thử bao giờ (${N}_{4}=0$).  
* **Lựa chọn 5 (Ô trên phải):** Chưa thử bao giờ (${N}_{5}=0$).

  **Thuật toán xử lý vòng tiếp theo (Vòng thứ 21\)**

  **Bước 1 & 2: Selection & Expansion**

* Theo quy tắc, các nước đi chưa từng thử bao giờ ($N=0$) sẽ được **ưu tiên tối cao** để mở rộng cây. Máy tính thấy Lựa chọn 4 chưa thử.  
* Máy tính quyết định **chọn Lựa chọn 4** (Đặt X vào ô giữa phải).

  **Bước 3: Simulation (Mô phỏng)**

  Từ bàn cờ sau khi đi Lựa chọn 4:

  text

  O \| X \| . 

  \-----------

   . \| O \| X  \<-- Nước vừa chọn thử

  \-----------

   X \| . \| .


  Use code with caution.

  Máy tính bắt đầu tự đóng giả cả 2 người chơi và **đánh hoàn toàn ngẫu nhiên** (không tính toán) cho đến khi hết bài:

* Lượt O: đi ngẫu nhiên vào ô giữa trái.  
* Lượt X: đi ngẫu nhiên vào ô trên phải.  
* ... Giả sử sau vài nước đi ngẫu nhiên, **O thắng** (tức là X thua). Kết quả trận đấu này là **0 điểm** cho X.

  **Bước 4: Backpropagation (Cập nhật ngược)**

  Máy tính cập nhật lại dữ liệu của Lựa chọn 4:

* Số lần thử của Lựa chọn 4 tăng lên: ${N}_{4}=1$.  
* Số trận thắng của Lựa chọn 4 giữ nguyên: ${W}_{4}=0$.  
* Tổng số lần thử của toàn bộ hệ thống tăng lên: $N=21$.

  **Chuyện gì xảy ra ở vòng tiếp theo (Vòng thứ 22)?**

  Bây giờ, tất cả các lựa chọn từ 1 đến 5 đều đã từng được thử ít nhất 1 lần. Máy tính sẽ dùng công thức UCT để so sánh:

  Hãy tính thử điểm UCT của **Lựa chọn 1** và **Lựa chọn 3** để xem máy tính chọn cái nào:

* **Điểm UCT của Lựa chọn 1 (Nước đi có vẻ tốt):**  
  $UC{T}_{1}=\frac{7}{10}+1.41\times \sqrt{\frac{\ln 21}{10}}=0.70+1.41\times \sqrt{\frac{3.04}{10}}=0.70+0.77=1.47$  
* **Điểm UCT của Lựa chọn 3 (Nước đi mới thử 1 lần và thua):**  
  $UC{T}_{3}=\frac{0}{1}+1.41\times \sqrt{\frac{\ln 21}{1}}=0.00+1.41\times \sqrt{3.04}=0.00+2.45=2.45$

  **Kết quả bất ngờ:** Điểm $UC{T}_{3}$ ($2.45$) lớn hơn $UC{T}_{1}$ ($1.47$). Máy tính sẽ chọn **Lựa chọn 3** để đi tiếp và mô phỏng tiếp, chứ không chọn Lựa chọn 1 dù Lựa chọn 1 có tỷ lệ thắng cao (0.70).

  **Tại sao lại thế?** Vì Lựa chọn 3 mới thử đúng 1 lần (${N}_{3}=1$). Thuật toán cho rằng: *"Có thể lần trước thua chỉ là do ăn may thôi, nước đi này mới thử 1 lần nên ta chưa biết rõ bản chất, cần phải khám phá thêm trước khi loại bỏ nó\!"*.

  Sau hàng ngàn vòng lặp như vậy, các nước đi thực sự tệ sẽ dần lộ diện (số lần thử tăng lên nhưng tỷ lệ thắng không tăng, làm điểm UCT giảm xuống), còn các nước đi tốt sẽ liên tục được củng cố. Khi hết thời gian suy nghĩ, máy tính sẽ nhìn vào cây và chọn nước đi có **số lần thử ${N}_{i}$ nhiều nhất** hoặc **tỷ lệ thắng cao nhất** để đánh ngoài đời thực.

Vì sao lại có căn bậc 2 và ln ?

Chúng được chứng minh toán học nghiêm ngặt để giải quyết bài toán Multi-Armed Bandit (Bài toán phân phối tài nguyên cho các lựa chọn rủi ro)

3. **Thực nghiệm:** khảo sát ảnh hưởng của c ∈ {0.5, 1.0, 1.4, 2.0} lên tỷ lệ thắng. Vẽ đồ thị giữa số iteration và tỷ lệ thắng.  
4. **Phân tích:** giải thích vì sao chọn nước theo N lớn nhất thay vì W/N lớn nhất.  
5. **Mở rộng:** thay rollout ngẫu nhiên bằng heuristic đơn giản và đo mức cải thiện. Rút ra bài học: đây chính là tiền thân của value network.  
6. **Mở rộng cho bài toán cờ tướng (\*)** 🡪 Xác định điểm trên 9

**Bài 2 (Bonus)**

Các bài toán thực tế có thể giải quyết bằng AI

Các nội dung có trong report:

Tóm tắt (≤ 200 từ): bài toán, phương pháp, kết quả chính có số liệu, kết luận. T

1\. Giới thiệu

Bối cảnh, mục tiêu và các câu hỏi…..

2\. Phát biểu bài toán

Định nghĩa hình thức trò chơi …..

3\. Phương pháp

3.1 Minimax \+ Alpha-Beta, hàm lượng giá.

3.2 MCTS-UCT: UCT(i) \= Wᵢ/Nᵢ \+ c·√(ln N\_p / Nᵢ).

3.3 Rollout ngẫu nhiên và rollout heuristic.

4\. Thiết lập thực nghiệm

Thử trên 2 trò chơi: Tic-tac-toe và Cờ tướng.

Môi trường, đối thủ, độ đo (tỷ lệ thắng, số nút, thời gian), số ván (≥ 50, đổi lượt đi trước), c ∈ {0.5; 1.0; 1.4; 2.0}, iteration ∈ {100 … 5000}.

5\. Kết quả

Bảng số nút Minimax vs Alpha-Beta.

Bảng thắng/hòa/thua của MCTS (3×3 và bàn 5 quân).

Đồ thị: số iteration – tỷ lệ thắng, mỗi c một đường.

Bảng W, N, W/N tại nút gốc.

So sánh rollout ngẫu nhiên và heuristic.

……

6\. Thảo luận

Trả lời từng RQ; giải thích N vs W/N; liên hệ heuristic rollout với value network; nêu hạn chế.

[image1]: <data:image/png;base64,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>
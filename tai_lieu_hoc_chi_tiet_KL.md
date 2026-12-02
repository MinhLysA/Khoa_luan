# Tài liệu học chi tiết: PS-IPPO cho quản lý tồn kho đa kho

**Đề tài:** Xây dựng mô hình học tăng cường tối ưu hóa chính sách đặt hàng lại trong quản lý tồn kho đa kho.

**Cách dùng tài liệu.** Đọc theo thứ tự từ Cấp 1 đến Cấp 6. Mỗi cấp chỉ dùng khái niệm của các cấp trước, và khi một khái niệm đã giải thích thì chỉ dẫn chiếu lại (ví dụ "xem 3.4"). Mỗi mục có 5 ý: (a) định nghĩa, (b) trực giác, (c) công thức hoặc cơ chế, (d) ví dụ tính tay, (e) khái niệm đó nằm ở đâu trong dự án. Cuối mỗi cấp có câu hỏi tự kiểm tra; tự trả lời trước rồi mới mở đáp án.

**Nguồn số liệu.** Mọi số của dự án lấy từ `rl_inventory/results/KET_QUA.txt` (sinh tự động từ `results/`), `rl_inventory/config.yaml`, code trong `rl_inventory/` và báo cáo `Report KLTN/content/C*.tex`. Số chỉ để minh hoạ luôn ghi "(ví dụ minh hoạ)". Chỗ các nguồn lệch nhau được liệt kê ở cuối tài liệu.

**Quy ước về hạt giống (seed).** Code và `KET_QUA.txt` đặt tên ba lần huấn luyện là seed 42, seed 1, seed 2. Báo cáo gọi chúng là "hạt giống 1, 2, 3" theo đúng thứ tự đó. Tài liệu này dùng tên trong code (`main_s42`, `main_s1`, `main_s2`).

| Cấp | Chủ đề | Mục |
|---|---|---|
| 1 | Nghiệp vụ tồn kho | 1.1–1.7 |
| 2 | Chính sách cổ điển và dự báo (phe đối chứng) | 2.1–2.6 |
| 3 | Học tăng cường nền tảng | 3.1–3.7 |
| 4 | Đa tác tử và kỹ thuật huấn luyện | 4.1–4.8 |
| 5 | Mô hình của dự án | 5.1–5.9 |
| 6 | Đánh giá và kết quả | 6.1–6.12 |
| — | Kết quả chính · 20 câu hỏi có thể bị hỏi · Chỗ các nguồn lệch nhau | cuối tài liệu |

---

## Cấp 1 — Nghiệp vụ tồn kho

### 1.1 Tồn kho, đặt hàng lại, thời gian giao hàng (*inventory, replenishment, lead time*)

**(a) Định nghĩa.** Tồn kho là lượng hàng đang nằm trong kho. Đặt hàng lại là quyết định mua thêm hàng từ nhà cung cấp. Thời gian giao hàng là số ngày từ lúc đặt tới lúc hàng về kho. Hàng đã đặt nhưng chưa về gọi là hàng đang về (*pipeline*); tồn kho cộng hàng đang về gọi là vị thế tồn kho (*inventory position*).

**(b) Trực giác.** Cửa hàng tạp hoá đặt nước ngọt hôm thứ Hai, thứ Tư mới nhận. Trong hai ngày đó vẫn phải bán bằng hàng có sẵn. Nếu chỉ nhìn tồn kho mà quên hàng đang về, chủ cửa hàng sẽ đặt trùng.

**(c) Cơ chế.** Mỗi ngày $t$: nhận hàng đến hạn → bán $\min(I_t, D_t)$ → phần nhu cầu không đáp ứng được bị mất (*lost sales*, khách không chờ). Vị thế tồn kho $\text{IP}_t = I_t + \sum(\text{hàng đang về})$, trong đó $I_t$ là tồn kho và $D_t$ là nhu cầu ngày $t$.

**(d) Ví dụ (ví dụ minh hoạ).** Tồn 10, đang về 5 (về ngày mai), nhu cầu hôm nay 12. Bán 10, mất 2, tồn cuối ngày 0. Vị thế tồn kho đầu ngày là 10 + 5 = 15.

**(e) Trong dự án.** `env/inventory_env.py`, hàm `step`: bước B2 nhận hàng từ `pipeline_orders[0]`, bước B4 bán `sold = min(inventory, demand)`. Thời gian giao hàng ngẫu nhiên $L \sim \text{Uniform}\{1,2,3\}$ ngày (`lead_time_min: 1`, `lead_time_max: 3` trong `config.yaml`), bốc riêng cho từng đơn. Hàng đang về lưu thành ma trận 3 hàng (3 ngày) × 300 cặp.

### 1.2 Bốn thành phần chi phí (*holding, stockout, ordering, overflow cost*)

**(a) Định nghĩa.** Chi phí vận hành gồm: lưu kho (giữ hàng tốn tiền), thiếu hàng (mất doanh thu khi hết hàng), đặt hàng (chi phí cố định mỗi lần đặt), tràn kho (hàng về nhưng kho hết chỗ).

**(b) Trực giác.** Giữ nhiều hàng thì tốn lưu kho và dễ tràn kho. Giữ ít thì hay hết hàng. Đặt thường xuyên lô nhỏ thì tốn phí đặt hàng. Bài toán tồn kho là cân bằng ba lực kéo này.

**(c) Công thức.** Chi phí của một cặp trong một ngày:
$C_t^{(i)} = c_{lk} I_t^{(i)+} + c_{th} U_t^{(i)} + c_{dh}\mathbf{1}(a_i^t>0) + p_{tk} O_t^{(i)}$,
với $I^+$ là tồn kho dương, $U$ là lượng nhu cầu không đáp ứng, $\mathbf{1}(a>0)$ bằng 1 nếu có đặt hàng, $O$ là lượng hàng bị từ chối vì tràn kho.

**(d) Ví dụ (ví dụ minh hoạ).** Một ngày: tồn 8, thiếu 2, có đặt hàng, tràn 0. Với đơn giá của dự án: $1\cdot 8 + 10\cdot 2 + 5\cdot 1 + 5\cdot 0 = 33$.

**(e) Trong dự án.** Đơn giá trong `config.yaml`: `cp_lk: 1.0`, `cp_th: 10.0`, `cp_dh: 5.0`, `pt_tk: 5.0`. Hàm `_calculate_reward` trong `env/inventory_env.py` tính 4 khoản. M5 không có giá vốn hay phí kho nên đây là giả định của đề tài; điều quyết định hành vi là tỷ lệ: thiếu 1 đơn vị tốn bằng giữ 1 đơn vị trong 10 ngày. Chi phí tính bằng "đơn vị mô phỏng", không phải đô la. Độ nhạy theo đơn giá được kiểm tra ở 6.10.

### 1.3 Tỷ lệ đáp ứng và mục tiêu 85% (*fill rate, service level*)

**(a) Định nghĩa.** Tỷ lệ đáp ứng là phần trăm nhu cầu được bán ngay từ hàng có sẵn.

**(b) Trực giác.** 100 khách hỏi mua, 90 người mua được thì tỷ lệ đáp ứng 90%. Đây là "mức phục vụ" khách hàng.

**(c) Công thức.** $\text{FR} = 1 - \dfrac{\sum U_t}{\sum D_t}$. Có ba thước đo mức phục vụ: $\alpha$ (xác suất không hết hàng trong một chu kỳ), $\beta$ (tỷ lệ đáp ứng, dự án dùng cái này), $\gamma$ (tỷ lệ thời gian còn hàng).

**(d) Ví dụ (ví dụ minh hoạ).** Cửa sổ 30 ngày, tổng nhu cầu 300, tổng thiếu 45: $\text{FR} = 1 - 45/300 = 85\%$, vừa chạm ngưỡng.

**(e) Trong dự án.** `muc_dv: 0.85` và `fill_rate_window: 30` trong `config.yaml`. Môi trường tính tỷ lệ đáp ứng trên cửa sổ trượt 30 ngày cho từng cặp (`fill_rate_per_pair`), dùng làm quan sát và để tính phạt. Khi báo cáo kết quả, tỷ lệ đáp ứng tính trên cả lần đánh giá và toàn hệ thống (có trọng số theo nhu cầu). Lưu ý: mục tiêu 85% chỉ được đáp ứng ở cấp hệ thống; ở cấp từng cặp có 28,7% số cặp của IPPO dưới 85% (xem 6.11).

### 1.4 Sức chứa kho và từ chối nhập hàng (*warehouse capacity, overflow*)

**(a) Định nghĩa.** Mỗi kho có sức chứa hữu hạn dùng chung cho mọi mặt hàng trong kho. Hàng về vượt chỗ trống bị từ chối tại cửa nhập.

**(b) Trực giác.** Một tủ lạnh chung cho 30 loại đồ uống. Đặt quá nhiều bia thì nước ngọt về không có chỗ. Đây là lý do 30 mặt hàng trong cùng kho ảnh hưởng tới nhau.

**(c) Công thức.** Sức chứa kho $w$: $W_w = \kappa \sum_j \bar D^{(w,j)}$ với $\kappa$ ngày nhu cầu. Chỗ trống trước khi nhận hàng $F = \max(0, W_w - \sum_j I^{(j)})$. Phần bị từ chối của cặp $i$: $O^{(i)} = A^{(i)}\max\bigl(0, 1 - F / \sum_j A^{(j)}\bigr)$, với $A$ là hàng mới về. Tồn kho cũ không bị đụng tới.

**(d) Ví dụ (ví dụ minh hoạ).** Kho còn 100 chỗ, hàng về 150 (mặt hàng X 90, Y 60). Tỷ lệ từ chối $1 - 100/150 = 1/3$: X bị từ chối 30, Y bị từ chối 20.

**(e) Trong dự án.** `capacity_cover_days: 5.0` ($\kappa = 5$). Kho lớn nhất CA_3 có nhu cầu 223,0/ngày, sức chứa 1.114,6; kho nhỏ nhất WI_1 có 49,1/ngày, sức chứa 245,4 (bảng sức chứa ở `C3.tex`). Code: bước B2 trong `step` của `env/inventory_env.py` (`free_capacity`, `accept_ratio`). Lý do chọn $\kappa = 5$ (`C4.tex`): với $\kappa = 3$ mọi chính sách chỉ đạt tối đa 79,5% nên mục tiêu 85% bất khả thi; với $\kappa \ge 12$ không còn tràn kho, bài toán tách thành 300 bài toán độc lập.

### 1.5 Đánh đổi chi phí – mức phục vụ (*cost–service trade-off*)

**(a) Định nghĩa.** Muốn mức phục vụ cao hơn thì phải giữ nhiều hàng hơn, nên chi phí tăng. Hai chính sách ở hai mức phục vụ khác nhau không so chi phí trực tiếp được.

**(b) Trực giác.** Hai nhà hàng: một nhà luôn đủ món (90% khách hài lòng) nhưng đổ bỏ nhiều; một nhà hay hết món (85%) nhưng ít lãng phí. Nhà thứ hai rẻ hơn chưa chắc vì giỏi hơn, có thể chỉ vì chấp nhận phục vụ kém hơn.

**(c) Cơ chế.** Vẽ mỗi cấu hình của một chính sách thành một điểm (tỷ lệ đáp ứng, chi phí). Các điểm không bị điểm nào khác "vừa rẻ hơn vừa phục vụ cao hơn" tạo thành đường biên (*Pareto frontier*). So hai chính sách công bằng là đọc chi phí của chúng tại cùng một tỷ lệ đáp ứng (chi tiết ở 6.3).

**(d) Ví dụ (ví dụ minh hoạ).** Chính sách A: 85%, chi phí 100. Chính sách B: 90%, chi phí 102. Nếu đường biên của A cho thấy muốn đạt 90% thì A tốn 115, thì ở cùng 90%, B rẻ hơn A khoảng 11%.

**(e) Trong dự án.** Đây là ý quan trọng nhất của phần đánh giá. So trực tiếp, IPPO (90,9%) gần như ngang các chính sách cổ điển tốt nhất (85,6–87,4%). So ở cùng mức phục vụ, IPPO rẻ hơn 7,3–16,3% (6.3). Code: `scripts/compare_same_service.py`, đường biên cache ở `results/baseline_frontier.json`.

### 1.6 Hiệu ứng roi da (*bullwhip effect*)

**(a) Định nghĩa.** Hiện tượng lượng đặt hàng dao động mạnh hơn nhu cầu, làm dao động bị khuếch đại lên phía nhà cung cấp.

**(b) Trực giác.** Khách mua thêm 10% vì đợt khuyến mãi, cửa hàng hoảng và đặt thêm 50%, nhà phân phối thấy đơn tăng mạnh lại đặt thêm nữa.

**(c) Công thức.** Hệ số roi da $= \dfrac{\mathrm{Var}(\text{tổng lượng đặt theo ngày})}{\mathrm{Var}(\text{tổng nhu cầu theo ngày})}$. Lớn hơn 1 là khuếch đại.

**(d) Ví dụ (ví dụ minh hoạ).** Phương sai nhu cầu 100, phương sai lượng đặt 130 → hệ số 1,3.

**(e) Trong dự án.** Hàm `run_episode` của `scripts/evaluate.py` luôn tính chỉ số này (khoá `bullwhip`, dùng lượng đặt trước khi bị cắt), nhưng báo cáo chỉ dùng nó cho điều kiện nguồn cung chung (5.8). IPPO có hệ số 1,09 ở cả hai mức nguồn cung; ở mức chặt (s,S) 1,09, Newsvendor dự báo 1,23, EOQ 0,69. Nghĩa là lợi thế chi phí của IPPO không đến từ việc làm mượt đơn hàng.

### 1.7 Dữ liệu M5 và mạng 300 cặp (*M5 dataset, train/val/test split*)

**(a) Định nghĩa.** M5 là bộ dữ liệu doanh số bán lẻ theo ngày của Walmart (cuộc thi dự báo M5). Dự án lấy 10 cửa hàng làm 10 kho, chọn 30 mặt hàng, thành 300 cặp kho–mặt hàng, rồi chia chuỗi thời gian thành ba miền.

**(b) Trực giác.** Học trên quá khứ (huấn luyện), chọn mô hình trên giai đoạn kế tiếp (xác thực), chấm điểm trên giai đoạn cuối chưa từng đụng tới (kiểm thử), giống ôn bài, làm đề thử, rồi thi thật.

**(c) Cơ chế.** Chia theo thời gian, không trộn ngẫu nhiên, để không dùng tương lai dự đoán quá khứ. Mọi đại lượng ước lượng từ dữ liệu (nhu cầu trung bình, sức chứa, mẫu số chuẩn hoá) chỉ lấy từ miền huấn luyện.

**(d) Ví dụ (ví dụ minh hoạ).** Một mặt hàng bán 0, 0, 3, 0, 1 trong 5 ngày: nhu cầu trung bình 0,8/ngày, 3/5 số ngày bằng 0, tức nhu cầu gián đoạn (*intermittent*).

**(e) Trong dự án.**
- M5 gốc: 30.490 chuỗi (3.049 mặt hàng × 10 cửa hàng), 1.941 ngày; 95,2% số chuỗi thuộc nhóm gián đoạn hoặc gián đoạn thất thường (`C4.tex`).
- Sàng lọc: giữ mặt hàng có nhu cầu ≥ 0,2/ngày ở ≥ 80% số cửa hàng (1.762 mặt hàng), chọn 30 mặt hàng phân tầng theo 3 ngành hàng. Tập thực nghiệm: nhu cầu trung bình 3,24/ngày, 57,4% số ngày bằng 0.
- Ba miền (`split_day: 1050`, `val_day: 1450`): huấn luyện ngày [0, 1050) = 29/01/2011–13/12/2013; xác thực [1050, 1450) = 400 ngày; kiểm thử [1450, 1941) = 491 ngày, 18/01/2015–22/05/2016.
- Dữ liệu gốc: `rl_inventory/data/raw/` (`calendar.csv`, `sales_train_evaluation.csv`, `sell_prices.csv`); đã xử lý: `data/processed/`; script `scripts/data_preprocessing.py` (lệnh `py -3.12 run.py data`).
- Hạn chế: M5 ghi doanh số chứ không ghi nhu cầu thật, ngày hết hàng thì doanh số thấp hơn nhu cầu. Kịch bản nhu cầu +20% (6.8) là phép thử gần nhất với sai lệch này.

### Câu hỏi tự kiểm tra — Cấp 1

1. Vị thế tồn kho khác tồn kho ở chỗ nào, và vì sao chính sách đặt hàng phải nhìn vị thế tồn kho?
   <details><summary>Đáp án</summary>Vị thế tồn kho = tồn kho + hàng đang về. Nếu chỉ nhìn tồn kho, chính sách sẽ đặt trùng cho phần hàng sắp về.</details>
2. Kể bốn thành phần chi phí vận hành và đơn giá dự án dùng.
   <details><summary>Đáp án</summary>Lưu kho 1,0/đơn vị/ngày; thiếu hàng 10,0/đơn vị; đặt hàng 5,0/lần; tràn kho 5,0/đơn vị.</details>
3. Tỷ lệ đáp ứng của dự án là thước đo α, β hay γ?
   <details><summary>Đáp án</summary>β: tỷ lệ nhu cầu được đáp ứng ngay từ hàng có sẵn.</details>
4. Vì sao sức chứa chọn κ = 5 ngày mà không phải 3 hay 12?
   <details><summary>Đáp án</summary>κ = 3 thì không chính sách nào đạt 85% (tối đa 79,5%). κ ≥ 12 thì không còn tràn kho, các mặt hàng hết tranh chỗ, bài toán thành 300 bài toán độc lập. κ = 5 vừa khả thi vừa ràng buộc.</details>
5. Kho còn 60 chỗ, hàng về 100 (A 70, B 30). Mỗi mặt hàng bị từ chối bao nhiêu?
   <details><summary>Đáp án</summary>Tỷ lệ từ chối 1 − 60/100 = 0,4: A bị từ chối 28, B bị từ chối 12. Tồn kho cũ không đổi.</details>
6. Vì sao không được so chi phí trực tiếp giữa chính sách 85% và chính sách 91%?
   <details><summary>Đáp án</summary>Mức phục vụ cao hơn đòi hỏi giữ nhiều hàng hơn; phải so tại cùng mức phục vụ (trên đường biên).</details>
7. Ba miền dữ liệu dài bao nhiêu ngày và mỗi miền dùng để làm gì?
   <details><summary>Đáp án</summary>Huấn luyện 1.050 ngày (học), xác thực 400 ngày (chọn mô hình, tinh chỉnh đối chứng), kiểm thử 491 ngày (chỉ báo cáo).</details>

---

## Cấp 2 — Chính sách cổ điển và dự báo (phe đối chứng)

Các chính sách dưới đây đều tính từ thống kê của lịch sử nhu cầu 7 ngày gần nhất (`BasePolicy._stats` trong `baselines/traditional_policies.py`): trung bình $\mu$ và độ lệch chuẩn $\sigma$ của nhu cầu ngày. Lượng đặt của mọi phương pháp, kể cả IPPO, được làm tròn về 1 trong 6 mức đặt (xem 5.3) qua `env.qty_to_action`.

### 2.1 Lượng đặt hàng kinh tế (*Economic Order Quantity, EOQ*)

**(a) Định nghĩa.** Công thức cho lượng đặt mỗi lần sao cho tổng phí đặt hàng và phí lưu kho nhỏ nhất, giả định nhu cầu đều.

**(b) Trực giác.** Đặt một lần thật nhiều thì ít phí đặt nhưng tốn chỗ; đặt nhiều lần ít một thì ngược lại. EOQ là điểm cân bằng.

**(c) Công thức.** $Q^* = \sqrt{2 D c_{dh} / c_{lk}}$, với $D$ là nhu cầu (trong code là nhu cầu trung bình ngày $\mu$). Code đặt $Q = q_{\text{factor}} \cdot Q^*$ khi vị thế tồn kho $\le$ điểm đặt lại $\text{ROP} = \mu \cdot L$.

**(d) Ví dụ (ví dụ minh hoạ).** $\mu = 10$, $c_{dh} = 5$, $c_{lk} = 1$: $Q^* = \sqrt{2\cdot 10\cdot 5/1} = 10$. Với $L = 4$, ROP = 40: khi vị thế tồn kho ≤ 40 thì đặt 10 (nhân $q_{\text{factor}}$).

**(e) Trong dự án.** `EOQPolicy`. Tham số đã tinh chỉnh (`results/baseline_params.json`): `q_factor = 3.0`, `lead_time = 4.0`. EOQ là đối chứng yếu nhất: chi phí 2.500.198, tràn kho 291.533 (chiếm 11,7% chi phí) vì lô to không xét sức chứa.

### 2.2 Chính sách (s, S) (*reorder point / order-up-to level*)

**(a) Định nghĩa.** Khi vị thế tồn kho xuống dưới ngưỡng $s$ thì đặt hàng để nâng lên mức $S$.

**(b) Trực giác.** "Còn dưới 2 thùng thì gọi nhà cung cấp mang tới cho đủ 6 thùng."

**(c) Công thức (theo code).** $\mu_L = \mu L$, $\sigma_L = \sigma\sqrt{L}$, $s = \mu_L + z\sigma_L$ với $z = \Phi^{-1}(\alpha)$ ($\Phi^{-1}$ là hàm phân vị của phân phối chuẩn, $\alpha$ là mức phục vụ mong muốn), $S = s + q_{\text{factor}}\cdot\text{EOQ}$. Đặt $S - \text{IP}$ nếu $\text{IP} \le s$.

**(d) Ví dụ (ví dụ minh hoạ).** $\mu = 4$, $\sigma = 2$, $L = 3$, $\alpha = 0{,}70$ ($z \approx 0{,}52$): $\mu_L = 12$, $\sigma_L \approx 3{,}46$, $s \approx 13{,}8$. EOQ $= \sqrt{2\cdot4\cdot5} \approx 6{,}3$, $S \approx 20{,}1$. Nếu IP = 10 thì đặt khoảng 10.

**(e) Trong dự án.** `SsPolicy`. Tham số chung: `service_level = 0.7`, `q_factor = 1.0`, `lead_time = 3.0`. Chi phí 2.091.665, tỷ lệ đáp ứng 86,2%. Scarf (1960) chứng minh (s,S) tối ưu cho một kho, có backorder; bài toán ở đây là mất đơn và có sức chứa chung nên không còn bảo đảm tối ưu.

### 2.3 Newsvendor và tỷ lệ tới hạn (*critical ratio*)

**(a) Định nghĩa.** Mô hình "người bán báo": chọn lượng hàng sao cho xác suất đủ hàng bằng tỷ lệ tới hạn $CR = c_{th}/(c_{th}+c_{lk})$.

**(b) Trực giác.** Thiếu một tờ báo mất 10, thừa một tờ mất 1, nên nên mang dư: chấp nhận thừa để ít khi thiếu.

**(c) Công thức (theo code).** $S^* = \mu_L + z_{CR}\sigma_L$ với $z_{CR} = \Phi^{-1}(CR)$; đặt $\max(0, S^* - \text{IP})$ mỗi ngày (không có ngưỡng $s$).

**(d) Ví dụ (ví dụ minh hoạ).** CR lý thuyết $= 10/11 \approx 0{,}909$, $z \approx 1{,}33$. Với $\mu_L = 12$, $\sigma_L = 3{,}46$: $S^* \approx 16{,}6$.

**(e) Trong dự án.** `NewsvendorPolicy`, tham số `cr_override` thay CR lý thuyết. Giá trị tinh chỉnh: CR = 0,60, L = 4,0, thấp hơn nhiều 0,909. Lý do (`C4.tex`): CR là mức phục vụ chu kỳ α của bài toán một kỳ, còn môi trường ở đây nhiều kỳ, có hàng đang về, có sức chứa, và tiêu chí chọn "rẻ nhất trong các cấu hình đạt 85%" đẩy tham số sát ngưỡng.

### 2.4 Mức đặt mục tiêu và hệ số an toàn (*base-stock / order-up-to, safety factor z*)

**(a) Định nghĩa.** Đặt hàng để đưa vị thế tồn kho lên mức $S$ = nhu cầu dự kiến trong thời gian chờ + tồn kho an toàn. Hệ số an toàn $z$ quyết định giữ thêm bao nhiêu lần độ lệch chuẩn.

**(b) Trực giác.** $z = 0$: chỉ đủ cho nhu cầu trung bình. $z$ lớn: giữ thêm hàng phòng khi nhu cầu cao bất ngờ.

**(c) Công thức.** $q_t = \max(0, S_t - \text{IP}_t)$, $S_t = \hat\mu_{t:t+L} + z\hat\sigma_t\sqrt{L+1}$, với $\hat\mu_{t:t+L}$ là tổng nhu cầu (dự báo) trong $L+1$ ngày tới và $\hat\sigma_t$ là độ lệch chuẩn sai số dự báo một ngày.

**(d) Ví dụ (ví dụ minh hoạ).** Dự báo tổng 4 ngày tới là 20, $\hat\sigma = 2$, $L = 3$, $z = 0{,}4$: $S = 20 + 0{,}4\cdot2\cdot2 = 21{,}6$. IP = 15 → đặt 6,6 (rồi làm tròn về mức gần nhất).

**(e) Trong dự án.** Công thức này dùng ở hai nơi: chính sách Newsvendor dự báo (2.5) và biến thể IPPO chọn $z$ (5.7, lớp `BaseStockActions`). Khi $z$ cố định cho mọi cặp, biến thể IPPO trùng Newsvendor dự báo; phần RL học là chọn $z$ theo từng cặp, từng ngày.

### 2.5 Dự báo rồi tối ưu: LightGBM và RMSSE (*predict-then-optimize*)

**(a) Định nghĩa.** Bước 1 dự báo nhu cầu, bước 2 đưa dự báo vào công thức mức đặt mục tiêu (2.4). LightGBM là mô hình cây tăng cường gradient; RMSSE là độ đo sai số đã chuẩn hoá để so được giữa các chuỗi có quy mô khác nhau.

**(b) Trực giác.** Thay vì đoán nhu cầu bằng trung bình 7 ngày qua, dùng một mô hình học từ lịch, giá và lịch sử để đoán 3 ngày tới, rồi đặt hàng theo dự đoán đó.

**(c) Công thức.** LightGBM xây lần lượt nhiều cây quyết định, cây sau học phần sai của các cây trước. RMSSE:
$\text{RMSSE} = \sqrt{\dfrac{\frac1h\sum_{t=n+1}^{n+h}(D_t-\hat D_t)^2}{\frac1{n-1}\sum_{t=2}^{n}(D_t-D_{t-1})^2}}$, mẫu số là sai số của cách dự báo "hôm nay bằng hôm qua" trên miền huấn luyện. RMSSE < 1 nghĩa là tốt hơn cách đơn giản đó.

**(d) Ví dụ (ví dụ minh hoạ).** Sai số bình phương trung bình của mô hình 4, của cách "hôm nay = hôm qua" 9: RMSSE $= \sqrt{4/9} \approx 0{,}67$.

**(e) Trong dự án.**
- `scripts/forecast_demand.py`: một mô hình LightGBM chung cho 300 cặp, dự báo ngày $t, t+1, t+2$; đặc trưng gồm nhu cầu trễ 1/7/14/28 ngày, trung bình 7 và 28 ngày, tỷ lệ giá, lịch, mã kho, mã mặt hàng. Hàm mất mát chọn trên miền xác thực: `tweedie`, `num_leaves: 31`.
- Chống rò rỉ: dự báo ngày $t$ chỉ dùng dữ liệu đến $t-1$; miền huấn luyện được dự báo ngoài mẫu theo khối (file `forecast_train_oof.npy`).
- RMSSE trên miền kiểm thử: toàn bộ 0,869 (cách dự báo ngây thơ theo mùa: 1,187); theo nhóm từ 1,085 (rất thấp) đến 0,613 (cao).
- Chính sách đối chứng `ForecastNewsvendor` ("Newsvendor dự báo", NV-DB): CR = 0,5, L = 3,0. Đây là đối chứng mạnh nhất: chi phí 1.892.876, tỷ lệ đáp ứng 85,5%.

### 2.6 Tinh chỉnh bằng lưới và các biến thể -N, -K (*grid search, per-group, capacity-aware*)

**(a) Định nghĩa.** Tinh chỉnh là thử nhiều bộ tham số và chọn bộ tốt nhất theo một tiêu chí. Biến thể -N dùng bộ tham số riêng cho từng nhóm quy mô nhu cầu; -K là (s,S) có cắt lượng đặt theo chỗ trống của kho.

**(b) Trực giác.** Muốn so công bằng với mô hình học máy, phe đối chứng cũng phải được "luyện" tốt nhất có thể, nếu không hội đồng sẽ nói đối chứng bị làm yếu.

**(c) Cơ chế.**
- Tiêu chí chọn (giống chọn mô hình IPPO): trên miền xác thực, lấy cấu hình có chi phí thấp nhất trong các cấu hình đạt tỷ lệ đáp ứng ≥ 85%; nếu không có cấu hình nào đạt thì lấy cấu hình có tỷ lệ đáp ứng cao nhất.
- Nhóm quy mô (`DEMAND_GROUP_EDGES = [0.5, 2.0, 10.0]`): rất thấp < 0,5; thấp 0,5–2; trung bình 2–10; cao ≥ 10 đơn vị/ngày.
- (s,S)-K: $q_i' = q_i\cdot\text{clip}\bigl((\rho W_w - \sum_{j\in w}\text{IP}^{(j)}) / \sum_{j\in w} q_j,\ 0,\ 1\bigr)$, $\rho$ là hệ số giới hạn (trong code là `kappa`).

**(d) Ví dụ (ví dụ minh hoạ).** Kho sức chứa 100, $\rho = 1{,}2$, tổng vị thế tồn kho 100, (s,S) muốn đặt tổng 40: chỗ còn $120 - 100 = 20$, hệ số $20/40 = 0{,}5$, mọi mặt hàng trong kho chỉ được đặt một nửa.

**(e) Trong dự án.** `scripts/tune_baselines.py` (lưới `CR_LUOI = [0.30, ..., 0.99]`), cờ `--per_group` cho bản theo nhóm; kết quả ở `results/baseline_params.json` và `baseline_params_group.json`. (s,S)-K chọn `kappa = 1.2`. Newsvendor-N chọn CR = 0,40 / 0,75 / 0,85 / 0,60 cho 4 nhóm. Ba bản theo nhóm đạt 85,0–85,3% trên miền xác thực, tức bị đẩy sát ranh giới ràng buộc. Lý do có -K: IPPO thấy mức đầy của kho còn (s,S) thì không; -K kiểm tra lợi thế của IPPO có chỉ do thông tin sức chứa hay không.

### Câu hỏi tự kiểm tra — Cấp 2

1. Tính EOQ khi μ = 20, c_dh = 5, c_lk = 1.
   <details><summary>Đáp án</summary>√(2·20·5/1) = √200 ≈ 14,1.</details>
2. (s,S) và Newsvendor trong code khác nhau ở điểm nào?
   <details><summary>Đáp án</summary>(s,S) chỉ đặt khi IP ≤ s và đặt lên S = s + q·EOQ; Newsvendor đặt mỗi ngày lên S* = μ_L + z_CR·σ_L, không có ngưỡng.</details>
3. Vì sao CR tinh chỉnh (0,60) thấp hơn CR lý thuyết (0,909)?
   <details><summary>Đáp án</summary>CR lý thuyết là mức α cho bài toán một kỳ; môi trường nhiều kỳ, có hàng đang về, sức chứa, và tiêu chí chọn rẻ nhất trong các cấu hình đạt 85% đẩy tham số sát ngưỡng.</details>
4. Trong công thức mức đặt mục tiêu, z điều khiển cái gì?
   <details><summary>Đáp án</summary>Lượng tồn kho an toàn: số lần độ lệch chuẩn sai số giữ thêm ngoài nhu cầu dự kiến.</details>
5. RMSSE = 0,869 có nghĩa gì?
   <details><summary>Đáp án</summary>Sai số của LightGBM nhỏ hơn sai số của cách dự báo đơn giản dùng làm mẫu số (dưới 1 là tốt hơn).</details>
6. Tiêu chí chọn tham số đối chứng là gì, và vì sao phải giống tiêu chí chọn IPPO?
   <details><summary>Đáp án</summary>Rẻ nhất trên miền xác thực trong các cấu hình đạt ≥ 85% (không có thì lấy fill cao nhất). Giống nhau để so sánh công bằng.</details>
7. Bản -K được thêm vào để trả lời câu hỏi gì?
   <details><summary>Đáp án</summary>Lợi thế của IPPO có phải chỉ do IPPO biết thông tin sức chứa kho hay không.</details>

---

## Cấp 3 — Học tăng cường nền tảng

### 3.1 Tác tử, môi trường, quan sát, hành động, phần thưởng (*agent, environment, observation, action, reward*)

**(a) Định nghĩa.** Học tăng cường (*reinforcement learning*, RL) là cách học bằng thử–sai: tác tử nhìn quan sát, chọn hành động, môi trường trả về phần thưởng và trạng thái mới; tác tử học cách chọn hành động để tổng phần thưởng về lâu dài lớn nhất.

**(b) Trực giác.** Nhân viên mới phụ trách đặt hàng: không ai đưa đáp án đúng cho từng ngày, chỉ có báo cáo chi phí cuối ngày. Làm lâu thì rút ra kinh nghiệm "kho sắp hết mà sắp cuối tuần thì đặt nhiều".

**(c) Cơ chế.** Vòng lặp mỗi bước: quan sát $o_t$ → hành động $a_t$ → phần thưởng $r_t$ và quan sát $o_{t+1}$. Không cần nhãn hành động đúng như học có giám sát.

**(d) Ví dụ (ví dụ minh hoạ).** Ngày 1: thấy tồn 2, đặt mức 3, chi phí ngày 15 → phần thưởng −15. Ngày 2: thấy tồn 9, không đặt, chi phí 9 → phần thưởng −9.

**(e) Trong dự án.** Một bước = một ngày, một tập (*episode*) = 365 ngày (`episode_length: 365`). Tác tử là một cặp kho–mặt hàng (5.1), quan sát 44 chiều (5.2), hành động 1 trong 6 mức đặt (5.3), phần thưởng = −(chi phí + phạt) của cặp đó, đã chuẩn hoá (5.4). Phần thưởng luôn ≤ 0; tiến về 0 nghĩa là chi phí giảm.

### 3.2 Quá trình quyết định Markov (*Markov Decision Process, MDP*)

**(a) Định nghĩa.** Mô hình toán của bài toán ra quyết định tuần tự, gồm bộ năm $(S, A, P, R, \gamma)$. Tính Markov nghĩa là trạng thái hiện tại đã chứa đủ thông tin để quyết định, không cần nhớ thêm quá khứ.

**(b) Trực giác.** Muốn quyết định đặt hàng thì cần biết tồn kho, hàng đang về và nhu cầu gần đây. Nếu thiếu "hàng đang về" thì quan sát không còn Markov: hai tình huống trông giống nhau nhưng tương lai khác nhau.

**(c) Công thức.** $S$ không gian trạng thái, $A$ không gian hành động, $P(s'\mid s,a)$ xác suất chuyển, $R(s,a)$ phần thưởng, $\gamma\in[0,1)$ hệ số chiết khấu. Mục tiêu: $\pi^* = \arg\max_\pi \mathbb{E}_\pi\bigl[\sum_t \gamma^t R(s_t,a_t)\bigr]$.

**(d) Ví dụ (ví dụ minh hoạ).** Tồn 5, đặt 4, $L$ ngẫu nhiên 1–3 ngày: trạng thái ngày mai phụ thuộc $L$ được bốc và nhu cầu, nên $P$ là một phân phối chứ không phải một giá trị.

**(e) Trong dự án.** Hai nguồn ngẫu nhiên của môi trường: thời gian giao hàng $L$ và nhu cầu thật của M5. Lý do dùng RL thay quy hoạch động (`C2.tex`): quan sát liên tục 44 chiều, 300 tác tử, phân phối nhu cầu M5 không có dạng đóng. Lý do quan sát có hai tín hiệu cấp kho (mức đầy, tỷ trọng): phạt tràn kho phụ thuộc tổng tồn kho cả kho, thiếu hai tín hiệu này thì tác tử bị phạt vì một đại lượng nó không thấy (vi phạm tính Markov).

### 3.3 Chính sách, hàm giá trị, chiết khấu, phương trình Bellman (*policy, value function, discount, Bellman equation*)

**(a) Định nghĩa.** Chính sách $\pi(a\mid s)$ là quy tắc chọn hành động. Hàm giá trị $V^\pi(s)$ là tổng phần thưởng kỳ vọng (có chiết khấu) khi bắt đầu ở $s$ và đi theo $\pi$. Hệ số chiết khấu $\gamma$ làm phần thưởng xa có trọng số nhỏ hơn.

**(b) Trực giác.** $V$ giống "đánh giá tình hình": kho đang ở trạng thái này thì từ nay về sau sẽ tốn khoảng bao nhiêu.

**(c) Công thức.** Bellman: $V^\pi(s) = \mathbb{E}_\pi[R(s,a) + \gamma V^\pi(s')]$. Tầm nhìn hiệu dụng khoảng $1/(1-\gamma)$ bước.

**(d) Ví dụ (ví dụ minh hoạ).** Phần thưởng ngày mai −10, $V$ của trạng thái ngày mai −500, $\gamma = 0{,}99$: $V(\text{hôm nay}) \approx -10 + 0{,}99\cdot(-500) = -505$.

**(e) Trong dự án.** `gamma: 0.99` → tầm nhìn khoảng 100 ngày, dài hơn nhiều thời gian giao hàng 1–3 ngày. Actor là mạng chính sách $\pi_\theta$, Critic là mạng ước lượng $V_\phi$ (3.5).

### 3.4 Lợi thế và GAE (*advantage, Generalized Advantage Estimation*)

**(a) Định nghĩa.** Lợi thế $A(s,a)$ đo hành động $a$ tốt hơn hay kém hơn mức trung bình của chính sách ở trạng thái $s$. GAE là cách ước lượng lợi thế bằng tổng có trọng số các sai số một bước.

**(b) Trực giác.** Không cần biết hành động "đúng"; chỉ cần biết hôm nay đặt mức 3 thì kết quả tốt hơn hay kém hơn mức kỳ vọng. Tốt hơn thì tăng xác suất chọn lại.

**(c) Công thức.** Sai số TD: $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$. GAE: $\hat A_t = \sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$. $\lambda = 0$: chỉ nhìn một bước (chệch nhiều, phương sai thấp); $\lambda = 1$: nhìn tới cuối (không chệch, phương sai cao).

**(d) Ví dụ (ví dụ minh hoạ).** $\gamma = 0{,}99$, $\lambda = 0{,}95$, $\delta_t = 2$, $\delta_{t+1} = -1$, dừng ở đó: $\hat A_t = 2 + 0{,}9405\cdot(-1) \approx 1{,}06 > 0$ → hành động tại $t$ tốt hơn kỳ vọng.

**(e) Trong dự án.** `gae_lambda: 0.95`. Hàm `compute_gae` trong `agents/rollout_buffer.py` tính GAE riêng cho từng cặp trong 300 cặp; ở bước cuối tập bị cắt vì hết 365 ngày, $V(s_{t+1})$ vẫn được bootstrap (`next_value`). Sau đó lợi thế được chuẩn hoá theo trung bình và độ lệch chuẩn của từng cặp (`normalize_adv_per_pair: true`).

### 3.5 Mạng nơ-ron MLP và kiến trúc Actor–Critic (*multilayer perceptron, actor–critic*)

**(a) Định nghĩa.** MLP là mạng gồm các lớp tuyến tính nối với hàm kích hoạt phi tuyến. Actor–Critic dùng hai mạng: Actor xuất xác suất các hành động, Critic xuất giá trị $V$.

**(b) Trực giác.** Actor là người ra quyết định, Critic là người chấm "tình hình này tốt hay xấu" để Actor biết mình làm tốt hơn hay kém hơn kỳ vọng (3.4).

**(c) Cơ chế.** Actor: 44 → 128 → 128 → 6 logit, kích hoạt Tanh, softmax ra xác suất 6 mức đặt. Critic: 44 → 128 → 128 → 1. Khởi tạo trực giao, hệ số $\sqrt2$ cho lớp ẩn, 0,01 cho lớp ra của Actor, 1,0 cho lớp ra của Critic.

**(d) Ví dụ (ví dụ minh hoạ).** Logit $(0, 1, 2, 0, 0, 0)$ qua softmax: $e^0, e^1, e^2,\dots$ chia tổng ($\approx 14{,}11$) ≈ $(0{,}07; 0{,}19; 0{,}52; 0{,}07; 0{,}07; 0{,}07)$ → mức 2 được chọn nhiều nhất. Khi đánh giá, tác tử chọn luôn hành động có xác suất cao nhất (tất định).

**(e) Trong dự án.** `agents/ppo_agent.py`: hàm `_mlp`, lớp `SharedActorCriticNetwork`; `hidden_dim: 128`. Hai mạng tách rời, mỗi mạng có bộ tối ưu Adam riêng (xem 4.7 vì sao).

### 3.6 PPO (*Proximal Policy Optimization*)

**(a) Định nghĩa.** Thuật toán cập nhật chính sách theo hướng tăng lợi thế, nhưng giới hạn mỗi lần cập nhật không làm chính sách thay đổi quá nhiều.

**(b) Trực giác.** Học từ kinh nghiệm hôm qua nhưng không "quay xe" đột ngột: mỗi lần chỉ điều chỉnh vừa phải để không phá hỏng những gì đã học.

**(c) Công thức.** Tỷ số $r_t(\theta) = \pi_\theta(a_t\mid s_t)/\pi_{\theta_\text{old}}(a_t\mid s_t)$.
$L^\text{CLIP} = \mathbb{E}_t\bigl[\min(r_t\hat A_t,\ \text{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat A_t)\bigr]$.
Thêm thưởng entropy (khuyến khích còn thăm dò) và dừng sớm khi độ lệch KL giữa chính sách mới và cũ vượt ngưỡng. Entropy của phân phối đều trên 6 hành động là $\ln 6 \approx 1{,}79$.

**(d) Ví dụ (ví dụ minh hoạ).** $\epsilon = 0{,}2$, $\hat A = 1$, chính sách mới tăng xác suất hành động từ 0,30 lên 0,45 ($r = 1{,}5$): phần mục tiêu bị cắt ở $1{,}2\cdot1 = 1{,}2$, nên không có động lực đẩy xác suất lên thêm trong vòng cập nhật này.

**(e) Trong dự án.** `clip_eps: 0.2`; `ppo_epochs: 4`; `target_kl: 0.02` (dừng sớm khi KL trung bình > 1,5 × 0,02); `ent_coef: 0.02` giảm dần về `ent_coef_end: 0.002`; `lr_actor: 3e-4`, `lr_critic: 1e-3`, giảm tuyến tính; `max_grad_norm: 0.5`. Hàm `PPOAgent.update`. Entropy của `main_s42` giảm từ 1,779 (gần ln 6) xuống mức 0,128 (trung bình 100 tập cuối, `KET_QUA.txt` mục 7).

### 3.7 Gymnasium và PyTorch (*environment API, deep learning framework*)

**(a) Định nghĩa.** Gymnasium là chuẩn giao diện cho môi trường RL (hai hàm `reset` và `step`). PyTorch là thư viện mạng nơ-ron và tính đạo hàm tự động.

**(b) Trực giác.** Gymnasium giống "ổ cắm chuẩn": môi trường nào viết đúng chuẩn thì thuật toán nào cũng cắm vào được.

**(c) Cơ chế.**
```python
obs, info = env.reset(seed=0)                 # obs: mảng (300, 44)
obs, reward, terminated, truncated, info = env.step(action)  # action: 300 số trong 0..5
```
PyTorch tính gradient của hàm mất mát theo trọng số, rồi Adam cập nhật trọng số.

**(d) Ví dụ (chạy thử từng bước).** Trong `rl_inventory`, chạy `py -3.12 -m pytest tests/test_env.py -q` để thấy các kiểm thử của môi trường (bảo toàn hàng hoá, sức chứa, bảng mức đặt...).

**(e) Trong dự án.** `MultiWarehouseInventoryEnv(gym.Env)` trong `env/inventory_env.py`, vector hoá: một lần `step` xử lý cả 300 cặp. Nhóm tự viết môi trường vì OR-Gym và MABIM không hỗ trợ đủ cấu hình (10 kho song song, sức chứa chung cho 30 mặt hàng, phạt tỷ lệ đáp ứng trên cửa sổ trượt). Thư viện: `rl_inventory/requirements.txt`. Huấn luyện trên GPU RTX 3050 Laptop (README).

### Câu hỏi tự kiểm tra — Cấp 3

1. RL khác học có giám sát ở điểm nào, và vì sao bài toán tồn kho không dùng học có giám sát?
   <details><summary>Đáp án</summary>RL không có nhãn hành động đúng, chỉ có phần thưởng sau khi hành động. Bài toán tồn kho không có "lượng đặt đúng" cho từng ngày, quyết định lại có hệ quả trễ.</details>
2. γ = 0,99 ứng với tầm nhìn khoảng bao nhiêu ngày?
   <details><summary>Đáp án</summary>Khoảng 1/(1−γ) = 100 ngày.</details>
3. Lợi thế dương nghĩa là gì?
   <details><summary>Đáp án</summary>Hành động đó cho kết quả tốt hơn mức kỳ vọng của chính sách ở trạng thái đó; PPO sẽ tăng xác suất chọn nó.</details>
4. λ của GAE điều khiển đánh đổi nào?
   <details><summary>Đáp án</summary>Độ chệch và phương sai: λ nhỏ chệch nhiều, phương sai thấp; λ lớn ít chệch, phương sai cao. Dự án dùng 0,95.</details>
5. Phép cắt của PPO ngăn điều gì?
   <details><summary>Đáp án</summary>Ngăn một lần cập nhật làm tỷ số xác suất mới/cũ vượt khoảng [1−ε, 1+ε], tránh phá hỏng chính sách.</details>
6. Entropy 1,779 lúc đầu và 0,128 lúc cuối nói gì?
   <details><summary>Đáp án</summary>Lúc đầu gần phân phối đều (ln 6 ≈ 1,79), chọn gần như ngẫu nhiên; lúc cuối chính sách đã định hình, chọn hành động khá chắc chắn.</details>
7. Actor và Critic của dự án có cấu trúc thế nào?
   <details><summary>Đáp án</summary>Hai MLP tách rời, mỗi mạng 2 lớp ẩn 128 nơ-ron, Tanh. Actor ra 6 logit, Critic ra 1 giá trị.</details>

---

## Cấp 4 — Đa tác tử và kỹ thuật huấn luyện

### 4.1 Dec-POMDP (*decentralized partially observable MDP*)

**(a) Định nghĩa.** MDP cho nhiều tác tử, mỗi tác tử chỉ thấy một phần trạng thái (quan sát cục bộ) và tự ra quyết định.

**(b) Trực giác.** 300 nhân viên, mỗi người chỉ nhìn sổ sách mặt hàng mình phụ trách ở kho mình, không ai thấy toàn bộ mạng lưới.

**(c) Công thức.** Mỗi tác tử $i$ nhận $o_i = O(s, i)$. Mục tiêu chung: $\max_\theta \mathbb{E}\bigl[\sum_t\gamma^t R_t^\text{team}\bigr]$ với $R_t^\text{team} = \sum_{i=1}^{300} r_{i,t}$. Tìm lời giải tối ưu chính xác thuộc lớp NEXP-đầy đủ nên không khả thi ở quy mô lớn.

**(d) Ví dụ (ví dụ minh hoạ).** Hai tác tử cùng kho: A thấy kho đầy 90% (qua tín hiệu cấp kho) nhưng không biết B sắp đặt bao nhiêu.

**(e) Trong dự án.** 300 tác tử, $o_i^t \in [0,1]^{44}$. Các tác tử ảnh hưởng nhau qua sức chứa kho dùng chung (1.4). `C2.tex`, `C3.tex` mục MDP đa tác tử.

### 4.2 Học độc lập và IPPO (*independent learning, Independent PPO*)

**(a) Định nghĩa.** Học độc lập: mỗi tác tử coi các tác tử khác là một phần của môi trường và chạy thuật toán một tác tử. IPPO là học độc lập dùng PPO.

**(b) Trực giác.** Mỗi nhân viên tự rút kinh nghiệm từ kết quả của chính mình, không họp bàn với nhau.

**(c) Cơ chế.** Mỗi tác tử: quyết định từ $o_i$, nhận $r_i$, GAE tính riêng từ $r_i$ và $V(o_i)$. Hạn chế lý thuyết: môi trường không dừng (*non-stationary*) vì các tác tử khác cũng đang thay đổi chính sách; thực nghiệm (de Witt và cộng sự 2020, Yu và cộng sự 2022) cho thấy IPPO vẫn hiệu quả trên nhiều bài toán hợp tác.

**(d) Ví dụ (ví dụ minh hoạ).** Tác tử A học rằng "kho đầy thì đặt ít". Khi B cũng học như vậy, kho bớt đầy, và điều A thấy thay đổi theo. Đó là tính không dừng.

**(e) Trong dự án.** "Độc lập" ở ba nghĩa (`C2.tex`): độc lập khi ra quyết định, độc lập khi tính lợi thế, nhưng **không** độc lập về tham số (dùng chung trọng số, 4.3). Lý do chọn IPPO: không cần trạng thái toàn cục, không gian hành động mỗi tác tử cố định 6 mức, đơn giản (không cần mạng trộn hay truyền thông).

### 4.3 Chia sẻ tham số (*parameter sharing, PS*)

**(a) Định nghĩa.** Mọi tác tử dùng chung một bộ trọng số mạng, nhưng mỗi tác tử đưa quan sát riêng vào nên ra quyết định riêng.

**(b) Trực giác.** 300 nhân viên học chung một cuốn "sổ tay kinh nghiệm". Ai rút ra bài học gì cũng ghi vào cuốn đó; mỗi người vẫn tra sổ theo tình huống của mình.

**(c) Cơ chế.** Mạng nhận một lô $(300, 44)$ và trả $(300, 6)$. Số tham số không tăng theo số tác tử. Khác với gộp 300 tác tử thành một: nếu gộp thì không gian hành động là $6^{300}$.

**(d) Ví dụ (ví dụ minh hoạ).** Hai cặp có cùng quan sát thì nhận cùng phân phối hành động. Cặp bán nhanh và cặp bán chậm khác nhau ở đặc trưng quy mô $\log(1+\bar D)$ nên hành động khác nhau.

**(e) Trong dự án.** Một vòng thu thập cho $1024\times300 = 307.200$ mẫu cho cùng một mạng. Đặc trưng quy mô là nhóm đặc trưng quan trọng nhất theo permutation importance (+143,6% chi phí khi xáo trộn, 6.11). Mặt trái: chính sách dùng chung hạ mức phục vụ ở nhóm bán chậm (6.7). Câu hỏi 2 kiểm tra mạng dùng chung.

### 4.4 Phần thưởng cục bộ, phần thưởng toàn cục và bài toán xác định đóng góp (*local vs global reward, credit assignment*)

**(a) Định nghĩa.** Phần thưởng cục bộ: mỗi tác tử nhận chi phí của riêng cặp mình. Phần thưởng toàn cục: mọi tác tử nhận cùng một tín hiệu là tổng của cả mạng. Bài toán xác định đóng góp là khó khăn khi tác tử không biết hành động của mình góp bao nhiêu vào kết quả chung.

**(b) Trực giác.** Cả công ty được thưởng theo doanh thu chung thì một nhân viên khó biết mình làm tốt hay không. Thưởng theo kết quả của từng người thì tín hiệu rõ hơn.

**(c) Công thức.** Cục bộ: $r_{i,t} = -(C_{i,t} + P_{i,t})$, tổng các phần thưởng cục bộ đúng bằng phần thưởng chung. Phần thưởng chênh lệch $D_i = G(z) - G(z_{-i})$ (Wolpert & Tumer) là phương án khác nhưng phải tính giả định cho từng tác tử nên tốn kém. Chi phí tràn kho phụ thuộc nhiều cặp nên được chia theo tỷ trọng hàng mới về (1.4).

**(d) Ví dụ (ví dụ minh hoạ).** Tổng chi phí cả mạng một ngày là 4.000; một cặp bán chậm có chi phí 3. Với phần thưởng toàn cục, tác tử này nhận −4.000 dù nó chỉ gây ra 3, nên tín hiệu gần như là nhiễu.

**(e) Trong dự án.** `reward_mode: local` (bản toàn cục chỉ dùng cho ablation `abl_global`). Câu hỏi 3: phần thưởng toàn cục làm chi phí tăng trung bình 419,6% so với `abl_ref`, ở 2/3 seed còn không đạt 85% trên miền xác thực (6.6).

### 4.5 Ràng buộc mềm: hệ số phạt và cửa sổ 30 ngày (*constrained MDP, Lagrangian, soft constraint*)

**(a) Định nghĩa.** Bài toán có ràng buộc "chi phí nhỏ nhất với điều kiện tỷ lệ đáp ứng ≥ 85%". Ràng buộc mềm là cho phép vi phạm nhưng bị phạt, thay vì cấm hẳn.

**(b) Trực giác.** Quy định "phải phục vụ ít nhất 85% khách": không đuổi việc người vi phạm, nhưng trừ điểm tương xứng với mức hụt.

**(c) Công thức.** CMDP: $\min_\pi J_C(\pi)$ thỏa $J_F(\pi)\ge\tau$. Lagrange: $\mathcal L = J_C + \lambda(\tau - J_F)$. Giữ $\lambda$ cố định bằng $\phi_{dv}$ thì thành hệ số phạt. Phạt mỗi ngày của cặp: $\phi_{dv}\cdot(\text{thang chi phí})\cdot\max(\tau - \text{FR}_{30}, 0)$ (chi tiết thang chi phí ở 5.4).

**(d) Ví dụ (ví dụ minh hoạ).** $\phi_{dv} = 3$, tỷ lệ đáp ứng 30 ngày của cặp là 80%: hụt 0,05, phần phạt (sau chuẩn hoá) là $3\cdot0{,}05 = 0{,}15$ mỗi ngày.

**(e) Trong dự án.** `phi_dv: 3.0`, `muc_dv: 0.85`, `fill_rate_window: 30`. Phạt chỉ là tín hiệu huấn luyện, **không** cộng vào chi phí vận hành khi báo cáo. Dùng cửa sổ 30 ngày thay vì từng ngày vì nhu cầu gián đoạn làm tín hiệu từng ngày rất nhiễu (ngày cầu = 0 thì tỷ lệ đáp ứng không xác định). Tính khả thi được kiểm ở khâu chọn mô hình (4.8). Thí nghiệm `penalty*_trial` thử $\phi_{dv}\in\{0{,}5; 1; 2; 6; 10\}$ (6.6). Phạt này không có dạng chênh lệch thế năng (PBRS) nên cố ý làm thay đổi chính sách tối ưu, đẩy chính sách về vùng đạt mức phục vụ.

### 4.6 Huấn luyện tập trung, thực thi phi tập trung và lý do không dùng (*CTDE, MAPPO*)

**(a) Định nghĩa.** CTDE: lúc huấn luyện, Critic được nhìn thông tin của các tác tử khác; lúc chạy, Actor chỉ dùng quan sát cục bộ. MAPPO là thuật toán tiêu biểu.

**(b) Trực giác.** Lúc tập luyện có huấn luyện viên nhìn cả sân; lúc thi đấu mỗi cầu thủ tự quyết.

**(c) Cơ chế.** Critic $V(s_\text{toàn cục})$ thay cho $V(o_i)$. Hạn chế: đầu vào Critic tăng theo số tác tử.

**(d) Ví dụ.** Critic toàn mạng 300 cặp × 44 chiều có đầu vào khoảng 13.200 chiều (số trong bảng hướng phát triển của `C5.tex`).

**(e) Trong dự án.** Không dùng trong mô hình chính. Lý do (`C5.tex`): các cặp chỉ liên kết qua sức chứa trong từng kho, và Critic 13.200 chiều với một quỹ đạo mỗi bước làm giảm hiệu quả mẫu. Một phương án "Critic theo kho" có trong code (`ContextCritic`, cờ `critic_context: warehouse`) nhưng đã bỏ khỏi đợt thực nghiệm (README mục 5). Đây là hạn chế thứ tư trong `C5.tex`: chưa định lượng được giá trị của phối hợp tường minh.

### 4.7 Chuẩn hoá phần thưởng theo cặp, chuẩn hoá giá trị, tách Actor/Critic (*per-pair reward normalization, value normalization, separate networks*)

**(a) Định nghĩa.** Ba kỹ thuật giữ cho việc học ổn định khi 300 tác tử có quy mô rất khác nhau: chia phần thưởng mỗi cặp cho "đơn vị chi phí" của chính cặp đó; chuẩn hoá mục tiêu của Critic về thang $O(1)$; dùng hai mạng và hai bộ tối ưu riêng cho Actor và Critic.

**(b) Trực giác.** Chấm điểm một siêu thị lớn và một tiệm nhỏ bằng cùng thước tiền thì siêu thị lấn át mọi thứ. Phải quy về "phần trăm so với quy mô của chính mình".

**(c) Công thức.** Chuẩn hoá theo cặp: $\tilde r_t^{(i)} = r_t^{(i)} / (c_{th}\bar D^{(i)} + c_{dh})$, mẫu số là chi phí "một ngày xấu" (hết hàng cả ngày + một lần đặt). Chuẩn hoá giá trị: Critic học trên return đã trừ trung bình trượt và chia độ lệch chuẩn trượt (`ValueNormalizer`).

**(d) Ví dụ (ví dụ minh hoạ).** Cặp A: $\bar D = 0{,}2$, mẫu số $10\cdot0{,}2 + 5 = 7$. Cặp B: $\bar D = 143$, mẫu số 1.435. Chi phí ngày của A là 7 và của B là 1.435 thì cả hai đều thành phần thưởng −1.

**(e) Trong dự án.** `normalize_reward_per_pair: true`, `use_value_norm: true`, `clip_value_loss: true`. Lý do tách hai mạng (`C3.tex`): khi dùng chung thân, gradient của value loss lớn gấp khoảng 293 lần gradient chính sách, phép cắt gradient chung làm tốc độ học hiệu dụng của Actor giảm khoảng 55 lần. Bằng chứng thực nghiệm: `abl_q3` (bỏ chuẩn hoá theo cặp) +214,3% chi phí; `abl_trunk` (chung thân + tắt chuẩn hoá giá trị) +13,2% (6.6). Lưu ý của báo cáo: với mạng dùng chung, mục tiêu huấn luyện là tổng có trọng số nên không trùng hoàn toàn tổng chi phí; tổng chi phí chỉ dùng để chọn mô hình và đánh giá.

### 4.8 Hạt giống, checkpoint, chọn mô hình, entropy, explained variance (*seed, checkpoint, model selection, diagnostics*)

**(a) Định nghĩa.** Hạt giống (*seed*) cố định nguồn ngẫu nhiên để chạy lại ra cùng kết quả. Checkpoint là bản lưu trọng số. Explained variance (EV) đo Critic dự đoán return tốt đến đâu (1 là hoàn hảo).

**(b) Trực giác.** Một lần huấn luyện có thể may hay rủi, nên phải chạy nhiều hạt giống. Trong quá trình học, mô hình lúc tốt lúc kém, nên phải lưu và chọn bản tốt trên một đề thi thử (miền xác thực).

**(c) Cơ chế.** Cứ 25 tập, chạy đánh giá tất định 2 tập trên miền xác thực (`eval_every_episodes: 25`, `eval_n_episodes: 2`). Lưu `best_model` khi bản đó đạt fill ≥ 85% (`min_fill_to_save: 0.85`) và có chi phí vận hành thấp nhất trong các bản đạt; chưa có bản nào đạt thì tạm giữ bản fill cao nhất và ghi rõ là bản dự phòng. $\text{EV} = 1 - \mathrm{Var}(R - V)/\mathrm{Var}(R)$.

**(d) Ví dụ (ví dụ minh hoạ).** Ba lần đánh giá xác thực: (88%, 1.600), (84%, 1.500), (90%, 1.580). Lần 2 rẻ nhất nhưng không đạt 85%, nên chọn lần 3.

**(e) Trong dự án.** `scripts/train.py`. Mô hình chính 3 seed × 10.000 tập; bản được chọn ở tập 3775 (`main_s42`), 4950 (`main_s1`), 5250 (`main_s2`). EV 100 tập cuối 0,83–0,84. Hội tụ: chi phí xác thực tốt nhất trong 20% số tập cuối chỉ lệch +0,2% đến +1,6% so với trước đó. `--resume` đọc `checkpoints/train_state_<tag>.json` để huấn luyện tiếp khi bị ngắt. Cảnh báo của chính dự án: EV cao chưa chắc là tốt, vì ở `abl_q3` EV bằng 1,00 nhưng chính sách học kém (6.6).

### Câu hỏi tự kiểm tra — Cấp 4

1. "Independent" trong IPPO của dự án độc lập ở đâu và không độc lập ở đâu?
   <details><summary>Đáp án</summary>Độc lập khi ra quyết định và khi tính lợi thế; không độc lập về tham số vì dùng chung trọng số.</details>
2. Chia sẻ tham số khác gộp 300 tác tử thành một tác tử thế nào?
   <details><summary>Đáp án</summary>Gộp thì không gian hành động là 6^300. Chia sẻ tham số giữ mỗi tác tử chọn trong 6 hành động, chỉ dùng chung trọng số.</details>
3. Vì sao phần thưởng toàn cục học kém?
   <details><summary>Đáp án</summary>Mỗi tác tử nhận cùng một tín hiệu tổng, không biết đóng góp của mình (credit assignment); với cặp bán chậm, tín hiệu gần như là nhiễu.</details>
4. Phạt mức phục vụ có được cộng vào chi phí khi báo cáo không?
   <details><summary>Đáp án</summary>Không. Đó chỉ là tín hiệu huấn luyện; chi phí vận hành chỉ gồm 4 khoản.</details>
5. Mẫu số chuẩn hoá phần thưởng của một cặp có nhu cầu trung bình 2/ngày là bao nhiêu?
   <details><summary>Đáp án</summary>10·2 + 5 = 25.</details>
6. Vì sao dự án tách Actor và Critic thành hai mạng?
   <details><summary>Đáp án</summary>Dùng chung thân thì gradient value loss lớn gấp ~293 lần gradient chính sách, phép cắt gradient chung làm Actor học chậm ~55 lần.</details>
7. Quy tắc chọn checkpoint là gì?
   <details><summary>Đáp án</summary>Trên miền xác thực, chi phí vận hành thấp nhất trong các bản đạt fill ≥ 85%; không có thì giữ bản fill cao nhất làm dự phòng.</details>
8. EV = 1,00 có chắc là tốt không?
   <details><summary>Đáp án</summary>Không. Ở abl_q3, Critic chỉ cần khớp vài cặp lớn là EV cao, trong khi chính sách học kém.</details>

---

## Cấp 5 — Mô hình của dự án (PS-IPPO cho tồn kho đa kho)

### 5.1 Một tác tử = một cặp kho–mặt hàng (*decision-point decomposition*)

**(a) Định nghĩa.** Mỗi điểm ra quyết định đặt hàng (một mặt hàng tại một kho) là một tác tử. 10 kho × 30 mặt hàng = 300 tác tử.

**(b) Trực giác.** Ngoài đời, người phụ trách một mặt hàng ở một kho chính là người quyết định đặt hàng cho mặt hàng đó.

**(c) Cơ chế.** Hai cách chia nhiệm vụ: theo chức năng (tác tử tổng hợp, tác tử điều phối...) hoặc theo điểm ra quyết định. Dự án chọn cách thứ hai. Không có tác tử điều phối trung tâm, không truyền tin trực tiếp. Phối hợp gián tiếp qua ba kênh: quan sát (mức đầy kho), phần thưởng (phạt tràn kho chia theo tỷ trọng hàng về), trọng số dùng chung.

**(d) Ví dụ (ví dụ minh hoạ).** Tác tử "CA_3 × mặt hàng 7" thấy kho CA_3 đầy 95% nên chọn mức đặt nhỏ, nhường chỗ cho các mặt hàng khác cùng kho.

**(e) Trong dự án.** Lý do chọn (`C3.tex`): khớp nghiệp vụ; chia theo chức năng cần thêm truyền thông mà nghiệp vụ gốc không có; hành động = lượng đặt nên tác tử nhận đúng chi phí do mình gây ra. Đầu ra của tác tử là phiếu đề nghị gửi phòng mua hàng, không đi tiếp tới nhà cung cấp. Kết quả tổng hợp theo kho/ngành hàng ở một lớp báo cáo chỉ đọc, không gửi ngược cho tác tử (5.9).

### 5.2 Quan sát 44 chiều (*observation space*)

**(a) Định nghĩa.** Vector 44 số trong khoảng [0, 1] mà mỗi tác tử nhìn thấy mỗi ngày.

**(b) Trực giác.** Đây là "bảng tin" của người phụ trách: còn bao nhiêu hàng, sắp về bao nhiêu, mấy ngày qua bán thế nào, kho chật chưa, hôm nay thứ mấy, có khuyến mãi không.

**(c) Cơ chế.**

| Nhóm | Chiều | Mã hoá |
|---|---:|---|
| Tồn kho | 1 | tồn kho / (20 × $\bar D$), cắt về [0, 1] |
| Vị thế tồn kho | 1 | (tồn + hàng đang về) / (20 × $\bar D$) |
| Lịch sử nhu cầu 7 ngày | 7 | $\log(1+D)/\log(2+10\bar D)$ |
| Hàng đang về theo ngày | 3 | lượng đến hạn từng ngày / (20 × $\bar D$) |
| Tỷ lệ đáp ứng 30 ngày | 1 | giữ nguyên |
| Quy mô nhu cầu | 1 | $\log(1+\bar D)/\log(151)$ |
| Mức đầy kho | 1 | tổng tồn kho của kho / sức chứa |
| Tỷ trọng trong kho | 1 | tồn của cặp / tổng tồn của kho, nhân 30/3 |
| Mức giảm giá | 1 | $\text{clip}(1 - p_t/\bar p, 0, 1)$ |
| Thứ trong tuần | 7 | one-hot |
| Lịch | 20 | 3 SNAP, 1 không sự kiện, 4 loại sự kiện, 12 tháng (mỗi kho chỉ giữ cờ SNAP của bang mình) |

Không đưa vào: nhu cầu của chính ngày hôm nay (phát sinh sau khi đặt, đưa vào là rò rỉ tương lai) và thời gian giao của đơn sắp đặt (chỉ biết sau khi đặt).

**(d) Ví dụ (ví dụ minh hoạ).** $\bar D = 4$, tồn 20: chiều tồn kho $= 20/(20\cdot4) = 0{,}25$. Quy mô: $\log 5/\log 151 \approx 1{,}609/5{,}017 \approx 0{,}32$.

**(e) Trong dự án.** `_get_observation` trong `env/inventory_env.py` (`obs_cover_days: 20.0`, `include_price_signal: true`). Kiểm đếm: 1+1+7+3+1+1+1+1+1+7+20 = 44. Vị trí từng nhóm lưu trong `env.obs_groups`, dùng cho ablation bỏ đặc trưng (`obs_drop`) và permutation importance. Kết quả kiểm tra (6.11): đặc trưng quy mô, tồn kho và lịch sử nhu cầu quyết định hành vi; lịch, giá và tín hiệu cấp kho gần như không được dùng khi suy luận.

### 5.3 Hành động: 6 mức đặt tương đối (*relative discrete action space*)

**(a) Định nghĩa.** Mỗi ngày tác tử chọn một số $k\in\{0,\dots,5\}$; số này đổi thành lượng đặt theo quy mô nhu cầu của chính cặp đó.

**(b) Trực giác.** "Đặt 1 tuần hàng" có nghĩa khác nhau cho mặt hàng bán 100/ngày và mặt hàng bán 0,5/ngày. Mức tương đối giúp một mạng dùng chung cho mọi quy mô.

**(c) Công thức.** $q_i(k) = \lceil m_k\cdot\bar D^{(i)}\cdot\bar L\rceil$, $\mathbf m = (0; 0{,}5; 1; 2; 3; 5)$, $\bar L = 2$ ngày. Ép tăng nghiêm ngặt: mức $k$ lớn hơn mức $k-1$ ít nhất 1 đơn vị.

**(d) Ví dụ (từ báo cáo, tính lại được).** $\bar D = 4$: $\lceil m_k\cdot8\rceil$ = 0, 4, 8, 16, 24, 40. $\bar D = 0{,}5$: chưa ép thì $\lceil m_k\cdot1\rceil$ = 0, 1, 1, 2, 3, 5; ép tăng nghiêm ngặt thành 0, 1, 2, 3, 4, 5.

**(e) Trong dự án.** `order_multipliers` trong `config.yaml`; `_build_order_table`, `action_to_qty`, `qty_to_action` trong `env/inventory_env.py`. Lý do mức tương đối: 73,4% số chuỗi M5 có nhu cầu dưới 1 đơn vị/ngày (`C3.tex`). Lý do ép tăng: nếu không, ở cặp bán chậm nhiều hành động cho cùng lượng đặt, gradient trái chiều. Mọi chính sách đối chứng cũng bị làm tròn về 6 mức này (đặt theo lô chuẩn). Hạn chế: chỉ 6 mức (`C5.tex`).

### 5.4 Hàm phần thưởng và hai cách tính phạt (*local reward, service penalty*)

**(a) Định nghĩa.** Phần thưởng của cặp $i$ ngày $t$ là âm của (chi phí vận hành của cặp + phạt mức phục vụ), chia cho mẫu số chuẩn hoá của cặp.

**(b) Trực giác.** Mỗi người chịu đúng hoá đơn do mình gây ra, cộng một khoản "trừ điểm" nếu để khách của mình thiếu hàng quá nhiều trong 30 ngày qua.

**(c) Công thức.**
$r_i^t = -\bigl(C_t^{(i)} + \text{phạt}_i^t\bigr)$, với $C_t^{(i)}$ như 1.2.
Cách "theo nhu cầu": $\text{phạt} = \phi_{dv}\, c_{th}\bar D^{(i)}\max(\tau - \text{FR}_{30}, 0)$, phạt mặt hàng bán chậm nhẹ hơn.
Cách "chuẩn hoá" (mô hình chính): $\text{phạt} = \phi_{dv}(c_{th}\bar D^{(i)} + c_{dh})\max(\tau - \text{FR}_{30}, 0)$; sau khi chia mẫu số ở 4.7, mọi cặp chịu cùng mức phạt $\phi_{dv}\max(\tau-\text{FR},0)$.
Phạt dùng $c_{th}$ cố định cho mọi cặp vì mục tiêu 85% là quy định quản trị, không tỷ lệ theo giá.

**(d) Ví dụ (ví dụ minh hoạ).** $\bar D = 2$, tồn cuối ngày 6, thiếu 1, có đặt, tràn 0, FR 30 ngày = 80%. Chi phí $= 6 + 10 + 5 = 21$. Phạt $= 3\cdot(20+5)\cdot0{,}05 = 3{,}75$. $r = -24{,}75$, chuẩn hoá $-24{,}75/25 = -0{,}99$.

**(e) Trong dự án.** `_calculate_reward` và bước B6 của `step` trong `env/inventory_env.py`; `service_penalty_mode: normalized`. Ablation `abl_reward_cu` dùng cách theo nhu cầu: rẻ hơn 2,5% nhưng chỉ 1 seed, vừa vượt mức dao động 1,6% giữa các seed. Ở cùng 1.000 tập, tỷ lệ cặp dưới 85% là 28,3% với cách chuẩn hoá và 33,0% với cách theo nhu cầu (`C4.tex`).

### 5.5 Diễn biến một ngày trong môi trường (*transition function*)

**(a) Định nghĩa.** Thứ tự các bước môi trường thực hiện trong một ngày cho cả 300 cặp.

**(b) Trực giác.** Sáng nhận hàng và xếp kho, gửi đơn mới, trong ngày bán hàng, tối ghi sổ và tính chi phí.

**(c) Cơ chế (theo `step`).**
1. B1: đổi hành động thành lượng đặt (bảng 5.3); nếu có nguồn cung chung thì cắt theo tỷ lệ (5.8).
2. B2: nhận hàng đến hạn (`pipeline_orders[0]`), từ chối phần vượt chỗ trống (1.4).
3. B3: dịch hàng đợi một ngày, ghi đơn mới vào vị trí $L-1$ với $L$ bốc ngẫu nhiên 1–3.
4. B4: lấy nhu cầu thật của M5, bán $\min(I, D)$, phần thiếu mất.
5. B5: cập nhật lịch sử 7 ngày và cửa sổ đáp ứng 30 ngày.
6. B6: tính phần thưởng, chuẩn hoá, trả về quan sát mới.

**(d) Ví dụ (ví dụ minh hoạ).** Đầu ngày tồn 5, hàng đến hạn 4, kho còn đủ chỗ → tồn 9. Đặt mức 2 = 8 đơn vị, bốc $L = 2$ → về sau 2 ngày. Nhu cầu 11 → bán 9, thiếu 2, tồn cuối 0. Chi phí $= 0 + 20 + 5 + 0 = 25$.

**(e) Trong dự án.** `MultiWarehouseInventoryEnv.step`. Bảo toàn hàng hoá (tồn đầu + nhập − tràn − bán = tồn cuối) được kiểm bằng `test_bao_toan_hang_hoa` trong `tests/test_env.py`. Mỗi tập huấn luyện bắt đầu ở một ngày ngẫu nhiên trong miền huấn luyện; khi đánh giá, mỗi lần chạy trọn 491 ngày kiểm thử (`test_full_horizon: true`).

### 5.6 Quy trình huấn luyện 10.000 tập (*training loop*)

**(a) Định nghĩa.** Vòng lặp: thu thập kinh nghiệm → ước lượng lợi thế → cập nhật mạng → lặp lại, đến khi đủ 10.000 tập.

**(b) Trực giác.** Làm việc một thời gian, ngồi rút kinh nghiệm một lần, rồi làm tiếp với cách mới.

**(c) Cơ chế.**
1. Chạy 1.024 ngày (`n_steps`), mỗi ngày 300 tác tử cùng chọn hành động → 307.200 mẫu.
2. GAE riêng từng cặp (3.4), chuẩn hoá lợi thế theo cặp.
3. Tối đa 4 lượt PPO trên toàn bộ mẫu, lô con 16.384 mẫu, dừng sớm theo KL (3.6).
4. Giảm tuyến tính tốc độ học và hệ số entropy theo tiến độ.
5. Cứ 25 tập đánh giá trên miền xác thực, lưu `best_model` theo quy tắc 4.8.

**(d) Ví dụ (tính tay).** Một vòng 1.024 ngày ≈ 2,8 tập 365 ngày. 10.000 tập ≈ 10.000 × 365 / 1.024 ≈ 3.564 lần cập nhật.

**(e) Trong dự án.** `scripts/train.py`, chạy qua `py -3.12 scripts/run_experiments.py train main`. Thời gian phiên cuối (`KET_QUA.txt` mục 7): `main_s42` 280 phút, `main_s1` 243 phút, `main_s2` 219 phút. Log mỗi tập: `results/train_log_<tag>.csv`. Đường cong học (`C4.tex`, seed 42): phần thưởng từ −17,59 triệu ở tập đầu lên quanh −1,61 triệu ở 200 tập cuối; fill vượt 85% từ khoảng tập 80; đi ngang từ khoảng tập 1.200.

### 5.7 Biến thể hệ số an toàn trên nền dự báo (*forecast + learned safety factor*, Câu hỏi 4)

**(a) Định nghĩa.** Giữ nguyên PS-IPPO và môi trường, chỉ đổi ý nghĩa hành động: lượng đặt tính bằng công thức mức đặt mục tiêu với dự báo LightGBM (2.4–2.5), còn tác tử chọn hệ số an toàn $z$ cho từng cặp mỗi ngày.

**(b) Trực giác.** Phân công: mô hình dự báo lo đoán nhu cầu, tác tử RL lo quyết định "giữ dư bao nhiêu" có tính tới tình trạng kho.

**(c) Công thức.** $z\in\{0; 0{,}2; 0{,}4; 0{,}6; 0{,}8; 1{,}2\}$, $S = \hat\mu_{t:t+L} + z\hat\sigma_t\sqrt{L+1}$ với $L = 3$, rồi làm tròn về 6 mức của 5.3. Quan sát thêm 2 chiều: $f = \log(1+\frac13\sum_h\hat D_{t+h})/\log(2+10\bar D)$ và $e = \log(1+\hat\sigma_t)/\log(2+10\bar D)$ → 46 chiều.

**(d) Ví dụ (ví dụ minh hoạ).** Cùng một ngày, kho gần đầy: tác tử chọn $z = 0$; kho trống và sai số dự báo lớn: chọn $z = 1{,}2$. Nếu mọi tác tử luôn chọn cùng một $z$, biến thể trùng Newsvendor dự báo.

**(e) Trong dự án.** `configs/forecast_safety_factor.yaml` (`action_mode: base_stock`, `include_forecast: true`, `phi_dv: 1.0`, `ent_coef 0.005 → 0.0005`), lớp `BaseStockActions`. Tag `forecast_safety_s42/s1/s2`, 10.000 tập mỗi seed, khoảng 8 giờ/seed. Mô hình được chọn ở tập 50, 25, 25, tức rất sớm. Kết quả ở 6.4 và phần Kết quả chính.

### 5.8 Nguồn cung chung giữa các kho (*shared supply*, điều kiện đánh giá Câu hỏi 5)

**(a) Định nghĩa.** Mỗi mặt hàng có sản lượng cung ứng mỗi ngày giới hạn trên toàn mạng; khi tổng đơn của các kho vượt mức đó, mọi kho bị cắt cùng tỷ lệ.

**(b) Trực giác.** Mười cửa hàng cùng lấy hàng của một nhà cung cấp năng lực có hạn; một cửa hàng đặt nhiều thì cửa hàng khác nhận ít đi.

**(c) Công thức.** $G_m = \rho\sum_w\bar D^{(w,m)}$; $g_m^t = \min(1, G_m/\sum_w q_{(w,m)}^t)$; lượng nhận $\tilde q = g_m^t q$. Cắt ngay sau bước ánh xạ hành động.

**(d) Ví dụ (từ báo cáo).** $G_m = 80$, ba kho đặt 60, 40, 20 (tổng 120): $g = 2/3$, nhận 40; 26,7; 13,3.

**(e) Trong dự án.** `configs/shared_supply_mild.yaml` ($\rho = 3$), `shared_supply_tight.yaml` ($\rho = 2$); `supply_cover` trong `env/inventory_env.py`. Mô hình chính **không** huấn luyện lại (zero-shot) và không thấy tỷ lệ bị cắt (`supply_hide_obs`, vẫn 44 chiều). Ngược lại, các chính sách đối chứng được tinh chỉnh lại trong môi trường mới, nên phép thử này khó hơn với IPPO. Hai mức $\rho$ chọn bằng chạy thử: $\rho = 1{,}5$ làm fill xuống dưới 83% vì đơn theo lô thường vượt trần.

### 5.9 Ứng dụng mô phỏng Streamlit và MCP (*simulation app, Model Context Protocol*)

**(a) Định nghĩa.** Ứng dụng web nạp mô hình đã huấn luyện, chạy tất định trên miền kiểm thử và hiển thị kết quả cho người quản lý. MCP là giao thức cho mô hình ngôn ngữ lớn (LLM) gọi công cụ bên ngoài.

**(b) Trực giác.** Người quản lý không đọc 300 quyết định rời rạc; họ cần phiếu đặt hàng theo kho và biểu đồ tổng hợp. MCP cho phép hỏi bằng câu chữ, ví dụ "tuần tới CA_3 có mặt hàng nào sắp thiếu không?".

**(c) Cơ chế.** Ứng dụng chỉ suy luận (không huấn luyện), đọc dữ liệu đã đóng gói trong `app/demo_data/` và số liệu trong `results/`. Năm màn hình: Kết quả, Phiếu mua sắm, Chi tiết một mặt hàng, So sánh chi tiết, Kịch bản tăng cầu. MCP: câu hỏi → LLM chọn công cụ → máy chủ chạy mô phỏng → LLM viết câu trả lời.

**(d) Ví dụ (chạy thử từng bước).**
```bash
cd rl_inventory
py -3.12 run.py demo_data            # đóng gói app/demo_data/ (một lần)
py -3.12 run.py app                  # mở ứng dụng Streamlit
py -3.12 app/mcp_server.py --selftest
```

**(e) Trong dự án.** `app/streamlit_app.py`, `app/pages_/*.py`, `app/core.py`, `app/backend/`; `app/mcp_server.py` có 5 công cụ và 1 tài nguyên kết quả. Giao diện dùng chữ "mô phỏng", không gọi là "hệ thống"; trang phiếu dừng ở "gửi phòng mua hàng". MCP chỉ là bản minh hoạ: chưa thử với người dùng thật, chưa có xác thực (`C3.tex`). Ứng dụng không tham gia trả lời câu hỏi nghiên cứu, trừ phần sốc cầu chạy lại trong ứng dụng (6.9).

### Câu hỏi tự kiểm tra — Cấp 5

1. Đếm lại 44 chiều quan sát theo nhóm.
   <details><summary>Đáp án</summary>Tồn kho 1 + vị thế 1 + lịch sử 7 + hàng đang về 3 + fill 1 + quy mô 1 + mức đầy kho 1 + tỷ trọng 1 + giảm giá 1 + thứ 7 + lịch 20 = 44.</details>
2. Vì sao nhu cầu của ngày hôm nay không có trong quan sát?
   <details><summary>Đáp án</summary>Nhu cầu phát sinh sau khi đặt hàng; đưa vào là rò rỉ thông tin tương lai.</details>
3. Tính 6 mức đặt cho cặp có D̄ = 1.
   <details><summary>Đáp án</summary>⌈m·2⌉ = 0, 1, 2, 4, 6, 10 (đã tăng nghiêm ngặt sẵn).</details>
4. Sau chuẩn hoá, một cặp có FR 30 ngày = 75% chịu phạt bao nhiêu mỗi ngày với φ = 3?
   <details><summary>Đáp án</summary>3 × (0,85 − 0,75) = 0,30.</details>
5. Trong một ngày, hàng về trước hay bán hàng trước? Điều đó ảnh hưởng gì tới tràn kho?
   <details><summary>Đáp án</summary>Nhận hàng (và từ chối phần vượt chỗ) trước, rồi mới bán. Nên chỗ trống được tính theo tồn kho đầu ngày, trước khi bán.</details>
6. Một lần cập nhật PPO dùng bao nhiêu mẫu?
   <details><summary>Đáp án</summary>1.024 bước × 300 cặp = 307.200 mẫu.</details>
7. Biến thể Câu 4 khác mô hình chính ở hành động và quan sát thế nào?
   <details><summary>Đáp án</summary>Hành động là chỉ số hệ số an toàn z (6 giá trị) thay cho mức đặt trực tiếp; quan sát thêm 2 chiều dự báo thành 46 chiều.</details>
8. Ở điều kiện nguồn cung chung, ai được tinh chỉnh lại, ai không?
   <details><summary>Đáp án</summary>Chính sách đối chứng được tinh chỉnh lại; IPPO giữ nguyên trọng số (zero-shot).</details>

---

## Cấp 6 — Đánh giá và kết quả

### 6.1 Giao thức đánh giá (*evaluation protocol*)

**(a) Định nghĩa.** Quy định cố định về việc chạy, đo và so các chính sách, đặt ra trước khi xem kết quả.

**(b) Trực giác.** Mọi thí sinh làm cùng một đề, cùng thời gian, chấm cùng một barem.

**(c) Cơ chế.**
- Chỉ chạy trên miền kiểm thử (491 ngày, nhu cầu thật của M5), mỗi lần chạy trọn 491 ngày.
- IPPO chọn hành động có xác suất cao nhất (tất định).
- Nguồn ngẫu nhiên còn lại là thời gian giao hàng: mỗi chính sách chạy 30 lần với cùng 30 hạt giống thời gian giao hàng (`eval: n_episodes: 30, seed: 1000`).
- Chỉ số chính: tổng chi phí vận hành (4 khoản, không gồm phạt) và tỷ lệ đáp ứng, luôn đọc cùng nhau.

**(d) Ví dụ (ví dụ minh hoạ).** Lần đánh giá số 7 dùng hạt giống 1006 cho cả IPPO lẫn (s,S): hai bên gặp đúng cùng một chuỗi thời gian giao hàng, nên chênh lệch chi phí của lần 7 chỉ do chính sách.

**(e) Trong dự án.** `scripts/evaluate.py` → `results/summary_<tag>.json` và `all_episodes_<tag>.csv`; `scripts/build_results.py` → `results/KET_QUA.txt`. Không cắt miền kiểm thử thành 30 cửa sổ 365 ngày vì các cửa sổ chồng lấn mạnh, không độc lập.

### 6.2 Kiểm định theo cặp (*paired t-test, Wilcoxon signed-rank, 95% CI, effect size $d_z$*)

**(a) Định nghĩa.** Vì hai chính sách chạy trên cùng 30 hạt giống, mỗi hạt giống cho một cặp quan sát; kiểm định thực hiện trên hiệu chi phí của từng cặp.

**(b) Trực giác.** Hai vận động viên chạy cùng 30 đường đua: so thời gian trên từng đường, không so trung bình chung, để loại ảnh hưởng của đường khó hay dễ.

**(c) Công thức.** $\Delta C_j = C_j^\text{IPPO} - C_j^\text{đối chứng}$. Trung bình $\bar\Delta$, độ lệch chuẩn $s_\Delta$, $t = \bar\Delta/(s_\Delta/\sqrt n)$. Khoảng tin cậy 95%: $\bar\Delta \pm t_{0{,}975, n-1}\, s_\Delta/\sqrt n$. Wilcoxon là kiểm định theo hạng, không cần giả định phân phối chuẩn. Hệ số ảnh hưởng $d_z = \bar\Delta/s_\Delta$.

**(d) Ví dụ (ví dụ minh hoạ).** Ba cặp, hiệu −3, −1, −2: $\bar\Delta = -2$, $s_\Delta = 1$, $t = -2/(1/\sqrt3) \approx -3{,}46$ với 2 bậc tự do, $d_z = -2$.

**(e) Trong dự án.** Hàm `paired_test` trong `scripts/evaluate.py`. Ví dụ thật (`main_s42` so với (s,S)): $\bar\Delta = -39.169$, CI 95% $[-43.933; -34.404]$, $p = 1{,}7\times10^{-16}$, $d_z = -3{,}07$, IPPO rẻ hơn ở 30/30 lần. Với Newsvendor theo nhóm: $+30.614$ $[+27.191; +34.036]$, rẻ hơn 0/30. Với (s,S) theo nhóm: +0,18%, $p = 0{,}088$, không có ý nghĩa. **Cảnh báo quan trọng:** 30 lần đánh giá dùng cùng 491 ngày nhu cầu, chỉ khác thời gian giao hàng, nên khoảng tin cậy hẹp hơn thực tế. Vì vậy giá trị $p$ chỉ dùng trong từng seed; kết luận chung dựa vào số seed cùng dấu (6.5).

### 6.3 So trực tiếp và so ở cùng mức phục vụ (*direct vs iso-service comparison*)

**(a) Định nghĩa.** So trực tiếp: mỗi chính sách dùng cấu hình tốt nhất của mình. So ở cùng mức phục vụ: chỉnh chính sách đối chứng về đúng tỷ lệ đáp ứng của IPPO rồi so chi phí (xem 1.5).

**(b) Trực giác.** So trực tiếp hỏi "ai rẻ hơn khi ai cũng tự chọn"; so cùng mức phục vụ hỏi "để phục vụ tốt như nhau thì ai rẻ hơn".

**(c) Cơ chế.**
1. Quét lưới mịn tham số của mỗi đối chứng trên miền xác thực, giữ đường biên chi phí–fill.
2. Đánh giá lại các cấu hình trên đường biên ở miền kiểm thử.
3. Ở từng seed, chọn cấu hình rẻ nhất có fill xác thực trong khoảng ±0,2 điểm % quanh fill của IPPO. Nếu fill kiểm thử lệch quá 0,2 điểm thì nội suy tuyến tính trên đường biên (đánh dấu "~"); nếu đường biên không với tới thì ghi "không đạt" ("—").

**(d) Ví dụ (ví dụ minh hoạ).** Đường biên đối chứng có hai điểm (90,0%; 2.200.000) và (92,0%; 2.400.000). IPPO đạt 90,6% với chi phí 2.052.000. Nội suy: $2.200.000 + 0{,}3\cdot200.000 = 2.260.000$. Chênh lệch $2.052.000/2.260.000 - 1 \approx -9{,}2\%$.

**(e) Trong dự án.** `scripts/compare_same_service.py` → `results/same_service_<tag>.json`; đường biên cache `results/baseline_frontier.json` (bước lâu nhất, vài giờ). Lưới (s,S): mức phục vụ 0,80–0,99 bước 0,01 (thêm 0,995; 0,999), hệ số lô 0,25–3,0, $L$ 1–5; lưới Newsvendor: CR 0,30–0,99 bước 0,01, $L$ 1–6. Kết quả: xem bảng ở phần Kết quả chính.

### 6.4 So theo loại thông tin (*information-matched comparison*)

**(a) Định nghĩa.** Xếp các đối chứng theo thông tin chúng được dùng, để biết lợi thế của IPPO đến từ thuật toán hay chỉ từ việc được thấy nhiều thông tin hơn.

**(b) Trực giác.** Học sinh được xem tài liệu thì điểm cao hơn chưa chắc vì giỏi hơn.

**(c) Cơ chế.**
- Cùng loại thông tin với IPPO chính: EOQ, (s,S), Newsvendor, các bản -N (chỉ dùng lịch sử nhu cầu); (s,S)-K thêm thông tin sức chứa.
- Thông tin tương lai: Newsvendor dự báo (dự báo 3 ngày tới) và mốc biết trước nhu cầu (6.12). So cùng loại với Newsvendor dự báo là biến thể IPPO+DB ở Câu hỏi 4.

**(d) Ví dụ.** Bảng trong `C4.tex` (tính trên trung bình 3 seed, cột Δ = chênh lệch chi phí của IPPO so với chính sách đó):

| Chính sách | Tổng chi phí | Fill | Δ IPPO |
|---|---:|---:|---:|
| IPPO (3 seed) | 2.055.442 | 90,9% | — |
| (s,S)-K | 2.039.654 | 85,6% | +0,8% |
| (s,S)-K cùng mức PV | 2.271.506 | 90,9% | −9,5% |
| Newsvendor dự báo | 1.892.876 | 85,5% | +8,6% |
| Newsvendor dự báo cùng mức PV | 1.980.205 | 90,9% | +3,8% |
| Biết trước nhu cầu | 1.358.863 | 93,6% | +51,3% |

**(e) Trong dự án.** Thêm thông tin sức chứa theo một quy tắc cố định chưa đủ để bắt kịp chính sách học được (cùng mức PV, IPPO rẻ hơn (s,S)-K 8,6–10,6%). Thông tin tương lai là thứ có giá trị lớn nhất: Newsvendor dự báo rẻ hơn IPPO chính ở mọi phép so, nên dự án làm biến thể IPPO+DB (5.7).

### 6.5 Nhiều hạt giống huấn luyện (*multiple training seeds*)

**(a) Định nghĩa.** Huấn luyện cùng cấu hình nhiều lần với hạt giống khác nhau để biết kết quả có ổn định không.

**(b) Trực giác.** Một lần thắng có thể do may; thắng cả ba lần thì đáng tin hơn.

**(c) Cơ chế.** Báo cáo trung bình ± độ lệch chuẩn giữa các seed. Quy tắc kết luận đặt trước: một kết luận là vững khi cả 3 seed cho chênh lệch cùng dấu và có ý nghĩa.

**(d) Ví dụ (từ kết quả).** Chi phí IPPO: 2.052.496; 2.071.045; 2.042.786 → trung bình 2.055.442, độ lệch chuẩn 14.358 (khoảng 0,7%).

**(e) Trong dự án.** Ba seed cho mô hình chính và cho IPPO+DB (`results/multiseed_main.json`, `multiseed_forecast_safety.json`), và cho hai ablation phần thưởng. Theo khuyến nghị của Henderson và cộng sự (2018), Agarwal và cộng sự (2021). Hạn chế (`C5.tex`): 3 seed vẫn là ít; phần lớn ablation và các phân tích sâu chỉ có 1 seed.

### 6.6 Thí nghiệm loại trừ (*ablation study*)

**(a) Định nghĩa.** Bỏ hoặc thay đúng một thành phần rồi huấn luyện lại, xem thành phần đó có thực sự cần không.

**(b) Trực giác.** Tháo từng bộ phận khỏi xe để biết bộ phận nào làm xe chạy được.

**(c) Cơ chế.** Mọi ablation dùng ngân sách 1.000 tập và so với lần tham chiếu `abl_ref` (cấu hình chính, 1.000 tập, cùng seed), vì lịch giảm tốc độ học phụ thuộc tổng số tập. Ngưỡng đọc: dao động chi phí giữa 3 seed của `abl_ref` là 1,6%; chênh lệch nhỏ hơn mức này ở thí nghiệm 1 seed thì chưa kết luận.

**(d) Ví dụ (từ kết quả, seed 42).** `abl_ref` 2.183.787 → `abl_global` 7.711.359: $7.711.359/2.183.787 - 1 \approx +253{,}1\%$.

**(e) Trong dự án.** `configs/make_configs.py` sinh các config `configs/ablation_*.yaml`; kết quả ở `KET_QUA.txt` mục 3 và 6e.

| Thí nghiệm | Seed | Δ chi phí so với `abl_ref` | Đọc thế nào |
|---|---|---:|---|
| Phần thưởng toàn cục (`abl_global`) | 3 | +253,1 / +449,8 / +555,8% (TB +419,6%) | Cần phần thưởng cục bộ; 2/3 seed không đạt 85% trên xác thực |
| Bỏ chuẩn hoá theo cặp (`abl_q3`) | 3 | +310,9 / +165,9 / +166,0% (TB +214,3%) | Cần chuẩn hoá theo cặp |
| Chung thân + tắt chuẩn hoá giá trị (`abl_trunk`) | 1 | +13,2% | Đổi hai thứ cùng lúc, chưa tách được đóng góp riêng |
| Bỏ tín hiệu cấp kho (`abl_nowh`) | 1 | +141,5% | Huấn luyện không ổn định |
| Phạt theo nhu cầu (`abl_reward_cu`) | 1 | −2,5% | Chỉ hơi vượt dao động 1,6% |
| Bỏ đặc trưng lịch (`abl_nocal`) | 1 | −1,6% | Trong dao động |
| Thêm sự kiện sắp tới (`abl_event`) | 1 | −0,8% | Trong dao động |
| Khởi tạo lịch sử thật (`abl_warm`) | 1 | −5,4% (môi trường khác; so (s,S): −1,1%) | Đọc cột so với (s,S) |

Lưu ý: các lần chạy chỉ 1.000 tập, nên biến thể kém có thể chỉ học chậm hơn chứ chưa chắc kém hơn khi đã hội tụ. Thí nghiệm hệ số phạt (`penalty*_trial`): $\phi_{dv} = 6$ và $10$ làm chi phí tăng mạnh (đường đánh đổi ở `KET_QUA.txt` mục 6d), $\phi_{dv} = 0{,}5$–$2$ cho fill 87,8–90,6%.

### 6.7 Theo quy mô nhu cầu và mặt hàng chưa gặp (*scale groups, held-out SKUs*, Câu hỏi 2)

**(a) Định nghĩa.** Kiểm tra mạng dùng chung có tốt đồng đều ở mọi quy mô nhu cầu, và có dùng được cho mặt hàng không có lúc huấn luyện hay không.

**(b) Trực giác.** Một cuốn sổ tay chung có thể rất hợp với mặt hàng bán chạy nhưng vụng với mặt hàng hiếm khi bán.

**(c) Cơ chế.** Chia 300 cặp thành 4 nhóm theo $\bar D$ (2.6) và so với (s,S). Hold-out: huấn luyện trên 24 mặt hàng (1.000 tập, 1 seed), đánh giá trên 6 mặt hàng còn lại × 10 kho = 60 cặp.

**(d) Ví dụ (từ kết quả).** Nhóm cao: IPPO 95,8% so với (s,S) 86,4% → hơn 9,4 điểm.

**(e) Trong dự án.** `scripts/analyze_scale_groups.py` → `results/scale_group_v2_main.json` (`main_s42`).

| Nhóm ($\bar D$/ngày) | Số cặp | Fill IPPO | Fill (s,S) |
|---|---:|---:|---:|
| Rất thấp (< 0,5) | 105 | 74,2% | 84,3% |
| Thấp (0,5–2) | 126 | 83,2% | 87,0% |
| Trung bình (2–10) | 54 | 89,5% | 85,7% |
| Cao (≥ 10) | 15 | 95,8% | 86,4% |

Mặt hàng chưa gặp (`holdout_unseen`): chi phí 293.002, fill 86,3%; gần như bằng mô hình chính đã thấy đủ 30 mặt hàng (292.774; 86,8%), chênh +0,1%, $p = 0{,}67$. Thận trọng: 1 seed, 6 mặt hàng, và cả 7 đối chứng đều dưới 85% trên tập này nên so chi phí không cùng mức phục vụ. Nguyên nhân nhóm bán chậm bị hạ mức phục vụ: với mặt hàng bán 0,3/ngày, một lần đặt ($c_{dh} = 5$) tốn xấp xỉ thiếu hàng gần hai ngày ($c_{th}\bar D = 3$/ngày), mà fill hệ thống lại có trọng số theo khối lượng.

### 6.8 Không huấn luyện lại khi điều kiện thay đổi (*zero-shot robustness*, Câu hỏi 5)

**(a) Định nghĩa.** Chạy mô hình đã huấn luyện trong một môi trường đã đổi (sức chứa, thời gian giao hàng, mức nhu cầu, nguồn cung chung) mà không huấn luyện lại.

**(b) Trực giác.** Nhân viên được đào tạo ở kho cũ, chuyển sang kho chật hơn mà không được đào tạo lại: còn làm tốt không?

**(c) Cơ chế.** Đổi đúng một yếu tố mỗi kịch bản. Với sức chứa, thời gian giao hàng, nhu cầu: đối chứng cũng giữ tham số cũ (công bằng hai bên). Với nguồn cung chung: đối chứng được tinh chỉnh lại (khó hơn cho IPPO). Kịch bản "giao hàng luôn 3 ngày" là tất định nên không kiểm định được (ký hiệu "~").

**(d) Ví dụ (từ kết quả).** Nhu cầu +20%: IPPO 2.351.070 (fill 87,8%), rẻ hơn (s,S) 7,7%.

**(e) Trong dự án.** `scripts/robustness.py` → `results/robustness_main.json`; nguồn cung chung qua `run_experiments.py` → `results/shared_supply_*/`. Tóm tắt (Δ chi phí của IPPO, âm = IPPO rẻ hơn):
- Sức chứa 4 / 6 ngày: rẻ hơn EOQ, rẻ hơn hoặc ngang (s,S); so với các bản -N và -K: từ −0,9% đến +4,7%.
- Giao hàng dài hơn: rẻ hơn mọi bản (s,S) và EOQ; với hai bản Newsvendor chênh dưới 1%.
- Nhu cầu +20%: rẻ hơn cả 7 đối chứng cổ điển, 3,1–21,4%.
- Nhu cầu −20%: **đắt hơn** 6/7 đối chứng (4,2–8,7%) vì vẫn giữ fill 93,3%, cao hơn mức cần.
- Nguồn cung chung: rẻ hơn mọi đối chứng cổ điển, 1,1–15,3% ($\rho = 3$) và 2,8–22,4% ($\rho = 2$); Newsvendor dự báo vẫn rẻ hơn IPPO nhưng khoảng cách thu hẹp từ 8,6% xuống 6,1% và 3,5%.

### 6.9 Giai đoạn nhu cầu, bootstrap khối, sốc cầu (*demand regimes, block bootstrap, demand shocks*)

**(a) Định nghĩa.** Tách các ngày kiểm thử theo loại (ổn định/biến động, sự kiện, cuối tuần, mùa lễ...) và tạo sốc cầu nhân tạo để xem IPPO mạnh, yếu ở đâu. Bootstrap khối là cách ước lượng khoảng tin cậy khi các ngày liền nhau không độc lập.

**(b) Trực giác.** Điểm trung bình cả năm che mất chuyện một học sinh giỏi đề khó nhưng ẩu đề dễ.

**(c) Cơ chế.**
- Biến động mỗi ngày: $|D_t^{(w)}/\bar D_{28}^{(w)} - 1|$ trung bình trên 10 kho, chia tam phân vị (ổn định ≤ 20,3%, biến động > 30,8%).
- Bootstrap khối 7 ngày: lấy mẫu lại nguyên từng tuần, có hoàn lại, 2.000 lần, tính chênh lệch mỗi lần, lấy phân vị 2,5% và 97,5% làm khoảng tin cậy.
- Sốc: nhân nhu cầu của 28 ngày (ngày 1650–1677, từ 06/08/2015) với 1,5 / 0,5 / 2 / 3 / 4.

**(d) Ví dụ (ví dụ minh hoạ).** Có 4 tuần với chênh lệch −2%, +1%, −3%, −4%. Một lần bootstrap bốc 4 tuần có hoàn lại, ví dụ (tuần 1, tuần 1, tuần 3, tuần 4) → trung bình −2,75%. Lặp 2.000 lần, lấy phân vị 2,5% và 97,5%.

**(e) Trong dự án.** `scripts/regime_analysis.py` → `results/regime_analysis_main.json`. Kết quả chính (`main_s42`, Δ chi phí mỗi ngày):
- Cùng mức phục vụ: IPPO rẻ hơn (s,S) 8,9–14,7% và Newsvendor 4,7–9,8% ở **mọi** giai đoạn, mọi khoảng tin cậy không chứa 0.
- So trực tiếp: ngày ổn định và ngày thường IPPO **đắt hơn** Newsvendor theo nhóm 2,4% và 3,4% (có ý nghĩa); ngày sự kiện và cuối tuần IPPO rẻ hơn (s,S) 7,5% và 8,6%.
- Mùa lễ (61 ngày, 9 tuần) là điểm yếu nhất: fill 88,3%, đắt hơn Newsvendor theo nhóm 10,2% (có ý nghĩa).
- Sốc ×1,5: IPPO 83,5% trong sốc, phục hồi 93,3% sau sốc, chi phí trong sốc 5.451/ngày (thấp hơn (s,S) 6.552 và Newsvendor 6.278). Sốc giảm ×0,5: sau sốc IPPO giữ 90,8% còn (s,S) và Newsvendor rơi xuống 82,9% và 83,4%.
- Trong ứng dụng (một lượt chạy): IPPO cần 20 ngày để fill trung bình 7 ngày trở lại 85%, chậm hơn Newsvendor (10 ngày) và (s,S) (12 ngày), vì tác tử chỉ nhận ra nhu cầu tăng qua 7 ngày bán gần nhất.

### 6.10 Độ nhạy theo đơn giá (*cost-parameter sensitivity*)

**(a) Định nghĩa.** Kiểm tra kết luận có đổi không khi đơn giá chi phí khác đi.

**(b) Trực giác.** Đơn giá là giả định; nếu kết luận chỉ đúng với một bộ đơn giá thì kết luận yếu.

**(c) Cơ chế.** Ghi lại các đại lượng vật lý của mỗi chính sách trên miền kiểm thử (đơn vị–ngày lưu kho, đơn vị thiếu, số lần đặt, đơn vị tràn), rồi tính lại chi phí với 36 bộ đơn giá: $c_{lk}\in\{0{,}5; 1; 2\}$, $c_{th}\in\{5; 10; 20; 40\}$, $c_{dh}\in\{2; 5; 10\}$. Không huấn luyện hay tinh chỉnh lại.

**(d) Ví dụ (ví dụ minh hoạ).** Một chính sách có 1.000 đơn vị–ngày lưu kho, 50 đơn vị thiếu, 30 lần đặt, 0 tràn. Bộ (1; 10; 5): $1000 + 500 + 150 = 1.650$. Bộ (2; 5; 5): $2000 + 250 + 150 = 2.400$.

**(e) Trong dự án.** `scripts/sensitivity.py` → `results/sensitivity_main.json`. Cùng mức phục vụ: IPPO rẻ hơn mọi đối chứng cổ điển ở cả 36/36 bộ ((s,S) 9,4–19,4%; Newsvendor 3,1–16,0%); ngoại lệ là Newsvendor dự báo (chỉ 12/36). So trực tiếp: phụ thuộc tỷ số $c_{th}/c_{lk}$; rẻ hơn (s,S) ở 26/36, Newsvendor 24/36, (s,S) theo nhóm chỉ 18/36. Khi lưu kho đắt và thiếu hàng rẻ, (s,S) lại rẻ hơn. Hạn chế: chính sách giữ nguyên, chưa học lại theo đơn giá mới.

### 6.11 Hành vi chính sách, permutation importance, kẽ hở phần thưởng (*policy behavior, permutation importance, reward hacking*)

**(a) Định nghĩa.** Kiểm tra chính sách đã học có hợp lý về nghiệp vụ không, có "lách" phần thưởng không, và dựa vào đặc trưng nào. Permutation importance: xáo trộn một nhóm đặc trưng giữa các cặp rồi đo chi phí tăng bao nhiêu.

**(b) Trực giác.** Chi phí thấp chưa đủ: phải mở "hộp đen" ra xem nó đặt hàng có lý không, hay chỉ học mẹo.

**(c) Cơ chế.** Ba phép kiểm tra trên 10 lần đánh giá, so với (s,S) cùng mức phục vụ: xác suất đặt hàng theo số ngày tồn kho; phân bố fill của 300 cặp; xáo trộn từng nhóm đặc trưng (riêng nhóm lịch được thay bằng lịch của một ngày ngẫu nhiên).

**(d) Ví dụ (ví dụ minh hoạ).** Chi phí gốc 100. Xáo trộn đặc trưng X thì chi phí 150 → tầm quan trọng +50%. Xáo trộn Y thì chi phí 100,5 → +0,5%, gần như không dùng.

**(e) Trong dự án.** `scripts/policy_behavior.py` → `results/policy_behavior_main.json`.
- Hợp lý: còn 1–2 ngày hàng thì đặt gần 100%; còn trên 8 ngày chỉ đặt 8%; tương quan hạng Spearman giữa số ngày tồn kho và mức đặt −0,42 (của (s,S) cùng mức PV: −0,22). Chỉ dùng mức đặt lớn nhất ở 1,3% quyết định. Tràn kho 2,0% tổng chi phí (của (s,S) cùng mức PV: 9,4%). Khi mức đầy kho tăng từ 20% lên 95% (giữ các chiều khác ở trung vị), $S$ giảm từ 5,65 xuống 5,09 ngày nhu cầu.
- Điểm bất thường: khi tồn dưới 1 ngày chỉ đặt 73%, thấp hơn nhóm 1–2 ngày; nhóm chưa kiểm tra nguyên nhân.
- Kẽ hở: chỉ 12,0% số cặp có fill trong 85–88% (không "làm vừa đủ"), nhưng 28,7% số cặp dưới 85%, phân vị 10% là 71,2% (của (s,S) cùng mức PV: 6,3% và 87,0%). Tác tử tối ưu đúng hàm mục tiêu cấp hệ thống, còn hàm mục tiêu chưa đòi hỏi từng mặt hàng đạt mức tối thiểu.
- Permutation importance: quy mô +143,6%; tồn kho và vị thế +128,3%; lịch sử 7 ngày +49,3%; fill 30 ngày +13,7%; hàng đang về +8,6%; lịch (27 chiều) +5,3%; giá +0,8%; tín hiệu cấp kho −0,8%.
- Mâu thuẫn bề ngoài cần giải thích được: xáo trộn tín hiệu cấp kho khi suy luận gần như không đổi chi phí, nhưng bỏ nó khi huấn luyện (`abl_nowh`) làm chi phí +141,5%. Hai phép đo khác nhau: tín hiệu này có thể cần để *học* ra cách phối hợp, dù chính sách đã học không còn dựa nhiều vào nó khi *vận hành*.

### 6.12 Mốc biết trước nhu cầu (*perfect-information benchmark*)

**(a) Định nghĩa.** Một chính sách "ăn gian" biết đúng nhu cầu thật của các ngày sắp tới, dùng để đo thông tin tương lai đáng giá bao nhiêu. Không dùng được ngoài đời.

**(b) Trực giác.** Biết trước đề thi thì được bao nhiêu điểm; khoảng cách tới điểm đó cho biết còn có thể cải thiện bao nhiêu nhờ dự báo tốt hơn.

**(c) Công thức.** Công thức mức đặt mục tiêu (2.4) với $\hat\mu$ = nhu cầu thật, $z = 0$, $L$ chọn trên miền xác thực ($L = 3$). Thời gian giao hàng vẫn ngẫu nhiên và lượng đặt vẫn làm tròn về 6 mức, nên đây chưa phải chi phí thấp nhất có thể.

**(d) Ví dụ (từ kết quả).** $2.055.442/1.358.863 - 1 \approx +51{,}3\%$: IPPO chính đắt hơn mốc này khoảng một nửa.

**(e) Trong dự án.** `scripts/perfect_demand_benchmark.py` → `results/perfect_demand.json`: chi phí 1.358.863, fill 93,6%. Đây là lý do nhóm làm biến thể kết hợp dự báo (5.7).

### Câu hỏi tự kiểm tra — Cấp 6

1. Vì sao mọi chính sách được đánh giá trên cùng 30 hạt giống thời gian giao hàng?
   <details><summary>Đáp án</summary>Để mỗi hạt giống tạo một cặp quan sát, kiểm định theo cặp loại được ảnh hưởng của chuỗi thời gian giao hàng cụ thể.</details>
2. Vì sao giá trị p trong dự án không được dùng làm kết luận chung?
   <details><summary>Đáp án</summary>30 lần đánh giá dùng cùng 491 ngày nhu cầu, chỉ khác thời gian giao hàng, nên khoảng tin cậy hẹp hơn thực tế. Kết luận chung dựa trên số seed cùng dấu.</details>
3. Dấu "~" trong bảng cùng mức phục vụ nghĩa là gì?
   <details><summary>Đáp án</summary>Fill kiểm thử của cấu hình đối chứng lệch quá 0,2 điểm % so với IPPO, nên chi phí được nội suy trên đường biên.</details>
4. Vì sao ablation dùng abl_ref (1.000 tập) mà không dùng mô hình chính (10.000 tập) làm mốc?
   <details><summary>Đáp án</summary>Lịch giảm tốc độ học phụ thuộc tổng số tập; phải so cùng ngân sách và cùng seed.</details>
5. Mặt hàng chưa gặp: kết luận và giới hạn là gì?
   <details><summary>Đáp án</summary>Chi phí gần bằng mô hình đã thấy đủ 30 mặt hàng (+0,1%, p = 0,67). Giới hạn: 1 seed, 6 mặt hàng, đối chứng dưới 85% nên chi phí không cùng mức phục vụ.</details>
6. Khi nhu cầu giảm 20%, vì sao IPPO đắt hơn?
   <details><summary>Đáp án</summary>Vẫn giữ tồn kho đệm học cho mức nhu cầu cũ, fill 93,3% cao hơn mức cần; giới hạn chung khi phân phối nhu cầu dịch chuyển lâu dài, cần huấn luyện lại định kỳ.</details>
7. Vì sao dùng bootstrap khối 7 ngày thay vì lấy mẫu lại từng ngày?
   <details><summary>Đáp án</summary>Các ngày liền nhau có tự tương quan; lấy mẫu cả tuần giữ được quan hệ đó.</details>
8. Tín hiệu cấp kho: permutation importance −0,8% nhưng ablation +141,5%. Giải thích?
   <details><summary>Đáp án</summary>Permutation đo mức chính sách đã học dựa vào đặc trưng khi suy luận; ablation đo việc huấn luyện có học được không khi thiếu đặc trưng. Tín hiệu có thể cần cho quá trình học, dù chính sách cuối không dựa nhiều vào nó.</details>

---

## Kết quả chính

Nguồn: `rl_inventory/results/KET_QUA.txt` (cập nhật 2026-11-15). Chi phí là tổng chi phí vận hành trên miền kiểm thử (491 ngày, 300 cặp), trung bình 30 lần đánh giá; IPPO là trung bình 3 seed.

**Bảng 1 — So trực tiếp (Câu hỏi 1 và 4).** Δ = chênh lệch chi phí của IPPO so với chính sách ở dòng đó, âm là IPPO rẻ hơn; kết luận dựa trên số seed cùng dấu.

| Chính sách | Tổng chi phí | Fill | Δ IPPO chính (TB 3 seed) | Δ IPPO+DB (TB 3 seed) |
|---|---:|---:|---:|---:|
| IPPO chính | 2.055.442 ± 14.358 | 90,9% | — | −7,7% |
| IPPO+DB (kết hợp dự báo) | 1.897.517 ± 4.312 | 86,7% | +8,3% | — |
| EOQ | 2.500.198 | 89,5% | −17,8 (3/3 rẻ hơn) | −24,1 |
| (s,S) | 2.091.665 | 86,2% | −1,7 (3/3 rẻ hơn) | −9,3 |
| EOQ theo nhóm | 2.074.745 | 85,8% | −0,9 (2/3 rẻ hơn) | −8,5 |
| Newsvendor | 2.062.190 | 87,4% | −0,3 (không nhất quán) | −8,0 |
| (s,S) theo nhóm | 2.048.883 | 85,9% | +0,3 (không nhất quán) | −7,4 |
| (s,S) biết sức chứa | 2.039.654 | 85,6% | +0,8 (2/3 đắt hơn) | −7,0 |
| Newsvendor theo nhóm | 2.021.883 | 85,7% | +1,7 (3/3 đắt hơn) | −6,2 |
| Newsvendor dự báo | 1.892.876 | 85,5% | +8,6 (3/3 đắt hơn) | +0,2 (không nhất quán) |

(Dòng IPPO+DB ở cột Δ IPPO chính: $2.055.442/1.897.517 - 1 \approx +8{,}3\%$, tức IPPO chính đắt hơn IPPO+DB; con số báo cáo dùng là chiều ngược lại, IPPO+DB rẻ hơn IPPO chính 7,7%.)

**Bảng 2 — So ở cùng mức phục vụ (Câu hỏi 1).** Δ% chi phí của IPPO chính tại đúng fill của từng seed; "~" là nội suy, "—" là đối chứng không với tới mức fill này.

| Seed (fill IPPO) | EOQ | (s,S) | (s,S)-K | EOQ-N | (s,S)-N | NV | NV-N | NV-DB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 (90,6%) | −22,3 | −13,3~ | −8,6~ | −9,8 | −7,3~ | −8,0~ | −8,2~ | +4,3~ |
| 1 (91,3%) | — | −12,6~ | −9,3~ | −16,3 | −10,5 | −10,3 | −10,8 | +3,8~ |
| 2 (90,9%) | −29,2 | −13,7~ | −10,6~ | −11,6 | −8,6 | −9,5 | −9,6~ | +3,3~ |

IPPO+DB ở cùng mức phục vụ: rẻ hơn mọi đối chứng cổ điển 6,0–17,8%; so với Newsvendor dự báo +0,3 / +0,2 / −0,2%.

**Bảng 3 — Các câu hỏi còn lại (một dòng mỗi câu).**

| Câu | Kết quả |
|---|---|
| 2 | Nhóm $\bar D \ge 2$: IPPO hơn (s,S) cả fill lẫn chi phí. Nhóm < 0,5: fill 74,2% so với 84,3%. 28,7% số cặp dưới 85%. Mặt hàng chưa gặp: +0,1%, $p = 0{,}67$ so với mô hình đã thấy. |
| 3 | Phần thưởng toàn cục +419,6%, bỏ chuẩn hoá theo cặp +214,3% (TB 3 seed, so với `abl_ref`). |
| 4 | IPPO+DB rẻ hơn IPPO chính 7,7%, ngang Newsvendor dự báo; phần lớn lợi thế đến từ dự báo. |
| 5 | Nguồn cung chung: rẻ hơn mọi đối chứng cổ điển 1,1–22,4%. Nhu cầu −20%: đắt hơn 6/7 đối chứng. |

### Đọc kết quả thế nào

- Luôn đọc **chi phí cùng với fill**. So trực tiếp, IPPO đứng ở fill 90,9% còn các đối chứng mạnh đứng ở 85,6–87,4%, nên "ngang chi phí" ở đây thực chất là "cùng chi phí nhưng phục vụ cao hơn 4–5 điểm".
- Câu hỏi 1 hỏi "khi cùng mức phục vụ", nên Bảng 2 mới là câu trả lời; Bảng 1 là bối cảnh.
- Đối chứng chia theo **loại thông tin**: Newsvendor dự báo dùng thông tin tương lai mà IPPO chính không có, nên so công bằng với nó là IPPO+DB.
- Kết luận chung dựa trên **số seed cùng dấu**, không dựa trên giá trị $p$ (6.2).
- Ablation 1 seed có chênh lệch dưới 1,6% thì **chưa kết luận** được.

### Điểm mạnh (có số liệu đỡ)

- Ở cùng mức phục vụ, IPPO rẻ hơn mọi đối chứng cổ điển ở cả 3 seed (7,3–16,3%, EOQ trên 22%), giữ nguyên trên 36 bộ đơn giá và ở mọi giai đoạn nhu cầu.
- Mức phục vụ bền khi nhu cầu biến động và khi hồi phục sau sụt cầu; chi phí thấp hơn khi chống đỡ sốc tăng cầu.
- Một mạng dùng chung điều khiển được 300 cặp có nhu cầu từ dưới 0,1 tới khoảng 143 đơn vị/ngày; dùng được cho mặt hàng chưa gặp.
- Không huấn luyện lại vẫn rẻ hơn mọi đối chứng cổ điển khi các kho dùng chung nguồn cung, dù đối chứng được tinh chỉnh lại.
- Giao thức đánh giá chặt: miền kiểm thử tách riêng, đối chứng tinh chỉnh cùng tiêu chí, so cùng mức phục vụ, 3 seed, kiểm định theo cặp.

### Hạn chế (nói thẳng)

- **IPPO không phải tốt nhất mọi mặt.** So trực tiếp, IPPO chính đắt hơn Newsvendor theo nhóm (+1,7%, 3/3 seed) và Newsvendor dự báo (+8,6%). Khi nhu cầu ổn định, ngày thường và mùa lễ, Newsvendor theo nhóm rẻ hơn có ý nghĩa.
- **Đóng góp riêng của RL khi đã có dự báo còn nhỏ:** IPPO+DB chỉ ngang Newsvendor dự báo, và mô hình được chọn nằm ở tập 25–50, rất sớm.
- **Mức phục vụ không đồng đều:** 28,7% số cặp dưới 85%, tập trung ở nhóm bán chậm; mục tiêu 85% chỉ đạt ở cấp hệ thống.
- **Ít seed:** 3 seed cho kết quả chính; phần lớn ablation và các phân tích sâu chỉ 1 seed, 1.000 tập.
- **Chưa so với phối hợp tường minh** (Critic tập trung, CTDE).
- **Phạm vi:** nguồn cung chung chỉ đánh giá zero-shot; không chuyển hàng ngang, không đa cấp; 6 mức đặt; đặc trưng lịch và giá gần như không được khai thác.
- **Dữ liệu:** M5 ghi doanh số chứ không phải nhu cầu thật; 10 cửa hàng được coi là 10 kho; sức chứa và đơn giá là giả định; chỉ kiểm chứng trên mô phỏng.

---

## 20 câu hỏi có thể bị hỏi

**1. Bài toán của đề tài là gì, nói trong ba câu?**
Mỗi ngày quyết định lượng đặt hàng cho 30 mặt hàng ở 10 kho (300 cặp), nhu cầu lấy từ dữ liệu bán lẻ M5 của Walmart. Mục tiêu là giảm tổng chi phí lưu kho, thiếu hàng, đặt hàng và tràn kho, với ràng buộc tỷ lệ đáp ứng toàn hệ thống ≥ 85%. Các mặt hàng trong cùng kho dùng chung sức chứa nên quyết định của chúng ảnh hưởng lẫn nhau.

**2. Vì sao dùng học tăng cường mà không dùng quy hoạch động hay học có giám sát?**
Không có nhãn "lượng đặt đúng" cho từng ngày, chỉ biết chi phí sau khi hành động, và quyết định có hệ quả trễ 1–3 ngày, nên học có giám sát không áp dụng được. Quy hoạch động không khả thi vì mỗi tác tử có quan sát liên tục 44 chiều, có 300 tác tử, và phân phối nhu cầu M5 không có dạng đóng. RL học trực tiếp từ tương tác với mô phỏng.

**3. Có bao nhiêu tác tử, mỗi tác tử là gì, và vì sao chia như vậy?**
300 tác tử, mỗi tác tử là một cặp (kho, mặt hàng), chọn 1 trong 6 mức đặt mỗi ngày. Đây là cách chia theo điểm ra quyết định, khớp với nghiệp vụ: người phụ trách một mặt hàng ở một kho là người đặt hàng. Tác tử nhận đúng chi phí do quyết định của mình gây ra nên tín hiệu học rõ.

**4. 300 tác tử dùng chung một mạng thì có còn là đa tác tử không?**
Có. Mỗi tác tử quan sát riêng (44 chiều của cặp mình), ra quyết định riêng, nhận phần thưởng riêng và tính lợi thế riêng; chỉ trọng số là dùng chung. Gộp thành một tác tử thì không gian hành động là $6^{300}$; chia sẻ tham số giữ mỗi tác tử chọn trong 6 hành động. Các tác tử còn ảnh hưởng nhau qua sức chứa kho dùng chung.

**5. Chữ "I" trong IPPO nghĩa là gì?**
*Independent*: mỗi tác tử chạy PPO như một bài toán riêng, coi tác tử khác là một phần môi trường. Trong dự án, độc lập khi ra quyết định và khi tính GAE (riêng từng cặp), nhưng không độc lập về tham số. Hạn chế lý thuyết là môi trường không dừng, nhưng thực nghiệm (de Witt 2020, Yu 2022) cho thấy IPPO vẫn hiệu quả trên bài toán hợp tác.

**6. Quan sát 44 chiều gồm những gì? Vì sao không đưa nhu cầu hôm nay vào?**
Tồn kho, vị thế tồn kho, nhu cầu 7 ngày, hàng đang về 3 ngày, fill 30 ngày, quy mô nhu cầu, mức đầy kho, tỷ trọng trong kho, mức giảm giá, thứ trong tuần (7), lịch (20). Nhu cầu hôm nay phát sinh sau khi đặt hàng, đưa vào là rò rỉ tương lai. Thời gian giao của đơn sắp đặt cũng không có vì chỉ biết sau khi đặt.

**7. Phần thưởng gồm những gì? Phạt 85% có phải chi phí thứ năm không?**
Phần thưởng = −(lưu kho + thiếu hàng + đặt hàng + tràn kho + phạt mức phục vụ) của riêng cặp, chia cho mẫu số $c_{th}\bar D + c_{dh}$. Phạt mức phục vụ ($\phi_{dv} = 3$, trên fill cửa sổ 30 ngày) chỉ là tín hiệu huấn luyện để đưa ràng buộc 85% vào dưới dạng ràng buộc mềm. Khi báo cáo, chi phí vận hành chỉ gồm 4 khoản; tính khả thi kiểm ở khâu chọn mô hình.

**8. Vì sao phải chuẩn hoá phần thưởng theo từng cặp?**
Phần thưởng thô của các cặp chênh nhau tới 4 bậc độ lớn (mặt hàng 0,2/ngày so với 143/ngày); Critic dùng chung sẽ chỉ khớp vài cặp lớn. Chia cho chi phí "một ngày xấu" của chính cặp đó đưa mọi cặp về cùng thang. Bằng chứng: bỏ chuẩn hoá (`abl_q3`) làm chi phí tăng trung bình 214,3% ở cả 3 seed, dù EV của Critic lên 1,00.

**9. Vì sao không dùng phần thưởng toàn cục cho "đúng" mục tiêu hệ thống?**
Mỗi tác tử nhận cùng một tín hiệu tổng thì không biết đóng góp của mình (bài toán xác định đóng góp). Thí nghiệm `abl_global` với 3 seed: chi phí tăng 253–556% (TB 419,6%), 2/3 seed không đạt 85% trên miền xác thực. Tổng các phần thưởng cục bộ vẫn bằng phần thưởng chung, nên mục tiêu hệ thống không bị bỏ.

**10. So với đối chứng thì IPPO rẻ hơn bao nhiêu? Có phải rẻ nhất không?**
Ở cùng mức phục vụ, IPPO rẻ hơn mọi đối chứng cổ điển 7,3–16,3% ở cả 3 seed, EOQ trên 22%. So trực tiếp thì không rẻ nhất: rẻ hơn (s,S) 1,7% và EOQ 17,8%, nhưng đắt hơn Newsvendor theo nhóm 1,7% và Newsvendor dự báo 8,6%; đổi lại fill cao hơn 4–5 điểm (90,9% so với 85,6–87,4%). Chính sách duy nhất rẻ hơn IPPO ở cùng mức phục vụ là Newsvendor dự báo (+3,3% đến +4,3%).

**11. "So ở cùng mức phục vụ" làm cụ thể thế nào? Có bị thiên vị IPPO không?**
Quét lưới mịn tham số đối chứng trên miền xác thực, giữ đường biên chi phí–fill, đánh giá lại trên miền kiểm thử, rồi đọc chi phí tại đúng fill của IPPO (dải ±0,2 điểm, nội suy nếu lệch, ghi "—" nếu không với tới). Tham số đối chứng chọn trên miền xác thực, không trên miền kiểm thử. Báo cáo ghi rõ ô nào nội suy, và cũng báo cả phép so trực tiếp, nơi IPPO không thắng mọi đối chứng.

**12. Đối chứng có bị làm yếu không?**
Không: mọi đối chứng được tìm kiếm lưới trên miền xác thực theo đúng tiêu chí chọn IPPO (rẻ nhất trong các cấu hình đạt 85%). Có bản theo 4 nhóm quy mô (-N), bản biết sức chứa (-K) và bản dùng dự báo LightGBM. Các bản -N đứng ở fill xác thực 85,0–85,3%, tức đã được đẩy sát ranh giới ràng buộc.

**13. Vì sao Newsvendor tinh chỉnh ra CR = 0,60 mà lý thuyết là 0,909?**
CR lý thuyết là mức phục vụ chu kỳ α của bài toán một kỳ. Môi trường ở đây nhiều kỳ, có hàng đang về, có sức chứa và mất đơn, và đo bằng fill β chứ không phải α. Tiêu chí "rẻ nhất trong các cấu hình đạt 85%" đẩy tham số về sát ngưỡng; điều này khớp nhận định của Zipkin (2008) rằng chính sách cổ điển không còn tối ưu khi thiếu hàng làm mất đơn.

**14. Vì sao chỉ 3 seed? Kết luận có đủ tin cậy không?**
Mỗi seed mô hình chính mất khoảng 4 giờ, mỗi seed IPPO+DB khoảng 8 giờ trên GPU laptop. Kết luận dựa trên quy tắc đặt trước: vững khi cả 3 seed cùng dấu và có ý nghĩa; độ lệch chuẩn chi phí giữa seed chỉ 14.358 (khoảng 0,7%). Đây vẫn là hạn chế được nêu rõ, nhất là các ablation chỉ 1 seed.

**15. Vì sao giá trị p rất nhỏ (cỡ 10⁻¹⁶) mà nhóm vẫn nói thận trọng?**
30 lần đánh giá dùng cùng 491 ngày nhu cầu, chỉ khác thời gian giao hàng, nên các lần không độc lập hoàn toàn và khoảng tin cậy hẹp hơn thực tế. Vì vậy p chỉ dùng để so trong từng seed; kết luận chung dựa trên số seed cùng dấu. Với phân tích theo giai đoạn, nhóm dùng bootstrap khối 7 ngày để giữ tự tương quan.

**16. Kết hợp dự báo (Câu 4) mang lại gì? RL đóng góp gì khi đã có dự báo?**
IPPO+DB rẻ hơn IPPO chính 7,7% và rẻ hơn mọi đối chứng cổ điển 6,2–24,1%, nhưng chỉ ngang Newsvendor dự báo (+0,2%). Cố định $z$ thì biến thể trùng Newsvendor dự báo, nên phần lớn lợi thế đến từ dự báo. RL đóng góp ở việc tự chọn $z$ theo từng cặp, từng ngày mà không cần quét lưới; chưa tạo khoảng cách chi phí đáng kể so với một cấu hình dự báo đã tinh chỉnh.

**17. Vì sao nhóm bán chậm có fill thấp? Đó có phải lỗi không?**
Với mặt hàng bán 0,3/ngày, một lần đặt (5) tốn xấp xỉ thiếu hàng gần hai ngày (3/ngày), nên giữ fill cao cho nhóm này đắt hơn phần thiệt hại tránh được. Fill hệ thống có trọng số theo khối lượng, nên tác tử đạt mục tiêu chung bằng cách phục vụ rất tốt nhóm bán nhanh. Tác tử tối ưu đúng hàm mục tiêu được giao (28,7% số cặp dưới 85%); muốn mọi mặt hàng đạt mức tối thiểu thì phải đặt ràng buộc ở cấp cặp, nằm ngoài phạm vi đề tài.

**18. Tác tử có thực sự phối hợp qua sức chứa không?**
Có bằng chứng một phần: khi mức đầy kho tăng từ 20% lên 95%, mức đặt tối đa giảm từ 5,65 xuống 5,09 ngày nhu cầu, 4 cặp ngừng đặt hẳn; tràn kho chỉ 2,0% tổng chi phí so với 9,4% của (s,S) cùng mức PV. Bỏ tín hiệu cấp kho khi huấn luyện làm chi phí tăng 141,5%. Nhưng xáo trộn tín hiệu này khi suy luận gần như không đổi chi phí, nên chưa thể quy toàn bộ lợi thế cho phối hợp qua sức chứa; nhóm nói rõ điều này.

**19. Mô hình có bền khi điều kiện thay đổi không?**
Không huấn luyện lại, IPPO vẫn rẻ hơn (s,S) và EOQ khi đổi sức chứa (4, 6 ngày) và thời gian giao hàng (luôn 3, hoặc 2–3 ngày), rẻ hơn cả 7 đối chứng cổ điển khi nhu cầu +20%. Với nguồn cung chung, IPPO rẻ hơn mọi đối chứng cổ điển 1,1–22,4% dù đối chứng được tinh chỉnh lại. Điểm yếu: nhu cầu −20% thì đắt hơn 6/7 đối chứng (4,2–8,7%) vì vẫn giữ fill 93,3%; cần huấn luyện lại định kỳ khi nhu cầu dịch chuyển lâu dài.

**20. Nếu làm tiếp, ưu tiên gì? Áp dụng cho Việt Nam thì sao?**
Ưu tiên ràng buộc mức phục vụ ở cấp từng mặt hàng, thử Critic tập trung (CTDE), và huấn luyện lại trong điều kiện nguồn cung chung; các hướng cần dữ liệu thật (chi phí thật, nhu cầu bị cắt do hết hàng, chuyển hàng giữa kho) nằm ở bảng hướng phát triển của `C5.tex`. Áp dụng cho Việt Nam cần huấn luyện lại trên dữ liệu bán hàng trong nước và thay vector lịch Hoa Kỳ (SNAP, sự kiện) bằng lịch lễ Việt Nam; kiến trúc và quy trình huấn luyện giữ nguyên. Về ứng dụng, kết quả gợi ý nên đầu tư dự báo trước, rồi để RL chọn mức an toàn có tính tới sức chứa.

---

## Phụ lục A — Khái niệm đã bỏ qua và lý do

- **TRPO, QMIX, MAPPO chi tiết; Wolpert–Tumer difference reward; PBRS chi tiết:** chỉ nhắc khi cần vì dự án không dùng; báo cáo chỉ dẫn để định vị.
- **Phân loại nhu cầu Syntetos (smooth, erratic, intermittent, lumpy) và Croston:** chỉ nhắc ở 1.7; dự án không dùng phương pháp dự báo theo phân loại này.
- **Các tuỳ chọn có trong code nhưng đã bỏ khỏi đợt thực nghiệm:** Critic theo kho (`critic_context`), nhóm tham số (`param_groups`), phạt Lagrange theo cặp (`lagrange_per_pair`), quan sát có dự báo cho mô hình chính (U1), hệ số an toàn cho (s,S) (U2). README mục 5 ghi rõ đã bỏ; không có kết quả nên không đưa vào.
- **Chi tiết cài đặt Adam, khởi tạo trực giao, value clipping:** chỉ nêu tên ở 3.5–4.7, không đi sâu vì ít khả năng bị hỏi riêng.
- **Hai công trình gần nhất (Zhu & Wu; Nam và cộng sự) và tổng quan tài liệu:** xem `C2.tex`; tài liệu này tập trung vào dự án.

## Phụ lục B — Chỗ các nguồn lệch nhau

1. **Tên seed.** Code và `KET_QUA.txt`: seed 42, 1, 2. Báo cáo: "hạt giống 1, 2, 3". Đối chiếu số cho thấy hạt giống 1 = seed 42, 2 = seed 1, 3 = seed 2 (ví dụ: hạt giống 1 có chi phí 2.052.496 = `main_s42`). Khi trả lời hội đồng cần dùng thống nhất một cách gọi.
2. **Entropy cuối huấn luyện.** `C4.tex`: 0,138 (tập cuối, seed 42), hai seed còn lại 0,126 và 0,125. `KET_QUA.txt` mục 7: 0,128 / 0,127 / 0,126 (trung bình 100 tập cuối). Hai nguồn đo hai đại lượng khác nhau nên lệch nhẹ; nếu bị hỏi nên nói rõ đang dùng định nghĩa nào.
3. **Fill của IPPO seed 42.** Bảng chính: 90,6% (30 lần đánh giá). Phần kiểm tra hành vi chính sách: 90,7% (10 lần đánh giá). Lệch do số lần đánh giá khác nhau.
4. **`docs/van_dap.md` đã cũ.** Ghi "cập nhật 24/09/2026", số đánh dấu (★) theo protocol cũ (3 seed × 1.000 episode). Không dùng số trong file này; dùng `KET_QUA.txt`.
5. **Thời gian huấn luyện.** README: mô hình chính "khoảng 4 giờ/seed", ablation "khoảng 25 phút/lần". `KET_QUA.txt` mục 7 (phiên cuối): 219–280 phút cho mô hình chính, 22–34 phút cho ablation. README là số làm tròn.
6. **Sức chứa mặc định.** Code `env/inventory_env.py` có giá trị mặc định `capacity_cover_days = 8.0` khi config không ghi; `config.yaml` đặt 5.0 và mọi thực nghiệm dùng config này. Không mâu thuẫn về kết quả, chỉ cần biết khi đọc code.
7. **Hai mốc dự báo đơn giản khác nhau (dễ nhầm).** Mẫu số của RMSSE dùng cách "hôm nay = hôm qua" trên miền huấn luyện (`C2.tex`), còn số trong ngoặc ở `KET_QUA.txt` (1,187) là RMSSE của cách dự báo ngây thơ theo mùa "cùng thứ tuần trước" (`C4.tex`). Không mâu thuẫn, nhưng cần phân biệt khi trả lời.

8. **Mặt hàng chưa gặp so với Newsvendor theo nhóm.** `C4.tex` (mục mặt hàng chưa gặp) ghi mô hình hold-out "đắt hơn Newsvendor theo nhóm 3,3%". `KET_QUA.txt` mục 2b ghi +3,4% cho dòng hold-out; +3,3% là của dòng `main_s42`. Có vẻ báo cáo lấy nhầm dòng; nên sửa `C4.tex` thành 3,4%.

Trong các số đã đối chiếu cho tài liệu này, không thấy chỗ lệch nào khác giữa `KET_QUA.txt` và `C4.tex`, `C5.tex`.

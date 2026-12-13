# Kết quả đo quy mô, tác tử theo ngành hàng và sốc cầu (12/2026)

Sinh tự động bởi `rl_inventory/scripts/viet_bao_cao_quy_mo.py` lúc 2026-12-12 23:10. Mọi con số lấy từ file trong `rl_inventory/results/`; chạy lại script sau khi chạy lại thí nghiệm.

## 1. Máy, phần mềm và lệnh tái lập

- CPU: AMD Ryzen 7 6800H with Radeon Graphics (16 luồng); RAM 15,2 GB (còn trống 4,6 GB lúc đo); GPU: NVIDIA GeForce RTX 3050 Laptop GPU 4,0 GB.
- Windows-11-10.0.26300-SP0; Python 3.12.2, numpy 2.2.6, torch 2.6.0+cu124.
- Mã nguồn lúc đo: `93c1019-dirty` (hậu tố `-dirty`: có thay đổi chưa commit, là các file của đợt này).

Lệnh tái lập (chạy trong `rl_inventory/`, đặt `PYTHONIOENCODING=utf-8` trên Windows):

```
# Phần 1: tài nguyên theo số tác tử (~25 phút, máy không chạy việc khác)
python scripts/scalability_benchmark.py
# Phần 3: tác tử theo ngành hàng / phòng ban (mỗi lần ~14 phút trên GPU)
python configs/make_configs.py
python scripts/run_experiments.py train abl_cat
python scripts/run_experiments.py train abl_dept
python scripts/evaluate.py --config configs/ablation_agent_unit_category.yaml --checkpoint checkpoints/best_model_abl_cat.pth --episodes 30 --tag abl_cat
python scripts/evaluate.py --config configs/ablation_agent_unit_department.yaml --checkpoint checkpoints/best_model_abl_dept.pth --episodes 30 --tag abl_dept
python scripts/analyze_scale_groups.py --config <config> --checkpoint <checkpoint> --tag <abl_ref|abl_cat|abl_dept>
python scripts/so_sanh_don_vi_tac_tu.py
# Phần 4: sốc cầu (mỗi seed s in 42 1 2)
python scripts/regime_analysis.py --checkpoint checkpoints/best_model_main_s<s>.pth --iso_tag main_s<s> --bo_b1 --khong_gian_doan --shock_factors 0.5 1.5 2 3 4 --shock_len 28 --quan_sat_sau 56 --tag soc_v2_s<s>
python scripts/regime_analysis.py ... --shock_factors 1.5 0.7 --shock_len 120 --quan_sat_sau 56 --tag dich_chuyen_s<s>
python scripts/regime_analysis.py ... --shock_factors 1.5 0.7 --den_het --tag dich_chuyen_het_s<s>
python scripts/tong_hop_soc_cau.py
python scripts/viet_bao_cao_quy_mo.py
```

## 2. Tài nguyên theo số tác tử (Phần 1)

**Dữ liệu ghép lặp.** Với N khác 300, nhu cầu và giá của 30 mặt hàng thật được ghép lặp theo trục mặt hàng (`np.tile`). Các số dưới đây chỉ đo thời gian và bộ nhớ, không nói gì về chất lượng chính sách ở N lớn.

Mỗi phép đo: 3 lần khởi động, 5 lần đo, báo trung vị (khoảng tứ phân vị trong `scalability.csv`). Vòng huấn luyện dùng cấu hình hiện tại (1024 bước, 4 epoch, lô 16.384), `target_kl` đặt rất lớn trong bản sao cấu hình để số lần cập nhật cố định. Suy luận = chép quan sát (N, 44) sang thiết bị, Actor, argmax, chép về. Mỗi mức N chạy trong một tiến trình riêng.

| N (cặp) | Bước mô phỏng (ms) | µs/cặp | Suy luận GPU (ms) | Suy luận CPU (ms) | RAM đỉnh suy luận (GB) | Vòng huấn luyện 1024 bước (s) | RAM đỉnh huấn luyện (GB) | VRAM đỉnh (GB) | Vòng 256 bước (s) |
|---|---|---|---|---|---|---|---|---|---|
| 300 | 0,265 | 0,88 | 0,437 | 0,201 | 0,75 | 2,42 | 1,52 | 0,13 | - |
| 1.000 | 0,360 | 0,36 | 0,311 | 0,468 | 0,76 | 3,98 | 1,66 | 0,27 | - |
| 3.000 | 0,628 | 0,21 | 0,626 | 1,264 | 0,79 | 7,87 | 2,11 | 0,73 | 1,97 |
| 5.000 | 0,883 | 0,18 | 0,425 | 1,910 | 0,82 | 12,16 | 2,58 | 1,21 | 3,00 |
| 10.000 | 2,307 | 0,23 | 0,775 | 4,359 | 0,91 | 24,20 | 3,70 | 2,39 | 5,81 |
| 20.000 | 4,703 | 0,24 | 1,161 | 7,613 | 1,08 | không chạy (vượt ngưỡng bộ nhớ) | - | - | 11,16 |
| 30.490 | 6,973 | 0,23 | 1,543 | 11,801 | 1,25 | không chạy (vượt ngưỡng bộ nhớ) | - | - | 16,72 |

**Số tác tử tối đa trên máy này** (ngưỡng an toàn: RAM ≤ 4,02 GB, tức min(70% RAM, phần RAM đang trống − 0,5 GB); VRAM ≤ 3,03 GB):

- (i) Suy luận (mô phỏng + chọn hành động): **≥ 30.490 cặp** (mức lớn nhất đã thử, bằng toàn bộ 3.049 mặt hàng M5 × 10 kho); RAM đỉnh tăng chậm, chủ yếu là dữ liệu.
- (ii) Huấn luyện với 1024 bước mỗi lần thu thập: **10.000 cặp**; mức kế tiếp (20.000) bị bỏ qua vì ước lượng RAM vượt ngưỡng. Ngoại suy tuyến tính bộ nhớ cho giới hạn khoảng 11.408 cặp với phần RAM đang trống.
- (iii) Huấn luyện khi giảm số bước thu thập: 256 bước → **≥ 30.490 cặp**, 128 bước → **≥ 30.490 cặp** (ngoại suy: khoảng 38.189 và 61.879 cặp). Thời gian một vòng tỷ lệ gần đúng tuyến tính với số bước, nhưng mỗi vòng ngắn hơn cũng ít mẫu hơn; tổng thời gian để đạt cùng số mẫu gần như không đổi.
- Để `_flat_cache` ở CPU khi tác tử chạy trên GPU thì phải sửa `RolloutBuffer.get_batches` (chép từng lô sang GPU); đợt này chỉ ghi đề xuất, không sửa.

Khớp tuyến tính y ≈ a + b·N:

| Đại lượng | a | b (mỗi cặp) | R² | Lệch tương đối lớn nhất |
|---|---|---|---|---|
| Bước mô phỏng | 0,024 ms | 0,229 µs | 0,9965 | 65% |
| Suy luận GPU | 0,367 ms | 0,039 µs | 0,9571 | 32% |
| Suy luận CPU | 0,131 ms | 0,383 µs | 0,9981 | 22% |
| Vòng huấn luyện 1024 bước | 1,483 s | 2,240 ms | 0,9979 | 11% |
| Vòng huấn luyện 256 bước | 0,370 s | 0,537 ms | 0,9999 | 2% |
| RAM đỉnh huấn luyện 1024 bước | 1,44 GB | 237,5 KB | 0,9999 | 1% |
| VRAM đỉnh huấn luyện 1024 bước | 0,04 GB | 245,6 KB | 0,9998 | 14% |
| RAM đỉnh suy luận | 0,74 GB | 17,5 KB | 0,9999 | 0% |

Ở 300 cặp, một vòng huấn luyện gồm thu thập 74%, tính GAE 0,7%, cập nhật mạng 25% thời gian. Từ khoảng 3.000 cặp trở lên, cập nhật mạng chiếm phần lớn vì số lô tăng theo N trong khi mô phỏng được véc-tơ hóa.
Số tham số đo ở mọi mức: 45.447 (không đổi theo N).

Hình: `rl_inventory/results/scalability_time.png`, `rl_inventory/results/scalability_memory.png`.

## 3. Tác tử theo ngành hàng và phòng ban (Phần 3, thí nghiệm thăm dò)

Một seed (42), 1.000 tập, cấu hình `abl_ref` chỉ đổi `env.agent_unit`; đánh giá 30 tập trên miền kiểm thử với cùng danh sách seed đánh giá. Quy ước: chênh lệch chi phí dưới 1,6% ghi "chưa kết luận".

| Biến thể | Đơn vị ra quyết định | Tổng chi phí miền kiểm thử | So với theo cặp | Mức đáp ứng | Tỷ lệ cặp < 85% | Thời gian huấn luyện (phút) | Thời gian mỗi tập (s, trung vị) | Một vòng huấn luyện (s) | RAM / VRAM một vòng (GB) | Tham số |
|---|---|---|---|---|---|---|---|---|---|---|
| Cặp kho - mặt hàng (`abl_ref`) | 300 | 2.183.787 | +0,0% | 91,4% | 28,0% | 21,6 | 1,00 | 2,42 | 1,52 / 0,13 | 45.447 |
| Kho - phòng ban (`abl_dept`) | 70 | 6.062.350 | +177,6% | 33,7% | 86,1% | 13,8 | 0,70 | 2,16 | 1,45 / 0,09 | 45.447 |
| Kho - ngành hàng (`abl_cat`) | 30 | 5.937.598 | +171,9% | 34,7% | 90,4% | 13,2 | 0,70 | 2,02 | 1,44 / 0,08 | 45.447 |

Theo 4 nhóm quy mô cầu (mức đáp ứng gộp của nhóm / chi phí cục bộ mỗi cặp mỗi tập, gồm phạt mức phục vụ):

| Biến thể | Rất thấp (<0,5) | Thấp (0,5-2) | Trung bình (2-10) | Cao (>=10) |
|---|---|---|---|---|
| `abl_ref` | 74,8% / 3.173 | 83,9% / 4.320 | 90,8% / 9.982 | 96,4% / 63.735 |
| `abl_dept` | 42,6% / 9.319 | 35,3% / 16.215 | 39,3% / 60.116 | 29,6% / 499.975 |
| `abl_cat` | 39,7% / 9.824 | 28,9% / 17.412 | 35,6% / 63.115 | 35,6% / 440.917 |

**Đọc kết quả.**
- `abl_dept` (70 tác tử): chi phí +177,6% so với theo cặp, mức đáp ứng -57,7 điểm phần trăm, rẻ hơn theo cặp ở 0/30 tập đánh giá → đắt hơn abl_ref.
- `abl_cat` (30 tác tử): chi phí +171,9% so với theo cặp, mức đáp ứng -56,7 điểm phần trăm, rẻ hơn theo cặp ở 0/30 tập đánh giá → đắt hơn abl_ref.
- Ghi chú huấn luyện: cả hai biến thể gom nhóm **không có lần đánh giá trên miền xác thực nào đạt mức đáp ứng 85%** trong 1.000 tập, nên `best_model` của chúng là bản dự phòng chọn theo mức đáp ứng cao nhất (cơ chế sẵn có của `train.py`). Theo cặp đạt 85% lần đầu ở tập 75.
- Cơ chế: một tác tử ra một mức đặt tương đối chung cho cả nhóm, nên mọi mặt hàng trong nhóm cùng đặt hoặc cùng không đặt trong một ngày. Mức cầu trung bình (đoạn huấn luyện) giữa mặt hàng lớn nhất và nhỏ nhất trong cùng ngành, cùng kho, chênh nhau 328 lần ở FOODS; 24 lần ở HOBBIES; 32 lần ở HOUSEHOLD (trung vị giữa các kho); đặt hằng ngày thì mặt hàng bán chậm (làm tròn lên ít nhất 1 đơn vị) chiếm sức chứa và gây tràn kho, không đặt thì mặt hàng bán nhanh hết hàng. Chính sách hằng số cùng mức cho mọi cặp cho mức đáp ứng như nhau ở hai kiểu môi trường (kiểm tra cơ chế mở rộng hành động là đúng).
- Tài nguyên: gom nhóm giảm số mẫu mỗi lần cập nhật 10 lần (ngành hàng) nhưng thời gian một vòng chỉ giảm 17%, vì phần thu thập (mô phỏng đủ 300 cặp) chiếm phần lớn; số tham số không đổi. Lợi ích tính toán nhỏ so với mất mát về chất lượng.

Hình: `rl_inventory/results/agent_unit_tradeoff.png`; số liệu: `agent_unit_compare.json`, `agent_unit_compare.csv`.

## 4. Sốc cầu và dịch chuyển mức cầu kéo dài (Phần 4)

Đánh giá lại checkpoint mô hình chính của các seed 42, 1, 2 (không huấn luyện lại), 30 tập trên toàn miền kiểm thử mỗi seed; sốc bắt đầu ngày 1.650, kéo dài 28 ngày (sốc ngắn), 120 ngày, hoặc đến hết miền kiểm thử (dịch chuyển mức cầu). Dự báo LightGBM được tính lại trên chuỗi cầu đã sốc cho các đối chứng dùng dự báo.

**Số ngày hồi phục**: số ngày k nhỏ nhất sau khi sốc kết thúc để mức đáp ứng trung bình trượt 7 ngày (chỉ gồm ngày sau sốc) không thấp hơn mức 28 ngày trước sốc quá 1 điểm phần trăm; chỉ số thứ hai: chi phí mỗi ngày trung bình trượt 7 ngày nằm trong ±5% mức trước sốc. Không đạt trong 56 ngày quan sát thì ghi "không hồi phục".

Đối chứng tốt nhất (cùng mức phục vụ, chi phí trong và sau sốc thấp nhất) theo hệ số sốc ngắn: ×0,5: Newsvendor dự báo biết sức chứa (cùng mức PV); ×1,5: Newsvendor dự báo biết sức chứa (cùng mức PV); ×2,0: Newsvendor dự báo biết sức chứa (cùng mức PV); ×3,0: Newsvendor dự báo biết sức chứa (cùng mức PV); ×4,0: Newsvendor dự báo biết sức chứa (cùng mức PV)

Bảng kiểm chứng phát biểu (chép nguyên từ `results/soc_cau_kiem_chung.md`):

Sinh tự động bởi `scripts/tong_hop_soc_cau.py` từ `results/regime_analysis_<tag>_s<seed>.json`. Không huấn luyện lại; 30 tập đánh giá trên toàn miền kiểm thử mỗi seed huấn luyện.

Quy ước kết luận: đúng ở mọi trường hợp = **được số liệu ủng hộ**; đúng ở dưới một nửa trường hợp = **không**; còn lại = **chưa đủ (chỉ đúng một phần)**. Đối chứng cổ điển gồm 3 đối chứng tinh chỉnh trực tiếp (EOQ, (s,S), Newsvendor) và các đối chứng chỉnh cùng mức phục vụ với IPPO; các đối chứng khác (theo nhóm, biết sức chứa, dùng dự báo) báo riêng ở cột cuối.

| Phát biểu | Kết luận | Số trường hợp đúng | Đối chứng khác (theo nhóm, biết sức chứa, dự báo) |
|---|---|---|---|
| (1) IPPO có chi phí mỗi ngày thấp hơn mọi đối chứng cổ điển trong và sau sốc ở hệ số 1,5; 2; 3; 4 | **chưa đủ (chỉ đúng một phần)** | 258/280 | chưa đủ (chỉ đúng một phần) (90/144) |
| (2) IPPO hồi phục mức đáp ứng nhanh hơn (ít ngày hơn) từng đối chứng cổ điển, sốc tăng cầu | **chưa đủ (chỉ đúng một phần)** | 89/140 | không (3/72) |
| (2b) IPPO hồi phục không chậm hơn từng đối chứng cổ điển, sốc tăng cầu | **được số liệu ủng hộ** | 140/140 | được số liệu ủng hộ (72/72) |
| (3) Đối chứng cổ điển có mức đáp ứng thấp hơn IPPO trong sốc tăng cầu | **chưa đủ (chỉ đúng một phần)** | 117/140 | chưa đủ (chỉ đúng một phần) (64/72) |
| (5a) Sốc giảm cầu ×0,5: IPPO rẻ hơn mọi đối chứng cổ điển trong và sau sốc | **chưa đủ (chỉ đúng một phần)** | 39/70 | chưa đủ (chỉ đúng một phần) (18/36) |
| (5b) Sốc giảm cầu ×0,5: IPPO hồi phục không chậm hơn từng đối chứng cổ điển | **chưa đủ (chỉ đúng một phần)** | 30/35 | chưa đủ (chỉ đúng một phần) (16/18) |

### (4) Kết quả có vững qua các seed không

- (1) IPPO có chi phí mỗi ngày thấp hơn mọi đối chứng cổ điển trong và sau sốc ở hệ số 1,5; 2; 3; 4: seed 42: chưa đủ (chỉ đúng một phần), seed 1: chưa đủ (chỉ đúng một phần), seed 2: chưa đủ (chỉ đúng một phần) → cùng kết luận ở mọi seed.
- (2) IPPO hồi phục mức đáp ứng nhanh hơn (ít ngày hơn) từng đối chứng cổ điển, sốc tăng cầu: seed 42: chưa đủ (chỉ đúng một phần), seed 1: chưa đủ (chỉ đúng một phần), seed 2: chưa đủ (chỉ đúng một phần) → cùng kết luận ở mọi seed.
- (2b) IPPO hồi phục không chậm hơn từng đối chứng cổ điển, sốc tăng cầu: seed 42: được số liệu ủng hộ, seed 1: được số liệu ủng hộ, seed 2: được số liệu ủng hộ → cùng kết luận ở mọi seed.
- (3) Đối chứng cổ điển có mức đáp ứng thấp hơn IPPO trong sốc tăng cầu: seed 42: chưa đủ (chỉ đúng một phần), seed 1: chưa đủ (chỉ đúng một phần), seed 2: chưa đủ (chỉ đúng một phần) → cùng kết luận ở mọi seed.
- (5a) Sốc giảm cầu ×0,5: IPPO rẻ hơn mọi đối chứng cổ điển trong và sau sốc: seed 42: chưa đủ (chỉ đúng một phần), seed 1: không, seed 2: chưa đủ (chỉ đúng một phần) → KHÁC nhau giữa các seed.
- (5b) Sốc giảm cầu ×0,5: IPPO hồi phục không chậm hơn từng đối chứng cổ điển: seed 42: được số liệu ủng hộ, seed 1: được số liệu ủng hộ, seed 2: chưa đủ (chỉ đúng một phần) → KHÁC nhau giữa các seed.

### Chênh lệch chi phí mỗi ngày của IPPO so với từng đối chứng (%, trung bình các seed; âm = IPPO rẻ hơn)

| Đối chứng | ×0,5 trong / sau | ×1,5 trong / sau | ×2 trong / sau | ×3 trong / sau | ×4 trong / sau |
|---|---|---|---|---|---|
| EOQ | -2,5 / -22,6 | -29,8 / -20,7 | -31,4 / -19,1 | -28,0 / -15,0 | -22,7 / -11,5 |
| (s,S) | +32,9 / -10,5 | -17,0 / -3,3 | -21,9 / -4,7 | -27,4 / -9,5 | -26,2 / -14,6 |
| Newsvendor | +38,1 / -10,4 | -13,4 / -0,2 | -20,4 / -2,7 | -27,4 / -7,7 | -26,8 / -12,9 |
| (s,S) biết sức chứa | +35,7 / -8,8 | -14,7 / +4,4 | -17,7 / +13,9 | -17,3 / +37,4 | -14,1 / +59,1 |
| Newsvendor dự báo | +41,6 / -2,5 | -8,6 / +12,9 | -8,3 / +20,7 | -6,5 / +29,3 | -5,4 / +30,5 |
| Newsvendor dự báo biết sức chứa | +41,6 / -2,6 | -10,9 / +13,2 | -13,6 / +24,8 | -14,2 / +48,1 | -11,9 / +65,7 |
| EOQ theo nhóm | +24,0 / -10,7 | -16,2 / +0,7 | -17,3 / +5,6 | -14,0 / +12,0 | -11,2 / +17,1 |
| (s,S) theo nhóm | +36,9 / -10,0 | -14,5 / -0,6 | -19,4 / -1,3 | -25,9 / -6,1 | -25,5 / -12,6 |
| Newsvendor theo nhóm | +46,3 / -9,0 | -9,8 / +3,8 | -15,6 / +2,7 | -23,7 / -2,5 | -24,0 / -8,5 |
| EOQ (cùng mức PV) | -15,7 / -28,0 | -34,6 / -29,2 | -36,9 / -27,8 | -31,5 / -23,6 | -25,9 / -20,5 |
| (s,S) (cùng mức PV) | +15,8 / -17,4 | -29,2 / -21,4 | -36,2 / -26,2 | -38,8 / -32,2 | -34,5 / -33,0 |
| (s,S) biết sức chứa (cùng mức PV) | +11,6 / -14,0 | -16,6 / -9,5 | -16,5 / -1,1 | -14,6 / +20,8 | -11,5 / +40,7 |
| EOQ theo nhóm (cùng mức PV) | -1,6 / -18,3 | -24,4 / -15,7 | -27,8 / -13,9 | -24,9 / -10,9 | -20,6 / -8,6 |
| (s,S) theo nhóm (cùng mức PV) | +22,2 / -13,3 | -24,5 / -16,0 | -32,0 / -20,1 | -36,2 / -26,5 | -32,7 / -28,5 |
| Newsvendor (cùng mức PV) | +22,7 / -14,6 | -24,7 / -16,0 | -32,7 / -20,8 | -36,9 / -27,8 | -33,5 / -29,7 |
| Newsvendor dự báo (cùng mức PV) | +16,5 / -0,9 | -5,3 / -2,0 | -6,4 / -7,3 | -10,3 / -17,4 | -12,3 / -27,4 |
| Newsvendor theo nhóm (cùng mức PV) | +24,4 / -14,3 | -23,6 / -15,5 | -31,5 / -19,5 | -35,6 / -25,1 | -32,9 / -27,1 |
| Newsvendor dự báo biết sức chứa (cùng mức PV) | +15,8 / -0,4 | -4,1 / +2,6 | -4,4 / +3,3 | -4,6 / +9,6 | -4,1 / +14,4 |

### Số ngày hồi phục mức đáp ứng (theo seed)

Định nghĩa: số ngày k nhỏ nhất sau khi sốc kết thúc để mức đáp ứng trung bình trượt 7 ngày (chỉ gồm ngày sau sốc) không thấp hơn mức 28 ngày trước sốc quá 1 điểm phần trăm; quan sát tối đa 56 ngày sau sốc.

| Chính sách | ×0,5 | ×1,5 | ×2 | ×3 | ×4 |
|---|---|---|---|---|---|
| IPPO | 4 / 3 / 6 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| EOQ | 5 / 5 / 5 | 0 / 0 / 0 | 1 / 1 / 1 | 9 / 9 / 9 | 10 / 10 / 10 |
| (s,S) | 5 / 5 / 5 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 1 / 1 | 16 / 16 / 16 |
| Newsvendor | 6 / 6 / 6 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 / 10 / 10 |
| EOQ (cùng mức PV) | 5 / — / 5 | 1 / — / 3 | 9 / — / 10 | 11 / — / 11 | 12 / — / 12 |
| (s,S) (cùng mức PV) | 5 / 5 / 5 | 0 / 0 / 0 | 18 / 11 / 11 | 19 / 19 / 19 | 19 / 19 / 19 |
| (s,S) biết sức chứa (cùng mức PV) | 5 / 6 / 5 | 2 / 0 / 2 | 2 / 0 / 3 | 2 / 1 / 5 | 3 / 1 / 7 |
| EOQ theo nhóm (cùng mức PV) | 6 / 5 / 6 | 0 / 2 / 0 | 2 / 9 / 3 | 8 / 11 / 9 | 10 / 12 / 11 |
| (s,S) theo nhóm (cùng mức PV) | 6 / 5 / 6 | 0 / 0 / 0 | 1 / 9 / 1 | 12 / 19 / 12 | 19 / 19 / 19 |
| Newsvendor (cùng mức PV) | 6 / 6 / 6 | 0 / 0 / 0 | 1 / 3 / 1 | 18 / 19 / 19 | 18 / 19 / 19 |
| Newsvendor dự báo (cùng mức PV) | 19 / 19 / 19 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 11 / 5 | 18 / 20 / 18 |
| Newsvendor theo nhóm (cùng mức PV) | 6 / 6 / 6 | 0 / 0 / 0 | 0 / 2 / 0 | 11 / 12 / 11 | 17 / 18 / 17 |
| Newsvendor dự báo biết sức chứa (cùng mức PV) | 19 / 19 / 19 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 1 / 1 |

### Dịch chuyển mức cầu kéo dài 120 ngày

| Hệ số | Chính sách | Mức đáp ứng trong (TB ± ĐL) | Chi phí/ngày trong (TB ± ĐL) | Chênh lệch chi phí IPPO trong (%) | Số ngày hồi phục |
|---|---|---|---|---|---|
| ×1,5 | IPPO | 84,6 ± 0,4 | 5.527 ± 24 |  | 34 / 34 / 34 |
| ×1,5 | EOQ | 79,1 ± 0,0 | 7.944 ± 0 | -30,4 | 40 / 40 / 40 |
| ×1,5 | (s,S) | 82,2 ± 0,0 | 6.723 ± 0 | -17,8 | 40 / 40 / 40 |
| ×1,5 | Newsvendor | 85,1 ± 0,0 | 6.418 ± 0 | -13,9 | 40 / 40 / 40 |
| ×1,5 | EOQ (cùng mức PV) | 77,8 ± 0,6 | 8.608 ± 474 | -35,8 | 41 / — / 1 |
| ×1,5 | (s,S) (cùng mức PV) | 85,0 ± 1,6 | 8.230 ± 61 | -32,8 | 39 / 39 / 39 |
| ×1,5 | (s,S) biết sức chứa (cùng mức PV) | 81,0 ± 4,2 | 6.558 ± 166 | -15,7 | 39 / 39 / 39 |
| ×1,5 | EOQ theo nhóm (cùng mức PV) | 79,6 ± 0,3 | 7.441 ± 409 | -25,7 | 43 / 43 / 43 |
| ×1,5 | (s,S) theo nhóm (cùng mức PV) | 86,1 ± 0,2 | 7.664 ± 286 | -27,9 | 39 / 39 / 39 |
| ×1,5 | Newsvendor (cùng mức PV) | 86,3 ± 0,0 | 7.685 ± 197 | -28,1 | 40 / 39 / 40 |
| ×1,5 | Newsvendor dự báo (cùng mức PV) | 84,3 ± 0,4 | 5.963 ± 67 | -7,3 | 0 / 1 / 0 |
| ×1,5 | Newsvendor theo nhóm (cùng mức PV) | 86,8 ± 0,2 | 7.519 ± 358 | -26,5 | 40 / 40 / 40 |
| ×1,5 | Newsvendor dự báo biết sức chứa (cùng mức PV) | 84,0 ± 0,3 | 5.694 ± 14 | -2,9 | 0 / 0 / 0 |
| ×0,7 | IPPO | 95,1 ± 0,1 | 3.452 ± 121 |  | 34 / 34 / 34 |
| ×0,7 | EOQ | 93,7 ± 0,0 | 3.746 ± 0 | -7,8 | 40 / 40 / 40 |
| ×0,7 | (s,S) | 88,3 ± 0,0 | 3.058 ± 0 | +12,9 | 5 / 5 / 5 |
| ×0,7 | Newsvendor | 88,7 ± 0,0 | 3.013 ± 0 | +14,6 | 40 / 40 / 40 |
| ×0,7 | EOQ (cùng mức PV) | 91,2 ± 0,6 | 4.375 ± 254 | -21,1 | 40 / — / 40 |
| ×0,7 | (s,S) (cùng mức PV) | 93,6 ± 0,9 | 3.333 ± 10 | +3,6 | 39 / 40 / 40 |
| ×0,7 | (s,S) biết sức chứa (cùng mức PV) | 95,0 ± 0,9 | 3.448 ± 136 | +0,1 | 39 / 40 / 5 |
| ×0,7 | EOQ theo nhóm (cùng mức PV) | 90,6 ± 0,5 | 3.751 ± 153 | -8,0 | 43 / 43 / 43 |
| ×0,7 | (s,S) theo nhóm (cùng mức PV) | 93,4 ± 0,3 | 3.164 ± 68 | +9,1 | 40 / 40 / 40 |
| ×0,7 | Newsvendor (cùng mức PV) | 92,8 ± 0,4 | 3.200 ± 34 | +7,9 | 40 / 40 / 40 |
| ×0,7 | Newsvendor dự báo (cùng mức PV) | 94,6 ± 0,3 | 3.044 ± 34 | +13,4 | 39 / 39 / 39 |
| ×0,7 | Newsvendor theo nhóm (cùng mức PV) | 92,8 ± 0,8 | 3.168 ± 63 | +9,0 | 40 / 40 / 40 |
| ×0,7 | Newsvendor dự báo biết sức chứa (cùng mức PV) | 94,7 ± 0,2 | 3.053 ± 24 | +13,1 | 39 / 39 / 39 |

### Dịch chuyển mức cầu đến hết miền kiểm thử

| Hệ số | Chính sách | Mức đáp ứng trong (TB ± ĐL) | Chi phí/ngày trong (TB ± ĐL) | Chênh lệch chi phí IPPO trong (%) | Số ngày hồi phục |
|---|---|---|---|---|---|
| ×1,5 | IPPO | 83,9 ± 0,3 | 5.872 ± 7 |  | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | EOQ | 79,7 ± 0,0 | 7.905 ± 0 | -25,7 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | (s,S) | 81,9 ± 0,0 | 6.829 ± 0 | -14,0 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | Newsvendor | 84,4 ± 0,0 | 6.600 ± 0 | -11,0 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | EOQ (cùng mức PV) | 78,4 ± 0,5 | 8.656 ± 501 | -32,2 | không quan sát được / — / không quan sát được |
| ×1,5 | (s,S) (cùng mức PV) | 84,6 ± 1,5 | 8.318 ± 78 | -29,4 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | (s,S) biết sức chứa (cùng mức PV) | 80,5 ± 3,8 | 6.717 ± 84 | -12,6 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | EOQ theo nhóm (cùng mức PV) | 79,9 ± 0,2 | 7.514 ± 388 | -21,9 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | (s,S) theo nhóm (cùng mức PV) | 85,4 ± 0,1 | 7.814 ± 233 | -24,8 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | Newsvendor (cùng mức PV) | 85,6 ± 0,0 | 7.818 ± 193 | -24,9 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | Newsvendor dự báo (cùng mức PV) | 84,3 ± 0,3 | 6.107 ± 74 | -3,9 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | Newsvendor theo nhóm (cùng mức PV) | 86,0 ± 0,1 | 7.624 ± 348 | -23,0 | không quan sát được / không quan sát được / không quan sát được |
| ×1,5 | Newsvendor dự báo biết sức chứa (cùng mức PV) | 83,8 ± 0,2 | 5.838 ± 21 | +0,6 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | IPPO | 95,0 ± 0,2 | 3.544 ± 89 |  | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | EOQ | 93,1 ± 0,0 | 3.764 ± 0 | -5,9 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | (s,S) | 88,2 ± 0,0 | 3.072 ± 0 | +15,4 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | Newsvendor | 88,2 ± 0,0 | 3.046 ± 0 | +16,3 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | EOQ (cùng mức PV) | 90,8 ± 0,6 | 4.397 ± 268 | -19,4 | không quan sát được / — / không quan sát được |
| ×0,7 | (s,S) (cùng mức PV) | 93,5 ± 0,8 | 3.367 ± 3 | +5,3 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | (s,S) biết sức chứa (cùng mức PV) | 94,9 ± 0,9 | 3.489 ± 148 | +1,6 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | EOQ theo nhóm (cùng mức PV) | 90,1 ± 0,5 | 3.779 ± 143 | -6,2 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | (s,S) theo nhóm (cùng mức PV) | 93,2 ± 0,4 | 3.216 ± 54 | +10,2 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | Newsvendor (cùng mức PV) | 92,6 ± 0,4 | 3.238 ± 36 | +9,4 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | Newsvendor dự báo (cùng mức PV) | 94,4 ± 0,3 | 3.055 ± 31 | +16,0 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | Newsvendor theo nhóm (cùng mức PV) | 92,4 ± 0,8 | 3.234 ± 61 | +9,6 | không quan sát được / không quan sát được / không quan sát được |
| ×0,7 | Newsvendor dự báo biết sức chứa (cùng mức PV) | 94,5 ± 0,2 | 3.063 ± 22 | +15,7 | không quan sát được / không quan sát được / không quan sát được |

### Ngoại lệ (trường hợp phát biểu sai)

- (1) IPPO có chi phí mỗi ngày thấp hơn mọi đối chứng cổ điển trong và sau sốc ở hệ số 1,5; 2; 3; 4: 22 trường hợp, ví dụ: seed 42, ×1.5, Sau sốc, Newsvendor; seed 42, ×1.5, Sau sốc, Newsvendor dự báo (cùng mức PV); seed 42, ×1.5, Sau sốc, Newsvendor dự báo biết sức chứa (cùng mức PV); seed 42, ×2.0, Sau sốc, (s,S) biết sức chứa (cùng mức PV); seed 42, ×2.0, Sau sốc, Newsvendor dự báo biết sức chứa (cùng mức PV); seed 42, ×3.0, Sau sốc, (s,S) biết sức chứa (cùng mức PV); seed 42, ×3.0, Sau sốc, Newsvendor dự báo biết sức chứa (cùng mức PV); seed 42, ×4.0, Sau sốc, (s,S) biết sức chứa (cùng mức PV); ...
- (2) IPPO hồi phục mức đáp ứng nhanh hơn (ít ngày hơn) từng đối chứng cổ điển, sốc tăng cầu: 51 trường hợp, ví dụ: seed 42, ×1.5, Sau sốc, EOQ; seed 42, ×1.5, Sau sốc, (s,S); seed 42, ×1.5, Sau sốc, Newsvendor; seed 42, ×1.5, Sau sốc, (s,S) (cùng mức PV); seed 42, ×1.5, Sau sốc, EOQ theo nhóm (cùng mức PV); seed 42, ×1.5, Sau sốc, (s,S) theo nhóm (cùng mức PV); seed 42, ×1.5, Sau sốc, Newsvendor (cùng mức PV); seed 42, ×1.5, Sau sốc, Newsvendor dự báo (cùng mức PV); ...
- (3) Đối chứng cổ điển có mức đáp ứng thấp hơn IPPO trong sốc tăng cầu: 23 trường hợp, ví dụ: seed 42, ×1.5, Trong sốc, Newsvendor; seed 42, ×1.5, Trong sốc, (s,S) theo nhóm (cùng mức PV); seed 42, ×1.5, Trong sốc, Newsvendor (cùng mức PV); seed 42, ×1.5, Trong sốc, Newsvendor theo nhóm (cùng mức PV); seed 42, ×2.0, Trong sốc, Newsvendor; seed 42, ×2.0, Trong sốc, (s,S) theo nhóm (cùng mức PV); seed 42, ×2.0, Trong sốc, Newsvendor (cùng mức PV); seed 42, ×2.0, Trong sốc, Newsvendor theo nhóm (cùng mức PV); ...
- (5a) Sốc giảm cầu ×0,5: IPPO rẻ hơn mọi đối chứng cổ điển trong và sau sốc: 31 trường hợp, ví dụ: seed 42, ×0.5, Trong sốc, (s,S); seed 42, ×0.5, Trong sốc, Newsvendor; seed 42, ×0.5, Trong sốc, (s,S) (cùng mức PV); seed 42, ×0.5, Trong sốc, (s,S) biết sức chứa (cùng mức PV); seed 42, ×0.5, Trong sốc, (s,S) theo nhóm (cùng mức PV); seed 42, ×0.5, Trong sốc, Newsvendor (cùng mức PV); seed 42, ×0.5, Trong sốc, Newsvendor dự báo (cùng mức PV); seed 42, ×0.5, Trong sốc, Newsvendor theo nhóm (cùng mức PV); ...
- (5b) Sốc giảm cầu ×0,5: IPPO hồi phục không chậm hơn từng đối chứng cổ điển: 5 trường hợp, ví dụ: seed 2, ×0.5, Sau sốc, EOQ; seed 2, ×0.5, Sau sốc, (s,S); seed 2, ×0.5, Sau sốc, EOQ (cùng mức PV); seed 2, ×0.5, Sau sốc, (s,S) (cùng mức PV); seed 2, ×0.5, Sau sốc, (s,S) biết sức chứa (cùng mức PV)

Khoảng tin cậy bootstrap theo khối 7 ngày của từng cửa sổ (28 ngày, 4 khối) có trong `regime_analysis_<tag>_s<seed>.json` và `shock_summary.csv`; vì chỉ 4 khối nên chỉ để tham khảo.

Hình: `rl_inventory/results/shock_recovery_A4.png`; dữ liệu vẽ lại: `shock_recovery_table.csv`; bảng đủ: `shock_summary.csv`.

## 5. Phần 2 và Phần 5 (tùy chọn)

Chưa làm trong đợt này: chưa kiểm chứng chất lượng chính sách khi có 100 mặt hàng (Phần 2) và chưa kiểm tra giả thuyết môi trường tĩnh (Phần 5).

## 6. Câu trả lời mẫu cho hội đồng về số tác tử và chi phí tính toán

> Mô hình dùng một mạng Actor và một mạng Critic chung cho mọi cặp kho – mặt hàng, tổng cộng 45.447 tham số; thêm mặt hàng không thêm tham số mà chỉ thêm dòng trong lô dữ liệu đưa qua mạng. Trên laptop RTX 3050 4 GB, một ngày mô phỏng mất 0,27 ms với 300 cặp và 7,0 ms với 30.490 cặp (toàn bộ M5); chọn hành động cho 30.490 cặp mất 1,5 ms trên GPU. Huấn luyện với cấu hình hiện tại chạy được tới 10.000 cặp, giảm số bước thu thập xuống 256 thì chạy được 30.490 cặp. Chất lượng chính sách ở quy mô lớn chưa được kiểm chứng.

## 7. Đoạn đề xuất cho báo cáo (văn bản thường, chép vào LaTeX)

### Chi phí tính toán và khả năng mở rộng

Do mọi tác tử dùng chung một mạng Actor và một mạng Critic, số tham số của mô hình cố định ở 45.447 bất kể số cặp kho – mặt hàng; tăng số cặp chỉ làm tăng số dòng trong lô dữ liệu đưa qua mạng. Để đo chi phí tính toán, nhóm giữ 10 kho và tăng số mặt hàng từ 30 lên 3.049 (toàn bộ M5) bằng cách ghép lặp dữ liệu của 30 mặt hàng hiện có; dữ liệu ghép lặp chỉ dùng để đo thời gian và bộ nhớ.

Thời gian một ngày mô phỏng tăng gần tuyến tính theo số cặp, khoảng 0,23 µs mỗi cặp (R² = 0,997), từ 0,27 ms ở 300 cặp lên 7,0 ms ở 30.490 cặp. Chọn hành động cho 30.490 cặp mất 1,5 ms trên GPU và 11,8 ms trên CPU, và bộ nhớ khi chỉ vận hành chính sách đã học dưới 1,2 GB, nên việc áp dụng chính sách cho toàn bộ danh mục M5 không bị giới hạn bởi tài nguyên.

Huấn luyện tốn kém hơn. Một vòng huấn luyện gồm 1024 bước thu thập và một lần cập nhật mất 2,4 giây ở 300 cặp, trong đó thu thập chiếm 74%; thời gian tăng khoảng 2,24 ms mỗi cặp và phần cập nhật mạng chiếm ưu thế từ vài nghìn cặp. Bộ nhớ đỉnh tăng khoảng 237 KB RAM và 246 KB VRAM mỗi cặp, khớp với dung lượng lý thuyết của bộ đệm rollout. Trên máy thử nghiệm (RTX 3050 Laptop 4 GB), cấu hình hiện tại huấn luyện được tới 10.000 cặp; giảm số bước thu thập mỗi vòng xuống 256 thì huấn luyện được 30.490 cặp. Chất lượng chính sách ở quy mô này chưa được kiểm chứng vì dữ liệu ghép lặp không phản ánh phân bố nhu cầu của các mặt hàng còn lại.

### Thí nghiệm gom tác tử theo ngành hàng

Một câu hỏi tự nhiên là có thể giảm số tác tử bằng cách để mỗi tác tử phụ trách một ngành hàng trong một kho thay vì một mặt hàng. Nhóm thử hai mức gom: kho × ngành hàng (10 × 3 = 30 tác tử) và kho × phòng ban (10 × 7 = 70 tác tử). Mỗi tác tử chọn một mức đặt tương đối áp cho mọi mặt hàng trong nhóm, quan sát là trung bình quan sát của các mặt hàng thành viên và phần thưởng là trung bình phần thưởng cục bộ của chúng; mạng, siêu tham số và giao thức đánh giá giữ nguyên như mốc so sánh 1.000 tập.

Với một seed và 1.000 tập, gom theo ngành hàng làm tổng chi phí miền kiểm thử thay đổi +171,9% và mức đáp ứng thay đổi -56,7 điểm phần trăm so với tác tử theo cặp (34,7% so với 91,4%); gom theo phòng ban cho mức đáp ứng 33,7% và chi phí +177,6%. Không lần đánh giá nào trên miền xác thực của hai biến thể gom nhóm đạt ngưỡng mức đáp ứng 85%. Nguyên nhân là các mặt hàng trong cùng ngành có mức cầu chênh nhau tới hàng trăm lần, nên một quyết định chung cho cả nhóm buộc mặt hàng bán chậm và bán nhanh cùng đặt hoặc cùng không đặt. Lợi ích tính toán cũng nhỏ: thời gian một vòng huấn luyện chỉ giảm từ 2,42 xuống 2,02 giây vì môi trường vẫn mô phỏng đủ 300 cặp. Đây là thí nghiệm thăm dò với một seed; kết quả cho thấy với danh mục có mức cầu không đồng nhất, quyết định ở mức từng mặt hàng là cần thiết, còn việc giảm chi phí tính toán nên dựa vào chia sẻ tham số như mô hình hiện tại.

## 8. Việc dang dở và hạn chế

- Dữ liệu ghép lặp ở Phần 1: chỉ đo tài nguyên; chất lượng chính sách ở N lớn chưa đo (Phần 2 chưa làm).
- Số đo phụ thuộc máy cụ thể và phần RAM còn trống lúc đo (khoảng 4,6 GB trên 15,2 GB); giới hạn huấn luyện 1.024 bước là ngưỡng an toàn tự đặt, không phải lỗi tràn bộ nhớ thật. Máy trống RAM hơn sẽ huấn luyện được nhiều cặp hơn.
- Phần 3: một seed, 1.000 tập, không chỉnh siêu tham số cho biến thể gom nhóm; checkpoint dùng để đánh giá là bản dự phòng vì chưa lần nào đạt 85% trên miền xác thực. Thời gian huấn luyện của `abl_ref` lấy từ lần chạy trước (cùng máy, thời điểm khác); so sánh tài nguyên công bằng nằm ở cột "một vòng huấn luyện" đo cùng lúc trong Phần 1.
- Phần 4: khoảng tin cậy bootstrap theo khối 7 ngày trên cửa sổ 28 ngày chỉ có 4 khối nên thô; biến thiên giữa seed huấn luyện được báo riêng (3 seed). Chưa chạy đường tham khảo "tinh chỉnh lại đối chứng trên dữ liệu đã dịch" (cần sửa `tune_baselines.py` để tinh chỉnh trên đoạn cầu đã dịch của miền kiểm thử).
- Phần 2 và Phần 5 chưa làm.


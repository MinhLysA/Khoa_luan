# Kiểm chứng phát biểu về sốc cầu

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

## (4) Kết quả có vững qua các seed không

- (1) IPPO có chi phí mỗi ngày thấp hơn mọi đối chứng cổ điển trong và sau sốc ở hệ số 1,5; 2; 3; 4: seed 42: chưa đủ (chỉ đúng một phần), seed 1: chưa đủ (chỉ đúng một phần), seed 2: chưa đủ (chỉ đúng một phần) → cùng kết luận ở mọi seed.
- (2) IPPO hồi phục mức đáp ứng nhanh hơn (ít ngày hơn) từng đối chứng cổ điển, sốc tăng cầu: seed 42: chưa đủ (chỉ đúng một phần), seed 1: chưa đủ (chỉ đúng một phần), seed 2: chưa đủ (chỉ đúng một phần) → cùng kết luận ở mọi seed.
- (2b) IPPO hồi phục không chậm hơn từng đối chứng cổ điển, sốc tăng cầu: seed 42: được số liệu ủng hộ, seed 1: được số liệu ủng hộ, seed 2: được số liệu ủng hộ → cùng kết luận ở mọi seed.
- (3) Đối chứng cổ điển có mức đáp ứng thấp hơn IPPO trong sốc tăng cầu: seed 42: chưa đủ (chỉ đúng một phần), seed 1: chưa đủ (chỉ đúng một phần), seed 2: chưa đủ (chỉ đúng một phần) → cùng kết luận ở mọi seed.
- (5a) Sốc giảm cầu ×0,5: IPPO rẻ hơn mọi đối chứng cổ điển trong và sau sốc: seed 42: chưa đủ (chỉ đúng một phần), seed 1: không, seed 2: chưa đủ (chỉ đúng một phần) → KHÁC nhau giữa các seed.
- (5b) Sốc giảm cầu ×0,5: IPPO hồi phục không chậm hơn từng đối chứng cổ điển: seed 42: được số liệu ủng hộ, seed 1: được số liệu ủng hộ, seed 2: chưa đủ (chỉ đúng một phần) → KHÁC nhau giữa các seed.

## Chênh lệch chi phí mỗi ngày của IPPO so với từng đối chứng (%, trung bình các seed; âm = IPPO rẻ hơn)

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

## Số ngày hồi phục mức đáp ứng (theo seed)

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

## Dịch chuyển mức cầu kéo dài 120 ngày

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

## Dịch chuyển mức cầu đến hết miền kiểm thử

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

## Ngoại lệ (trường hợp phát biểu sai)

- (1) IPPO có chi phí mỗi ngày thấp hơn mọi đối chứng cổ điển trong và sau sốc ở hệ số 1,5; 2; 3; 4: 22 trường hợp, ví dụ: seed 42, ×1.5, Sau sốc, Newsvendor; seed 42, ×1.5, Sau sốc, Newsvendor dự báo (cùng mức PV); seed 42, ×1.5, Sau sốc, Newsvendor dự báo biết sức chứa (cùng mức PV); seed 42, ×2.0, Sau sốc, (s,S) biết sức chứa (cùng mức PV); seed 42, ×2.0, Sau sốc, Newsvendor dự báo biết sức chứa (cùng mức PV); seed 42, ×3.0, Sau sốc, (s,S) biết sức chứa (cùng mức PV); seed 42, ×3.0, Sau sốc, Newsvendor dự báo biết sức chứa (cùng mức PV); seed 42, ×4.0, Sau sốc, (s,S) biết sức chứa (cùng mức PV); ...
- (2) IPPO hồi phục mức đáp ứng nhanh hơn (ít ngày hơn) từng đối chứng cổ điển, sốc tăng cầu: 51 trường hợp, ví dụ: seed 42, ×1.5, Sau sốc, EOQ; seed 42, ×1.5, Sau sốc, (s,S); seed 42, ×1.5, Sau sốc, Newsvendor; seed 42, ×1.5, Sau sốc, (s,S) (cùng mức PV); seed 42, ×1.5, Sau sốc, EOQ theo nhóm (cùng mức PV); seed 42, ×1.5, Sau sốc, (s,S) theo nhóm (cùng mức PV); seed 42, ×1.5, Sau sốc, Newsvendor (cùng mức PV); seed 42, ×1.5, Sau sốc, Newsvendor dự báo (cùng mức PV); ...
- (3) Đối chứng cổ điển có mức đáp ứng thấp hơn IPPO trong sốc tăng cầu: 23 trường hợp, ví dụ: seed 42, ×1.5, Trong sốc, Newsvendor; seed 42, ×1.5, Trong sốc, (s,S) theo nhóm (cùng mức PV); seed 42, ×1.5, Trong sốc, Newsvendor (cùng mức PV); seed 42, ×1.5, Trong sốc, Newsvendor theo nhóm (cùng mức PV); seed 42, ×2.0, Trong sốc, Newsvendor; seed 42, ×2.0, Trong sốc, (s,S) theo nhóm (cùng mức PV); seed 42, ×2.0, Trong sốc, Newsvendor (cùng mức PV); seed 42, ×2.0, Trong sốc, Newsvendor theo nhóm (cùng mức PV); ...
- (5a) Sốc giảm cầu ×0,5: IPPO rẻ hơn mọi đối chứng cổ điển trong và sau sốc: 31 trường hợp, ví dụ: seed 42, ×0.5, Trong sốc, (s,S); seed 42, ×0.5, Trong sốc, Newsvendor; seed 42, ×0.5, Trong sốc, (s,S) (cùng mức PV); seed 42, ×0.5, Trong sốc, (s,S) biết sức chứa (cùng mức PV); seed 42, ×0.5, Trong sốc, (s,S) theo nhóm (cùng mức PV); seed 42, ×0.5, Trong sốc, Newsvendor (cùng mức PV); seed 42, ×0.5, Trong sốc, Newsvendor dự báo (cùng mức PV); seed 42, ×0.5, Trong sốc, Newsvendor theo nhóm (cùng mức PV); ...
- (5b) Sốc giảm cầu ×0,5: IPPO hồi phục không chậm hơn từng đối chứng cổ điển: 5 trường hợp, ví dụ: seed 2, ×0.5, Sau sốc, EOQ; seed 2, ×0.5, Sau sốc, (s,S); seed 2, ×0.5, Sau sốc, EOQ (cùng mức PV); seed 2, ×0.5, Sau sốc, (s,S) (cùng mức PV); seed 2, ×0.5, Sau sốc, (s,S) biết sức chứa (cùng mức PV)

Khoảng tin cậy bootstrap theo khối 7 ngày của từng cửa sổ (28 ngày, 4 khối) có trong `regime_analysis_<tag>_s<seed>.json` và `shock_summary.csv`; vì chỉ 4 khối nên chỉ để tham khảo.

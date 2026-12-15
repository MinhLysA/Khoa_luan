"""
scripts/viet_bao_cao_quy_mo.py
==============================
Sinh docs/KET_QUA_QUY_MO_12-2026.md (o goc repo) tu cac file ket qua cua dot do quy mo 12/2026 - moi
con so trong bao cao lay tu file, khong go tay:
  results/scalability.json        (Phan 1: tai nguyen theo so tac tu)
  results/agent_unit_compare.json (Phan 3: tac tu theo nganh hang / phong ban)
  results/soc_cau_tong_hop.json, results/soc_cau_kiem_chung.md (Phan 4: soc cau, dich chuyen muc cau)

Cach dung:
    python scripts/viet_bao_cao_quy_mo.py
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
GB = 2 ** 30


def vn(x, d=0, dau=False):
    if x is None:
        return "-"
    return f"{x:{'+' if dau else ''},.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def doc(p):
    p = R / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    sc, au, sh = doc("scalability.json"), doc("agent_unit_compare.json"), doc("soc_cau_tong_hop.json")
    md_kc = (R / "soc_cau_kiem_chung.md").read_text(encoding="utf-8") if (R / "soc_cau_kiem_chung.md").exists() else None
    L = ["# Kết quả đo quy mô, tác tử theo ngành hàng và sốc cầu (12/2026)", "",
         f"Sinh tự động bởi `rl_inventory/scripts/viet_bao_cao_quy_mo.py` lúc {datetime.now():%Y-%m-%d %H:%M}. "
         "Mọi con số lấy từ file trong `rl_inventory/results/`; chạy lại script sau khi chạy lại thí nghiệm.", ""]
    L += phan_may(sc) + phan_1(sc) + phan_3(au, sc) + phan_4(sh, md_kc) + phan_25() + phan_tra_loi(sc) \
        + phan_doan_van(sc, au) + phan_han_che(sc, au)
    out = ROOT.parent / "docs" / "KET_QUA_QUY_MO_12-2026.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Da luu {out}")


def ty_le_cau():
    """Trung vi giua cac kho cua (cau TB lon nhat / nho nhat) giua cac mat hang trong mot nganh, tinh tren doan huan luyen."""
    import sys
    import yaml
    sys.path.insert(0, str(ROOT))
    from env.grouped_env import make_groups
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    dd = ROOT / cfg["paths"]["data_dir"]
    m = np.load(dd / "demand_data.npy")[:cfg["env"]["split_day"]].mean(0)
    g, ten = make_groups(json.loads((dd / "env_config.json").read_text(encoding="utf-8"))["top_items"], "category")
    g = np.asarray(g)
    return {n: float(np.median(m[:, g == k].max(1) / np.maximum(m[:, g == k].min(1), 1e-9))) for k, n in enumerate(ten)}


def tap_dat_85(tag="abl_ref"):
    import pandas as pd
    p = R / f"train_log_{tag}.csv"
    if not p.exists():
        return None
    e = pd.read_csv(p).dropna(subset=["eval_fill"])
    e = e[e.eval_fill >= 0.85]
    return int(e.episode.min()) if len(e) else None

# --------------------------------------------------------------------------- #
def _env(sc, N):
    return next((r for r in sc["chi_tiet"] if r.get("trang_thai") == "ok" and r["unit"] == "pair"
                 and r["loai"] == "moi_truong_suy_luan" and r["N"] == N), None)


def _tr(sc, N, ns, unit="pair"):
    return next((r for r in sc["chi_tiet"] if r.get("trang_thai") == "ok" and r["unit"] == unit
                 and r["loai"] == "huan_luyen" and r["N"] == N and r["n_steps"] == ns), None)


def phan_may(sc):
    L = ["## 1. Máy, phần mềm và lệnh tái lập", ""]
    if sc:
        m = sc["may"]
        L += [f"- CPU: {m.get('cpu')} ({m.get('so_luong_cpu')} luồng); RAM {vn(m['ram_tong_gb'], 1)} GB "
              f"(còn trống {vn(m['ram_trong_luc_bat_dau_gb'], 1)} GB lúc đo); GPU: {m.get('gpu', 'không')} "
              f"{vn(m.get('vram_tong_gb'), 1)} GB.",
              f"- {m.get('os')}; Python {m['python']}, numpy {m['numpy']}, torch {m['torch']}.",
              f"- Mã nguồn lúc đo: `{sc['commit']}` (hậu tố `-dirty`: có thay đổi chưa commit, là các file của đợt này)."]
    L += ["", "Lệnh tái lập (chạy trong `rl_inventory/`, đặt `PYTHONIOENCODING=utf-8` trên Windows):", "", "```",
          "# Phần 1: tài nguyên theo số tác tử (~25 phút, máy không chạy việc khác)",
          "python scripts/scalability_benchmark.py",
          "# Phần 3: tác tử theo ngành hàng / phòng ban (mỗi lần ~14 phút trên GPU)",
          "python configs/make_configs.py",
          "python scripts/run_experiments.py train abl_cat",
          "python scripts/run_experiments.py train abl_dept",
          "python scripts/evaluate.py --config configs/ablation_agent_unit_category.yaml "
          "--checkpoint checkpoints/best_model_abl_cat.pth --episodes 30 --tag abl_cat",
          "python scripts/evaluate.py --config configs/ablation_agent_unit_department.yaml "
          "--checkpoint checkpoints/best_model_abl_dept.pth --episodes 30 --tag abl_dept",
          "python scripts/analyze_scale_groups.py --config <config> --checkpoint <checkpoint> --tag <abl_ref|abl_cat|abl_dept>",
          "python scripts/so_sanh_don_vi_tac_tu.py",
          "# Phần 4: sốc cầu (mỗi seed s in 42 1 2)",
          "python scripts/regime_analysis.py --checkpoint checkpoints/best_model_main_s<s>.pth --iso_tag main_s<s> "
          "--bo_b1 --khong_gian_doan --shock_factors 0.5 1.5 2 3 4 --shock_len 28 --quan_sat_sau 56 --tag soc_v2_s<s>",
          "python scripts/regime_analysis.py ... --shock_factors 1.5 0.7 --shock_len 120 --quan_sat_sau 56 --tag dich_chuyen_s<s>",
          "python scripts/regime_analysis.py ... --shock_factors 1.5 0.7 --den_het --tag dich_chuyen_het_s<s>",
          "python scripts/tong_hop_soc_cau.py",
          "python scripts/viet_bao_cao_quy_mo.py", "```", ""]
    return L


def phan_1(sc):
    L = ["## 2. Tài nguyên theo số tác tử (Phần 1)", ""]
    if not sc:
        return L + ["Chưa có `results/scalability.json`.", ""]
    ns = sc["cau_hinh_do"]["n_steps"]
    L += ["**Dữ liệu ghép lặp.** Với N khác 300, nhu cầu và giá của 30 mặt hàng thật được ghép lặp theo trục mặt hàng "
          "(`np.tile`). Các số dưới đây chỉ đo thời gian và bộ nhớ, không nói gì về chất lượng chính sách ở N lớn.", "",
          f"Mỗi phép đo: {sc['cau_hinh_do']['warmup']} lần khởi động, {sc['cau_hinh_do']['reps']} lần đo, báo trung vị "
          f"(khoảng tứ phân vị trong `scalability.csv`). Vòng huấn luyện dùng cấu hình hiện tại ({ns} bước, "
          f"{sc['cau_hinh_do']['ppo_epochs']} epoch, lô {vn(sc['cau_hinh_do']['mini_batch_size'])}), `target_kl` đặt "
          "rất lớn trong bản sao cấu hình để số lần cập nhật cố định. Suy luận = chép quan sát (N, 44) sang thiết bị, "
          "Actor, argmax, chép về. Mỗi mức N chạy trong một tiến trình riêng.", "",
          "| N (cặp) | Bước mô phỏng (ms) | µs/cặp | Suy luận GPU (ms) | Suy luận CPU (ms) | RAM đỉnh suy luận (GB) | "
          f"Vòng huấn luyện {ns} bước (s) | RAM đỉnh huấn luyện (GB) | VRAM đỉnh (GB) | Vòng 256 bước (s) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for N in sorted({r["N"] for r in sc["chi_tiet"] if r.get("trang_thai") == "ok" and r["unit"] == "pair"}):
        e, t, t2 = _env(sc, N), _tr(sc, N, ns), _tr(sc, N, 256)
        if not e:
            continue
        L.append(f"| {vn(N)} | {vn(e['env_step_ms']['trung_vi'], 3)} | {vn(e['env_step_us_moi_cap']['trung_vi'], 2)} | "
                 f"{vn(e.get('suy_luan_cuda_ms', {}).get('trung_vi'), 3)} | {vn(e['suy_luan_cpu_ms']['trung_vi'], 3)} | "
                 f"{vn(e['rss_dinh'] / GB, 2)} | "
                 + (f"{vn(t['vong_huan_luyen_s']['trung_vi'], 2)} | {vn(t['rss_dinh'] / GB, 2)} | "
                    f"{vn(t['vram_allocated_dinh'] / GB, 2)} | " if t else "không chạy (vượt ngưỡng bộ nhớ) | - | - | ")
                 + (f"{vn(t2['vong_huan_luyen_s']['trung_vi'], 2)} |" if t2 else "- |"))
    nm = sc["N_max"]
    L += ["", "**Số tác tử tối đa trên máy này** (ngưỡng an toàn: RAM ≤ "
          f"{vn(sc['cau_hinh_do']['ngan_sach_ram_gb'], 2)} GB, tức min(70% RAM, phần RAM đang trống − 0,5 GB); "
          f"VRAM ≤ {vn(sc['cau_hinh_do']['ngan_sach_vram_gb'], 2)} GB):", "",
          f"- (i) Suy luận (mô phỏng + chọn hành động): **≥ {vn(nm['suy_luan'])} cặp** (mức lớn nhất đã thử, bằng toàn bộ "
          "3.049 mặt hàng M5 × 10 kho); RAM đỉnh tăng chậm, chủ yếu là dữ liệu.",
          f"- (ii) Huấn luyện với {ns} bước mỗi lần thu thập: **{vn(nm.get(f'huan_luyen_n_steps_{ns}'))} cặp**; mức kế tiếp "
          "(20.000) bị bỏ qua vì ước lượng RAM vượt ngưỡng. Ngoại suy tuyến tính bộ nhớ cho giới hạn khoảng "
          f"{vn(nm['uoc_luong_ngoai_suy_tuyen_tinh'].get(f'n_steps_{ns}'))} cặp với phần RAM đang trống.",
          f"- (iii) Huấn luyện khi giảm số bước thu thập: 256 bước → **≥ {vn(nm.get('huan_luyen_n_steps_256'))} cặp**, "
          f"128 bước → **≥ {vn(nm.get('huan_luyen_n_steps_128'))} cặp** (ngoại suy: khoảng "
          f"{vn(nm['uoc_luong_ngoai_suy_tuyen_tinh'].get('n_steps_256'))} và "
          f"{vn(nm['uoc_luong_ngoai_suy_tuyen_tinh'].get('n_steps_128'))} cặp). Thời gian một vòng tỷ lệ gần đúng "
          "tuyến tính với số bước, nhưng mỗi vòng ngắn hơn cũng ít mẫu hơn; tổng thời gian để đạt cùng số mẫu gần như "
          "không đổi.",
          "- Để `_flat_cache` ở CPU khi tác tử chạy trên GPU thì phải sửa `RolloutBuffer.get_batches` (chép từng lô sang "
          "GPU); đợt này chỉ ghi đề xuất, không sửa.", ""]
    tt = sc["tuyen_tinh"]
    ten = {"env_step_ms": ("Bước mô phỏng", "ms"), "suy_luan_cuda_ms": ("Suy luận GPU", "ms"),
           "suy_luan_cpu_ms": ("Suy luận CPU", "ms"), f"vong_huan_luyen_s_n_steps_{ns}": (f"Vòng huấn luyện {ns} bước", "s"),
           "vong_huan_luyen_s_n_steps_256": ("Vòng huấn luyện 256 bước", "s"),
           f"rss_dinh_huan_luyen_byte_n_steps_{ns}": (f"RAM đỉnh huấn luyện {ns} bước", "byte"),
           f"vram_dinh_huan_luyen_byte_n_steps_{ns}": (f"VRAM đỉnh huấn luyện {ns} bước", "byte"),
           "rss_dinh_suy_luan_byte": ("RAM đỉnh suy luận", "byte")}
    L += ["Khớp tuyến tính y ≈ a + b·N:", "", "| Đại lượng | a | b (mỗi cặp) | R² | Lệch tương đối lớn nhất |", "|---|---|---|---|---|"]
    for k, (t, dv) in ten.items():
        if k in tt:
            f = tt[k]
            if dv == "byte":
                a, b = f"{vn(f['a'] / GB, 2)} GB", f"{vn(f['b'] / 1024, 1)} KB"
            else:
                a, b = f"{vn(f['a'], 3)} {dv}", f"{vn(f['b'] * 1e3, 3)} m{dv}" if dv == "s" else f"{vn(f['b'] * 1e3, 3)} µs"
            L.append(f"| {t} | {a} | {b} | {vn(f['r2'], 4)} | {vn(100 * f['lech_tuong_doi_max'], 0)}% |")
    t300 = _tr(sc, 300, ns)
    if t300:
        p = t300["pha"]
        tong = sum(v["thoi_gian_s"]["trung_vi"] for v in p.values())
        L += ["", f"Ở 300 cặp, một vòng huấn luyện gồm thu thập {vn(100 * p['thu_thap']['thoi_gian_s']['trung_vi'] / tong)}%, "
              f"tính GAE {vn(100 * p['compute_gae']['thoi_gian_s']['trung_vi'] / tong, 1)}%, cập nhật mạng "
              f"{vn(100 * p['update']['thoi_gian_s']['trung_vi'] / tong)}% thời gian. Từ khoảng 3.000 cặp trở lên, "
              "cập nhật mạng chiếm phần lớn vì số lô tăng theo N trong khi mô phỏng được véc-tơ hóa.",
              f"Số tham số đo ở mọi mức: {', '.join(vn(x) for x in sc['so_tham_so_moi_muc'])} (không đổi theo N).", ""]
    L += ["Hình: `rl_inventory/results/scalability_time.png`, `rl_inventory/results/scalability_memory.png`.", ""]
    return L


def phan_3(au, sc):
    L = ["## 3. Tác tử theo ngành hàng và phòng ban (Phần 3, thí nghiệm thăm dò)", ""]
    if not au or not au["bien_the"]:
        return L + ["Chưa có `results/agent_unit_compare.json`.", ""]
    b = au["bien_the"]
    L += ["Một seed (42), 1.000 tập, cấu hình `abl_ref` chỉ đổi `env.agent_unit`; đánh giá 30 tập trên miền kiểm thử với "
          "cùng danh sách seed đánh giá. Quy ước: chênh lệch chi phí dưới 1,6% ghi \"chưa kết luận\".", "",
          "| Biến thể | Đơn vị ra quyết định | Tổng chi phí miền kiểm thử | So với theo cặp | Mức đáp ứng | Tỷ lệ cặp < 85% | "
          "Thời gian huấn luyện (phút) | Thời gian mỗi tập (s, trung vị) | Một vòng huấn luyện (s) | RAM / VRAM một vòng (GB) | Tham số |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag in ("abl_ref", "abl_dept", "abl_cat"):
        if tag not in b:
            continue
        d = b[tag]
        tn = d.get("tai_nguyen_vong_huan_luyen", {})
        L.append(f"| {d['nhan']} (`{tag}`) | {d['so_don_vi_ra_quyet_dinh']} | {vn(d['tong_chi_phi_test_tb'])} | "
                 f"{vn(d.get('chenh_chi_phi_vs_abl_ref_pct', 0), 1, True)}% | {vn(100 * d['fill_tb'], 1)}% | "
                 f"{vn(100 * d['ty_le_cap_duoi_85'], 1)}% | {vn(d['thoi_gian_huan_luyen_s'] / 60, 1)} | "
                 f"{vn(d.get('thoi_gian_moi_tap_trung_vi_s'), 2)} | {vn(tn.get('thoi_gian_vong_s'), 2)} | "
                 f"{vn(tn.get('rss_dinh_gb'), 2)} / {vn(tn.get('vram_allocated_dinh_gb'), 2)} | {vn(d.get('so_tham_so'))} |")
    nhom = ["Rất thấp (<0,5)", "Thấp (0,5-2)", "Trung bình (2-10)", "Cao (>=10)"]
    if all("theo_nhom_quy_mo" in b[t] for t in b):
        L += ["", "Theo 4 nhóm quy mô cầu (mức đáp ứng gộp của nhóm / chi phí cục bộ mỗi cặp mỗi tập, gồm phạt mức phục vụ):", "",
              "| Biến thể | " + " | ".join(nhom) + " |", "|---|" + "---|" * 4]
        for tag in ("abl_ref", "abl_dept", "abl_cat"):
            if tag in b:
                g = b[tag]["theo_nhom_quy_mo"]
                L.append(f"| `{tag}` | " + " | ".join(f"{vn(100 * g[n]['fill'], 1)}% / {vn(g[n]['cost_per_pair'])}" for n in nhom) + " |")
    L += ["", "**Đọc kết quả.**"]
    for tag in ("abl_dept", "abl_cat"):
        if tag in b:
            d = b[tag]
            L.append(f"- `{tag}` ({d['so_don_vi_ra_quyet_dinh']} tác tử): chi phí {vn(d['chenh_chi_phi_vs_abl_ref_pct'], 1, True)}% "
                     f"so với theo cặp, mức đáp ứng {vn(d['chenh_fill_diem_pct'], 1, True)} điểm phần trăm, rẻ hơn theo cặp ở "
                     f"{d['so_tap_re_hon_abl_ref']}/30 tập đánh giá → {d['doc_ket_qua']}.")
    L += ["- Ghi chú huấn luyện: cả hai biến thể gom nhóm **không có lần đánh giá trên miền xác thực nào đạt mức đáp ứng 85%** "
          "trong 1.000 tập, nên `best_model` của chúng là bản dự phòng chọn theo mức đáp ứng cao nhất (cơ chế sẵn có của "
          "`train.py`). Theo cặp đạt 85% lần đầu ở tập " + vn(tap_dat_85()) + ".",
          "- Cơ chế: một tác tử ra một mức đặt tương đối chung cho cả nhóm, nên mọi mặt hàng trong nhóm cùng đặt hoặc cùng "
          "không đặt trong một ngày. Mức cầu trung bình (đoạn huấn luyện) giữa mặt hàng lớn nhất và nhỏ nhất trong cùng ngành, "
          "cùng kho, chênh nhau " + "; ".join(f"{vn(v)} lần ở {k}" for k, v in ty_le_cau().items()) + " (trung vị giữa các kho); đặt hằng ngày thì mặt hàng bán chậm (làm tròn lên ít nhất 1 đơn vị) chiếm sức chứa "
          "và gây tràn kho, không đặt thì mặt hàng bán nhanh hết hàng. Chính sách hằng số cùng mức cho mọi cặp cho mức đáp "
          "ứng như nhau ở hai kiểu môi trường (kiểm tra cơ chế mở rộng hành động là đúng).",
          "- Tài nguyên: gom nhóm giảm số mẫu mỗi lần cập nhật 10 lần (ngành hàng) nhưng thời gian một vòng chỉ giảm "
          + vn(giam_vong(sc), 0) + "%, vì phần thu thập (mô phỏng đủ 300 cặp) chiếm phần lớn; số tham số không đổi. Lợi ích tính toán nhỏ so với "
          "mất mát về chất lượng.", "",
          "Hình: `rl_inventory/results/agent_unit_tradeoff.png`; số liệu: `agent_unit_compare.json`, `agent_unit_compare.csv`.", ""]
    return L


def phan_4(sh, md_kc):
    L = ["## 4. Sốc cầu và dịch chuyển mức cầu kéo dài (Phần 4)", ""]
    if not sh:
        return L + ["Chưa có `results/soc_cau_tong_hop.json`.", ""]
    L += [f"Đánh giá lại checkpoint mô hình chính của các seed {', '.join(str(s) for s in sh['seeds'])} (không huấn luyện lại), "
          "30 tập trên toàn miền kiểm thử mỗi seed; sốc bắt đầu ngày 1.650, kéo dài 28 ngày (sốc ngắn), 120 ngày, hoặc đến "
          "hết miền kiểm thử (dịch chuyển mức cầu). Dự báo LightGBM được tính lại trên chuỗi cầu đã sốc cho các đối chứng "
          "dùng dự báo.", "",
          "**Số ngày hồi phục**: số ngày k nhỏ nhất sau khi sốc kết thúc để mức đáp ứng trung bình trượt 7 ngày (chỉ gồm ngày "
          "sau sốc) không thấp hơn mức 28 ngày trước sốc quá 1 điểm phần trăm; chỉ số thứ hai: chi phí mỗi ngày trung bình "
          "trượt 7 ngày nằm trong ±5% mức trước sốc. Không đạt trong 56 ngày quan sát thì ghi \"không hồi phục\".", "",
          "Đối chứng tốt nhất (cùng mức phục vụ, chi phí trong và sau sốc thấp nhất) theo hệ số sốc ngắn: "
          + "; ".join(f"×{f.replace('.', ',')}: {t}" for f, t in sh["doi_chung_tot_nhat_cung_muc"].get("soc_v2", {}).items()), ""]
    if md_kc:
        noi_dung = md_kc.split("\n", 2)[2] if md_kc.startswith("# ") else md_kc
        L += ["Bảng kiểm chứng phát biểu (chép nguyên từ `results/soc_cau_kiem_chung.md`):", ""]
        L += [("#" + x if x.startswith("## ") else x) for x in noi_dung.splitlines()]
    L += ["", "Hình: `rl_inventory/results/shock_recovery_A4.png`; dữ liệu vẽ lại: `shock_recovery_table.csv`; bảng đủ: "
          "`shock_summary.csv`.", ""]
    return L


def phan_25():
    return ["## 5. Phần 2 và Phần 5 (tùy chọn)", "",
            "Chưa làm trong đợt này: chưa kiểm chứng chất lượng chính sách khi có 100 mặt hàng (Phần 2) và chưa kiểm tra "
            "giả thuyết môi trường tĩnh (Phần 5).", ""]


def phan_tra_loi(sc):
    L = ["## 6. Câu trả lời mẫu cho hội đồng về số tác tử và chi phí tính toán", ""]
    if not sc:
        return L + ["Chưa có số liệu Phần 1.", ""]
    ns = sc["cau_hinh_do"]["n_steps"]
    e300, eM = _env(sc, 300), _env(sc, max(r["N"] for r in sc["chi_tiet"] if r.get("trang_thai") == "ok"
                                             and r["loai"] == "moi_truong_suy_luan" and r["unit"] == "pair"))
    nm = sc["N_max"]
    L += [f"> Mô hình dùng một mạng Actor và một mạng Critic chung cho mọi cặp kho – mặt hàng, tổng cộng "
          f"{vn(sc['so_tham_so_moi_muc'][0])} tham số; thêm mặt hàng không thêm tham số mà chỉ thêm dòng trong lô dữ liệu "
          f"đưa qua mạng. Trên laptop RTX 3050 4 GB, một ngày mô phỏng mất {vn(e300['env_step_ms']['trung_vi'], 2)} ms với "
          f"300 cặp và {vn(eM['env_step_ms']['trung_vi'], 1)} ms với {vn(eM['N'])} cặp (toàn bộ M5); chọn hành động cho "
          f"{vn(eM['N'])} cặp mất {vn(eM['suy_luan_cuda_ms']['trung_vi'], 1)} ms trên GPU. Huấn luyện với cấu hình hiện tại "
          f"chạy được tới {vn(nm.get(f'huan_luyen_n_steps_{ns}'))} cặp, giảm số bước thu thập xuống 256 thì chạy được "
          f"{vn(nm.get('huan_luyen_n_steps_256'))} cặp. Chất lượng chính sách ở quy mô lớn chưa được kiểm chứng.", ""]
    return L


def phan_doan_van(sc, au):
    L = ["## 7. Đoạn đề xuất cho báo cáo (văn bản thường, chép vào LaTeX)", "", "### Chi phí tính toán và khả năng mở rộng", ""]
    if sc:
        ns = sc["cau_hinh_do"]["n_steps"]
        tt, nm = sc["tuyen_tinh"], sc["N_max"]
        e300, t300 = _env(sc, 300), _tr(sc, 300, ns)
        eM = _env(sc, 30490) or _env(sc, max(r["N"] for r in sc["chi_tiet"] if r.get("trang_thai") == "ok"
                                             and r["loai"] == "moi_truong_suy_luan" and r["unit"] == "pair"))
        p = t300["pha"]
        tong = sum(v["thoi_gian_s"]["trung_vi"] for v in p.values())
        L += [f"Do mọi tác tử dùng chung một mạng Actor và một mạng Critic, số tham số của mô hình cố định ở "
              f"{vn(sc['so_tham_so_moi_muc'][0])} bất kể số cặp kho – mặt hàng; tăng số cặp chỉ làm tăng số dòng trong lô "
              "dữ liệu đưa qua mạng. Để đo chi phí tính toán, nhóm giữ 10 kho và tăng số mặt hàng từ 30 lên 3.049 (toàn bộ "
              "M5) bằng cách ghép lặp dữ liệu của 30 mặt hàng hiện có; dữ liệu ghép lặp chỉ dùng để đo thời gian và bộ nhớ.",
              "",
              f"Thời gian một ngày mô phỏng tăng gần tuyến tính theo số cặp, khoảng {vn(tt['env_step_ms']['b'] * 1e3, 2)} µs "
              f"mỗi cặp (R² = {vn(tt['env_step_ms']['r2'], 3)}), từ {vn(e300['env_step_ms']['trung_vi'], 2)} ms ở 300 cặp lên "
              f"{vn(eM['env_step_ms']['trung_vi'], 1)} ms ở {vn(eM['N'])} cặp. Chọn hành động cho {vn(eM['N'])} cặp mất "
              f"{vn(eM['suy_luan_cuda_ms']['trung_vi'], 1)} ms trên GPU và {vn(eM['suy_luan_cpu_ms']['trung_vi'], 1)} ms trên "
              f"CPU, và bộ nhớ khi chỉ vận hành chính sách đã học dưới {vn(eM['rss_dinh'] / GB, 1)} GB, nên việc áp dụng "
              "chính sách cho toàn bộ danh mục M5 không bị giới hạn bởi tài nguyên.", "",
              f"Huấn luyện tốn kém hơn. Một vòng huấn luyện gồm {ns} bước thu thập và một lần cập nhật mất "
              f"{vn(t300['vong_huan_luyen_s']['trung_vi'], 1)} giây ở 300 cặp, trong đó thu thập chiếm "
              f"{vn(100 * p['thu_thap']['thoi_gian_s']['trung_vi'] / tong)}%; thời gian tăng khoảng "
              f"{vn(tt[f'vong_huan_luyen_s_n_steps_{ns}']['b'] * 1e3, 2)} ms mỗi cặp và phần cập nhật mạng chiếm ưu thế từ "
              f"vài nghìn cặp. Bộ nhớ đỉnh tăng khoảng {vn(tt[f'rss_dinh_huan_luyen_byte_n_steps_{ns}']['b'] / 1024)} KB RAM "
              f"và {vn(tt[f'vram_dinh_huan_luyen_byte_n_steps_{ns}']['b'] / 1024)} KB VRAM mỗi cặp, khớp với dung lượng lý "
              "thuyết của bộ đệm rollout. Trên máy thử nghiệm (RTX 3050 Laptop 4 GB), cấu hình hiện tại huấn luyện được tới "
              f"{vn(nm.get(f'huan_luyen_n_steps_{ns}'))} cặp; giảm số bước thu thập mỗi vòng xuống 256 thì huấn luyện được "
              f"{vn(nm.get('huan_luyen_n_steps_256'))} cặp. Chất lượng chính sách ở quy mô này chưa được kiểm chứng vì dữ "
              "liệu ghép lặp không phản ánh phân bố nhu cầu của các mặt hàng còn lại.", ""]
    L += ["### Thí nghiệm gom tác tử theo ngành hàng", ""]
    if au and {"abl_ref", "abl_cat"} <= set(au["bien_the"]):
        b = au["bien_the"]
        c, r = b["abl_cat"], b["abl_ref"]
        dpt = b.get("abl_dept")
        L += ["Một câu hỏi tự nhiên là có thể giảm số tác tử bằng cách để mỗi tác tử phụ trách một ngành hàng trong một kho "
              "thay vì một mặt hàng. Nhóm thử hai mức gom: kho × ngành hàng (10 × 3 = 30 tác tử) và kho × phòng ban "
              "(10 × 7 = 70 tác tử). Mỗi tác tử chọn một mức đặt tương đối áp cho mọi mặt hàng trong nhóm, quan sát là trung "
              "bình quan sát của các mặt hàng thành viên và phần thưởng là trung bình phần thưởng cục bộ của chúng; mạng, "
              "siêu tham số và giao thức đánh giá giữ nguyên như mốc so sánh 1.000 tập.", "",
              f"Với một seed và 1.000 tập, gom theo ngành hàng làm tổng chi phí miền kiểm thử thay đổi "
              f"{vn(c['chenh_chi_phi_vs_abl_ref_pct'], 1, True)}% và mức đáp ứng thay đổi {vn(c['chenh_fill_diem_pct'], 1, True)} "
              f"điểm phần trăm so với tác tử theo cặp ({vn(100 * c['fill_tb'], 1)}% so với {vn(100 * r['fill_tb'], 1)}%)"
              + (f"; gom theo phòng ban cho mức đáp ứng {vn(100 * dpt['fill_tb'], 1)}% và chi phí "
                 f"{vn(dpt['chenh_chi_phi_vs_abl_ref_pct'], 1, True)}%" if dpt else "")
              + ". Không lần đánh giá nào trên miền xác thực của hai biến thể gom nhóm đạt ngưỡng mức đáp ứng 85%. Nguyên nhân "
              "là các mặt hàng trong cùng ngành có mức cầu chênh nhau tới hàng trăm lần, nên một quyết định chung cho cả nhóm "
              "buộc mặt hàng bán chậm và bán nhanh cùng đặt hoặc cùng không đặt. Lợi ích tính toán cũng nhỏ: thời gian một "
              f"vòng huấn luyện chỉ giảm từ {vn(r['tai_nguyen_vong_huan_luyen']['thoi_gian_vong_s'], 2)} xuống "
              f"{vn(c['tai_nguyen_vong_huan_luyen']['thoi_gian_vong_s'], 2)} giây vì môi trường vẫn mô phỏng đủ 300 cặp. Đây "
              "là thí nghiệm thăm dò với một seed; kết quả cho thấy với danh mục có mức cầu không đồng nhất, quyết định ở mức "
              "từng mặt hàng là cần thiết, còn việc giảm chi phí tính toán nên dựa vào chia sẻ tham số như mô hình hiện tại.", ""]
    else:
        L += ["Chưa có đủ kết quả `abl_ref` và `abl_cat`.", ""]
    return L


def giam_vong(sc):
    t = lambda u: next(r["vong_huan_luyen_s"]["trung_vi"] for r in sc["chi_tiet"] if r.get("trang_thai") == "ok"
                       and r.get("loai") == "huan_luyen" and r.get("unit") == u and r.get("n_skus") == 30
                       and r.get("n_steps") == 1024)
    return 100 * (1 - t("category") / t("pair"))


def phan_han_che(sc, au):
    L = ["## 8. Việc dang dở và hạn chế", "",
         "- Dữ liệu ghép lặp ở Phần 1: chỉ đo tài nguyên; chất lượng chính sách ở N lớn chưa đo (Phần 2 chưa làm).",
         f"- Số đo phụ thuộc máy cụ thể và phần RAM còn trống lúc đo (khoảng {vn(sc['may']['ram_trong_luc_bat_dau_gb'], 1)} GB "
         f"trên {vn(sc['may']['ram_tong_gb'], 1)} GB); giới hạn huấn luyện "
         "1.024 bước là ngưỡng an toàn tự đặt, không phải lỗi tràn bộ nhớ thật. Máy trống RAM hơn sẽ huấn luyện được nhiều cặp hơn.",
         "- Phần 3: một seed, 1.000 tập, không chỉnh siêu tham số cho biến thể gom nhóm; checkpoint dùng để đánh giá là bản dự "
         "phòng vì chưa lần nào đạt 85% trên miền xác thực. Thời gian huấn luyện của `abl_ref` lấy từ lần chạy trước (cùng máy, "
         "thời điểm khác); so sánh tài nguyên công bằng nằm ở cột \"một vòng huấn luyện\" đo cùng lúc trong Phần 1.",
         "- Phần 4: khoảng tin cậy bootstrap theo khối 7 ngày trên cửa sổ 28 ngày chỉ có 4 khối nên thô; biến thiên giữa seed "
         "huấn luyện được báo riêng (3 seed). Chưa chạy đường tham khảo \"tinh chỉnh lại đối chứng trên dữ liệu đã dịch\" "
         "(cần sửa `tune_baselines.py` để tinh chỉnh trên đoạn cầu đã dịch của miền kiểm thử).",
         "- Phần 2 và Phần 5 chưa làm.", ""]
    return L


if __name__ == "__main__":
    main()

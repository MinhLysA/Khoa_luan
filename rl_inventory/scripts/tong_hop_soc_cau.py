"""
scripts/tong_hop_soc_cau.py
===========================
Tong hop soc cau ngan va dich chuyen muc cau keo dai (Phan 4) tu cac file
results/regime_analysis_<tag>_s<seed>.json do scripts/regime_analysis.py sinh ra, qua nhieu seed huan luyen:

- results/shock_summary.csv          : moi dong mot (kich ban, he so, seed, chinh sach, cua so)
- results/shock_recovery_table.csv   : chuoi theo ngay (fill, fill trung binh truot 7 ngay, chi phi) de ve lai hinh
- results/shock_recovery_A4.png      : fill trung binh truot 7 ngay cua IPPO va doi chung tot nhat o soc x2, x3
- results/soc_cau_tong_hop.json      : trung binh / do lech giua seed, so ngay hoi phuc, chenh lech chi phi
- results/soc_cau_kiem_chung.md      : moi phat bieu nhom muon dung -> duoc so lieu ung ho / khong / chua du

Doi chung tot nhat (hinh): trong cac doi chung CUNG MUC PHUC VU, chinh sach co chi phi moi ngay trung binh
(trong + sau soc, trung binh 3 seed) thap nhat o he so do.

Cach dung:
    python scripts/tong_hop_soc_cau.py --tags soc_v2 dich_chuyen dich_chuyen_het --seeds 42 1 2
    python scripts/tong_hop_soc_cau.py --mo_hinh bs   # doc regime_analysis_<tag>_bs_s<seed>.json, ghi file *_bs.*
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TRUC_TIEP = ("EOQ", "(s,S)", "Newsvendor")
KHONG_HP = 10 ** 6                                    # "khong hoi phuc" khi so sanh


def nhom_doi_chung(ten):
    if ten in TRUC_TIEP:
        return "tinh_chinh_truc_tiep"
    if ten.endswith("(cùng mức PV)"):
        return "cung_muc_phuc_vu"
    return "doi_chung_khac"


def doc(results, tag, seeds, hau=""):
    out = {}
    for s in seeds:
        p = results / f"regime_analysis_{tag}{hau}_s{s}.json"
        if p.exists():
            out[s] = json.loads(p.read_text(encoding="utf-8"))["B2_shock"]
    return out


def so_ngay(v):
    return v if isinstance(v, int) else KHONG_HP


def ma7(x):
    x = np.asarray(x, float)
    return np.array([np.nanmean(x[max(0, i - 6):i + 1]) if i >= 6 else np.nan for i in range(len(x))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["soc_v2", "dich_chuyen", "dich_chuyen_het"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 1, 2])
    ap.add_argument("--he_so_hinh", nargs="*", default=["2.0", "3.0"])
    ap.add_argument("--mo_hinh", default="", help="mo hinh khac mo hinh chinh (vd bs): file vao/ra co hau to _<mo_hinh>")
    a = ap.parse_args()
    results = ROOT / "results"
    hau = f"_{a.mo_hinh}" if a.mo_hinh else ""

    data = {t: doc(results, t, a.seeds, hau) for t in a.tags}
    data = {t: d for t, d in data.items() if d}
    if not data:
        raise SystemExit(f"Chua co results/regime_analysis_<tag>{hau}_s<seed>.json nao")

    rows, tong = [], {}
    for tag, per_seed in data.items():
        tong[tag] = {}
        for s, b2 in per_seed.items():
            for f, res in b2["results"].items():
                hp = b2.get("hoi_phuc", {}).get(f, {})
                ci = b2.get("cost_gap_ci95_block_bootstrap", {}).get(f, {})
                for ten, win in res.items():
                    for cs, v in win.items():
                        g = ci.get(ten, {}).get(cs) if ten != "IPPO" else None
                        rows.append({"kich_ban": tag, "he_so": f, "seed": s, "chinh_sach": ten,
                                     "nhom": "IPPO" if ten == "IPPO" else nhom_doi_chung(ten), "cua_so": cs,
                                     "so_ngay": v["n_days"], "fill": v["fill_rate"], "chi_phi_ngay": v["cost_per_day"],
                                     "ngay_hoi_phuc_fill": hp.get(ten, {}).get("so_ngay_hoi_phuc_fill", ""),
                                     "ngay_hoi_phuc_chi_phi": hp.get(ten, {}).get("so_ngay_hoi_phuc_chi_phi", ""),
                                     "chenh_chi_phi_IPPO_pct": g["gap_percent"] if g else "",
                                     "ci95_thap": g["ci95_low"] if g else "", "ci95_cao": g["ci95_high"] if g else "",
                                     "co_y_nghia": g["significant"] if g else ""})
        # trung binh / do lech giua seed
        for f in next(iter(per_seed.values()))["results"]:
            tong[tag][f] = {}
            for ten in next(iter(per_seed.values()))["results"][f]:
                d = {}
                for cs in ("Trước sốc", "Trong sốc", "Sau sốc"):
                    fl = [b2["results"][f][ten][cs]["fill_rate"] for b2 in per_seed.values() if cs in b2["results"][f].get(ten, {})]
                    cp = [b2["results"][f][ten][cs]["cost_per_day"] for b2 in per_seed.values() if cs in b2["results"][f].get(ten, {})]
                    if fl:
                        d[cs] = {"fill_tb": float(np.mean(fl)), "fill_dl": float(np.std(fl, ddof=1)) if len(fl) > 1 else 0.0,
                                 "chi_phi_tb": float(np.mean(cp)),
                                 "chi_phi_dl": float(np.std(cp, ddof=1)) if len(cp) > 1 else 0.0, "n_seed": len(fl)}
                d["ngay_hoi_phuc_fill"] = {s: b2.get("hoi_phuc", {}).get(f, {}).get(ten, {}).get("so_ngay_hoi_phuc_fill")
                                           for s, b2 in per_seed.items()}
                d["ngay_hoi_phuc_chi_phi"] = {s: b2.get("hoi_phuc", {}).get(f, {}).get(ten, {}).get("so_ngay_hoi_phuc_chi_phi")
                                              for s, b2 in per_seed.items()}
                if ten != "IPPO":
                    d["chenh_IPPO_pct"] = {cs: {s: (b2.get("cost_gap_ci95_block_bootstrap", {}).get(f, {}).get(ten, {}) or {})
                                                .get(cs) for s, b2 in per_seed.items()} for cs in ("Trong sốc", "Sau sốc")}
                tong[tag][f][ten] = d

    with open(results / f"shock_summary{hau}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ghi_chuoi_ngay(data, results / f"shock_recovery_table{hau}.csv")
    tot_nhat = doi_chung_tot_nhat(tong)
    if "soc_v2" in data:
        ve_hinh(data["soc_v2"], tot_nhat.get("soc_v2", {}), a.he_so_hinh, results / f"shock_recovery_A4{hau}.png")
    md, ket_luan = kiem_chung(data, tong)
    if a.mo_hinh:
        md = md.replace("# Kiểm chứng phát biểu về sốc cầu", f"# Kiểm chứng phát biểu về sốc cầu - mô hình {a.mo_hinh}", 1)
    (results / f"soc_cau_kiem_chung{hau}.md").write_text(md, encoding="utf-8")
    (results / f"soc_cau_tong_hop{hau}.json").write_text(json.dumps(
        {"seeds": a.seeds, "tags": list(data), "doi_chung_tot_nhat_cung_muc": tot_nhat,
         "ket_luan_phat_bieu": ket_luan, "tong_hop": tong}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md)
    print(f"Da luu results/shock_summary{hau}.csv, shock_recovery_table{hau}.csv, shock_recovery_A4{hau}.png, "
          f"soc_cau_tong_hop{hau}.json, soc_cau_kiem_chung{hau}.md")


def ghi_chuoi_ngay(data, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["kich_ban", "he_so", "seed", "chinh_sach", "ngay", "trong_soc", "fill_ngay", "fill_ma7", "chi_phi_ngay"])
        for tag, per_seed in data.items():
            for s, b2 in per_seed.items():
                x0, s0, L = b2["daily_fill_from_day"], b2["start"], b2["len"]
                for f, per_pol in b2["daily_fill"].items():
                    for ten, fl in per_pol.items():
                        cp = b2.get("daily_cost", {}).get(f, {}).get(ten, [None] * len(fl))
                        m = ma7(fl)
                        for i, v in enumerate(fl):
                            ngay = x0 + i
                            w.writerow([tag, f, s, ten, ngay, int(s0 <= ngay < s0 + L), v,
                                        "" if np.isnan(m[i]) else m[i], cp[i]])


def doi_chung_tot_nhat(tong):
    out = {}
    for tag, per_f in tong.items():
        out[tag] = {}
        for f, per_pol in per_f.items():
            ung_vien = {}
            for ten, d in per_pol.items():
                if ten == "IPPO" or "Trong sốc" not in d:
                    continue
                cs = [c for c in ("Trong sốc", "Sau sốc") if c in d]
                ung_vien[ten] = (nhom_doi_chung(ten) == "cung_muc_phuc_vu", np.mean([d[c]["chi_phi_tb"] for c in cs]))
            cm = {k: v[1] for k, v in ung_vien.items() if v[0]} or {k: v[1] for k, v in ung_vien.items()}
            out[tag][f] = min(cm, key=cm.get) if cm else None
    return out


def ve_hinh(per_seed, tot_nhat, he_so, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    phay = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    cm = 1 / 2.54
    he_so = [f for f in he_so if f in next(iter(per_seed.values()))["daily_fill"]]
    fig, axes = plt.subplots(1, len(he_so), figsize=(15.5 * cm, 7.5 * cm), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], he_so):
        b0 = next(iter(per_seed.values()))
        x0, s0, L = b0["daily_fill_from_day"], b0["start"], b0["len"]
        for ten, nhan, ls, lw, mau in [("IPPO", "IPPO", "-", 2.0, "#2a78d6"),
                                       (tot_nhat.get(f), None, "--", 1.4, "#eb6834")]:
            if not ten:
                continue
            chuoi = np.array([ma7(b2["daily_fill"][f][ten]) for b2 in per_seed.values()]) * 100
            x = np.arange(chuoi.shape[1]) + x0
            tb = np.nanmean(chuoi, axis=0)
            ax.plot(x, tb, ls=ls, lw=lw, color=mau, label=nhan or "Đối chứng cùng mức phục vụ tốt nhất")
            ax.text(0.98, 0.04, "" if nhan else ten.replace(" (cùng mức PV)", ""), transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8, color="#555555") if not nhan else None
            if len(chuoi) > 1:
                ax.fill_between(x, np.nanmin(chuoi, axis=0), np.nanmax(chuoi, axis=0), color=mau, alpha=0.15, lw=0)
        ax.axvspan(s0, s0 + L, color="#7f7f7f", alpha=0.15, lw=0)
        ax.set_xlabel(f"Ngày trong dữ liệu M5 (sốc ×{f.replace('.0', '').replace('.', ',')})")
        ax.grid(alpha=0.3, lw=0.4)
        ax.yaxis.set_major_formatter(phay)
    axes[0][0].set_ylabel("Mức đáp ứng, trung bình\ntrượt 7 ngày (%)")
    h, nh = axes[0][0].get_legend_handles_labels()
    fig.legend(h, nh, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def vn(x, d=0, dau=False):
    """So kieu Viet: dau cham ngan cach hang nghin, dau phay thap phan."""
    return f"{x:{'+' if dau else ''},.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def kiem_chung(data, tong):
    """Phat bieu -> ket luan. Quy uoc: dung o MOI truong hop (moi seed, he so, cua so, doi chung) ->
    'được số liệu ủng hộ'; dung duoi mot nua -> 'không'; con lai -> 'chưa đủ (chỉ đúng một phần)'."""
    L = ["# Kiểm chứng phát biểu về sốc cầu", "",
         "Sinh tự động bởi `scripts/tong_hop_soc_cau.py` từ `results/regime_analysis_<tag>_s<seed>.json`. "
         "Không huấn luyện lại; 30 tập đánh giá trên toàn miền kiểm thử mỗi seed huấn luyện.", "",
         "Quy ước kết luận: đúng ở mọi trường hợp = **được số liệu ủng hộ**; đúng ở dưới một nửa trường hợp = "
         "**không**; còn lại = **chưa đủ (chỉ đúng một phần)**. Đối chứng cổ điển gồm 3 đối chứng tinh chỉnh trực "
         "tiếp (EOQ, (s,S), Newsvendor) và các đối chứng chỉnh cùng mức phục vụ với IPPO; các đối chứng khác "
         "(theo nhóm, biết sức chứa, dùng dự báo) báo riêng ở cột cuối.", ""]
    ket_luan = {}
    if "soc_v2" not in data:
        return "\n".join(L + ["Chưa có kết quả sốc ngắn (soc_v2)."]), ket_luan
    per_seed = data["soc_v2"]
    seeds = list(per_seed)
    he_so_tang = [f for f in ("1.5", "2.0", "3.0", "4.0") if f in tong["soc_v2"]]

    def la_co_dien(t):
        return nhom_doi_chung(t) in ("tinh_chinh_truc_tiep", "cung_muc_phuc_vu")

    def dem(pred, fs, cs_list, chon):
        dung = tong_ = 0
        ngoai_le = []
        for s, b2 in per_seed.items():
            for f in fs:
                for ten in b2["results"][f]:
                    if ten == "IPPO" or not chon(ten):
                        continue
                    for cs in cs_list:
                        r = pred(b2, f, ten, cs)
                        if r is None:
                            continue
                        tong_ += 1
                        dung += bool(r)
                        if not r:
                            ngoai_le.append(f"seed {s}, ×{f}, {cs}, {ten}")
        return dung, tong_, ngoai_le

    def kl(d, t):
        if t == 0:
            return "chưa đủ (không có dữ liệu)"
        return "được số liệu ủng hộ" if d == t else ("không" if d < t / 2 else "chưa đủ (chỉ đúng một phần)")

    re_hon = lambda b2, f, ten, cs: (b2["results"][f]["IPPO"][cs]["cost_per_day"]
                                      < b2["results"][f][ten][cs]["cost_per_day"]) if cs in b2["results"][f][ten] else None
    nhanh_hon = lambda b2, f, ten, cs: (so_ngay(b2["hoi_phuc"][f]["IPPO"]["so_ngay_hoi_phuc_fill"])
                                        < so_ngay(b2["hoi_phuc"][f][ten]["so_ngay_hoi_phuc_fill"]))
    khong_cham_hon = lambda b2, f, ten, cs: (so_ngay(b2["hoi_phuc"][f]["IPPO"]["so_ngay_hoi_phuc_fill"])
                                             <= so_ngay(b2["hoi_phuc"][f][ten]["so_ngay_hoi_phuc_fill"]))
    fill_thap_hon = lambda b2, f, ten, cs: (b2["results"][f][ten][cs]["fill_rate"]
                                            < b2["results"][f]["IPPO"][cs]["fill_rate"])

    bang = [("(1) IPPO có chi phí mỗi ngày thấp hơn mọi đối chứng cổ điển trong và sau sốc ở hệ số 1,5; 2; 3; 4",
             re_hon, he_so_tang, ("Trong sốc", "Sau sốc")),
            ("(2) IPPO hồi phục mức đáp ứng nhanh hơn (ít ngày hơn) từng đối chứng cổ điển, sốc tăng cầu",
             nhanh_hon, he_so_tang, ("Sau sốc",)),
            ("(2b) IPPO hồi phục không chậm hơn từng đối chứng cổ điển, sốc tăng cầu",
             khong_cham_hon, he_so_tang, ("Sau sốc",)),
            ("(3) Đối chứng cổ điển có mức đáp ứng thấp hơn IPPO trong sốc tăng cầu",
             fill_thap_hon, he_so_tang, ("Trong sốc",)),
            ("(5a) Sốc giảm cầu ×0,5: IPPO rẻ hơn mọi đối chứng cổ điển trong và sau sốc",
             re_hon, ["0.5"] if "0.5" in tong["soc_v2"] else [], ("Trong sốc", "Sau sốc")),
            ("(5b) Sốc giảm cầu ×0,5: IPPO hồi phục không chậm hơn từng đối chứng cổ điển",
             khong_cham_hon, ["0.5"] if "0.5" in tong["soc_v2"] else [], ("Sau sốc",))]
    L += ["| Phát biểu | Kết luận | Số trường hợp đúng | Đối chứng khác (theo nhóm, biết sức chứa, dự báo) |",
          "|---|---|---|---|"]
    chi_tiet = []
    for ten, pred, fs, cs in bang:
        d, t, ngoai = dem(pred, fs, cs, la_co_dien)
        d2, t2, _ = dem(pred, fs, cs, lambda x: not la_co_dien(x))
        ket_luan[ten] = {"ket_luan": kl(d, t), "dung": d, "tong": t, "ngoai_le": ngoai,
                         "doi_chung_khac": {"ket_luan": kl(d2, t2), "dung": d2, "tong": t2}}
        L.append(f"| {ten} | **{kl(d, t)}** | {d}/{t} | {kl(d2, t2)} ({d2}/{t2}) |")
        if ngoai:
            chi_tiet.append((ten, ngoai))

    # (4) vung qua 3 seed: moi phat bieu co cung ket luan o tung seed khong
    L += ["", "## (4) Kết quả có vững qua các seed không", ""]
    vung = {}
    for ten, pred, fs, cs in bang:
        theo_seed = {}
        for s in seeds:
            d = t = 0
            for f in fs:
                for x in per_seed[s]["results"][f]:
                    if x == "IPPO" or not la_co_dien(x):
                        continue
                    for c in cs:
                        r = pred(per_seed[s], f, x, c)
                        if r is not None:
                            t += 1
                            d += bool(r)
            theo_seed[s] = kl(d, t)
        vung[ten] = theo_seed
        dong = ", ".join(f"seed {s}: {v}" for s, v in theo_seed.items())
        L.append(f"- {ten}: {dong} → {'cùng kết luận ở mọi seed' if len(set(theo_seed.values())) == 1 else 'KHÁC nhau giữa các seed'}.")
    ket_luan["(4) vung qua seed"] = vung

    # Bang so: chenh lech chi phi IPPO so voi tung doi chung (trung binh 3 seed)
    L += ["", "## Chênh lệch chi phí mỗi ngày của IPPO so với từng đối chứng (%, trung bình các seed; âm = IPPO rẻ hơn)", ""]
    fs_all = [f for f in ("0.5", "1.5", "2.0", "3.0", "4.0") if f in tong["soc_v2"]]
    L.append("| Đối chứng | " + " | ".join(f"×{f.replace('.0', '').replace('.', ',')} trong / sau" for f in fs_all) + " |")
    L.append("|---|" + "---|" * len(fs_all))
    for ten in tong["soc_v2"][fs_all[0]]:
        if ten == "IPPO":
            continue
        o = []
        for f in fs_all:
            d, ip = tong["soc_v2"][f][ten], tong["soc_v2"][f]["IPPO"]
            g = [100 * (ip[c]["chi_phi_tb"] / d[c]["chi_phi_tb"] - 1) for c in ("Trong sốc", "Sau sốc")]
            o.append(f"{vn(g[0], 1, True)} / {vn(g[1], 1, True)}")
        L.append(f"| {ten} | " + " | ".join(o) + " |")

    # So ngay hoi phuc
    L += ["", "## Số ngày hồi phục mức đáp ứng (theo seed)", "",
          "Định nghĩa: số ngày k nhỏ nhất sau khi sốc kết thúc để mức đáp ứng trung bình trượt 7 ngày (chỉ gồm ngày "
          "sau sốc) không thấp hơn mức 28 ngày trước sốc quá 1 điểm phần trăm; quan sát tối đa "
          f"{next(iter(per_seed.values())).get('quan_sat_sau', 28)} ngày sau sốc.", ""]
    L.append("| Chính sách | " + " | ".join(f"×{f.replace('.0', '').replace('.', ',')}" for f in fs_all) + " |")
    L.append("|---|" + "---|" * len(fs_all))
    for ten in tong["soc_v2"][fs_all[0]]:
        if ten != "IPPO" and not la_co_dien(ten):
            continue
        L.append(f"| {ten} | " + " | ".join(
            " / ".join(('—' if v is None else str(v)) for v in tong["soc_v2"][f][ten]["ngay_hoi_phuc_fill"].values()) for f in fs_all) + " |")

    # Dich chuyen keo dai
    for tag, tieu_de in (("dich_chuyen", "Dịch chuyển mức cầu kéo dài 120 ngày"),
                         ("dich_chuyen_het", "Dịch chuyển mức cầu đến hết miền kiểm thử")):
        if tag not in tong:
            continue
        L += ["", f"## {tieu_de}", "",
              "| Hệ số | Chính sách | Mức đáp ứng trong (TB ± ĐL) | Chi phí/ngày trong (TB ± ĐL) | Chênh lệch chi phí IPPO trong (%) | Số ngày hồi phục |",
              "|---|---|---|---|---|---|"]
        for f, per_pol in tong[tag].items():
            for ten, d in per_pol.items():
                if ten != "IPPO" and not la_co_dien(ten):
                    continue
                c = d["Trong sốc"]
                g = "" if ten == "IPPO" else vn(100 * (per_pol['IPPO']['Trong sốc']['chi_phi_tb'] / c['chi_phi_tb'] - 1), 1, True)
                L.append(f"| ×{f.replace('.', ',')} | {ten} | {vn(100 * c['fill_tb'], 1)} ± {vn(100 * c['fill_dl'], 1)} | "
                         f"{vn(c['chi_phi_tb'])} ± {vn(c['chi_phi_dl'])} | {g} | "
                         f"{' / '.join(('—' if v is None else str(v)) for v in d['ngay_hoi_phuc_fill'].values())} |")
    if chi_tiet:
        L += ["", "## Ngoại lệ (trường hợp phát biểu sai)", ""]
        for ten, ngoai in chi_tiet:
            L.append(f"- {ten}: {len(ngoai)} trường hợp, ví dụ: " + "; ".join(ngoai[:8]) + ("; ..." if len(ngoai) > 8 else ""))
    L += ["", "Khoảng tin cậy bootstrap theo khối 7 ngày của từng cửa sổ (28 ngày, 4 khối) có trong "
          "`regime_analysis_<tag>_s<seed>.json` và `shock_summary.csv`; vì chỉ 4 khối nên chỉ để tham khảo."]
    return "\n".join(L) + "\n", ket_luan


if __name__ == "__main__":
    main()

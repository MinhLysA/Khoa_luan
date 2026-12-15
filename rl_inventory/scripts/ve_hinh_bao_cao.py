"""Ve cac hinh dua vao bao cao (Report KLTN/media) tu ket qua trong results/. Khong chay mo phong.

    python scripts/ve_hinh_bao_cao.py

Moi hinh ve dung kho in: rong 6,3 inch ~ bang vung chu A4 (15,5 cm), chu 9-10pt nen khi in khong bi thu nho.
Nguon: train_log_main_s42.csv, summary_main_s42.json, baseline_frontier.json, same_service_*.json,
regime_analysis_main{,_s1,_s2}.json (B1, B2, B3), policy_behavior_main.json.
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.patches
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MEDIA = ROOT.parent / "Report KLTN" / "media"
SEEDS = ("42", "1", "2")
RONG = 6.3                      # inch, bang be rong vung chu A4

# Bang mau phan loai da kiem dinh mu mau (thu tu co dinh); xam cho doi chung khi chi can lam noi IPPO
XANH, CAM, NGOC, VANG, HONG, TIM = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
XAM, CHU = "#a3a29c", "#52514e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 8.5, "axes.edgecolor": CHU, "savefig.dpi": 300})


def _so(v, _=None):
    """So kieu Viet: 2.000 cho hang nghin, 0,5 cho thap phan, dau tru toan hoc."""
    if float(v).is_integer():
        s = f"{int(v):,}".replace(",", ".")
    else:
        s = f"{v:g}".replace(".", ",")
    return s.replace("-", "−")


def _ten(t):
    """Ten chinh sach in nghieng (s, S) nhu trong bai."""
    return t.replace("(s,S)", "$(s, S)$")


SO = matplotlib.ticker.FuncFormatter(_so)


def luu(fig, ten):
    for a in fig.findobj(matplotlib.axes.Axes):      # ca truc trong hinh con (subfigure)
        for truc in (a.xaxis, a.yaxis):           # chi truc so, khong dong vao nhan chu
            if isinstance(truc.get_major_formatter(), matplotlib.ticker.ScalarFormatter):
                truc.set_major_formatter(SO)
    fig.savefig(MEDIA / ten, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def duong_cong_hoc():
    d = pd.read_csv(RES / "train_log_main_s42.csv")
    fig, ax = plt.subplots(2, 2, figsize=(RONG, 4.6), sharex=True, layout="constrained")
    ax = ax.ravel()
    ax[0].plot(d.episode, d.reward_raw.rolling(20, min_periods=1).mean() / 1e6, color=XANH, lw=1.2)
    ax[0].set(title="(a) Phần thưởng tích lũy", ylabel="Triệu")
    ax[1].plot(d.episode, d.fill_rate * 100, color="#86b6ef", lw=0.6, label="Miền huấn luyện")
    ev = d.dropna(subset=["eval_fill"])
    ax[1].plot(ev.episode, ev.eval_fill * 100, color=XANH, lw=1.6, label="Miền xác thực")
    ax[1].axhline(85, color=CHU, ls="--", lw=0.8)
    ax[1].set(title="(b) Tỷ lệ đáp ứng", ylabel="%", ylim=(60, 100))
    ax[1].legend(loc="lower right")
    ax[2].plot(d.episode, d.entropy, color=CAM, lw=0.8)
    ax[2].set(title="(c) Entropy của chính sách")
    ax[3].plot(d.episode, d.explained_variance, color=NGOC, lw=0.6)
    ax[3].set(title="(d) Phương sai giải thích được", ylim=(-0.05, 1.0))
    for a in ax:
        a.grid(alpha=0.3)
    for a in ax[2:]:
        a.set_xlabel("Tập huấn luyện")
    luu(fig, "duong_cong_hoc.png")


def bang_tong_hop(tag):
    d = json.loads((RES / f"summary_{tag}.json").read_text(encoding="utf-8"))
    return pd.DataFrame(d["summary"]).set_index("policy")


def so_sanh_baseline():
    """Khong dua vao bao cao (bang so lieu da du); giu cho poster."""
    bang = [bang_tong_hop(f"main_s{s}") for s in SEEDS]
    ippo = pd.concat([b.loc[["IPPO"]] for b in bang]).mean(numeric_only=True)
    goc = bang[0].drop(index=["IPPO", "Newsvendor dự báo"])   # NV du bao khac loai thong tin, so o Cau 4
    goc.loc["IPPO"] = ippo
    goc = goc.sort_values("total_cost_mean")
    ten = [t.replace(" theo nhóm", "\ntheo nhóm").replace(" biết sức chứa", "\nbiết sức chứa") for t in goc.index]
    mau = [XANH if t == "IPPO" else XAM for t in goc.index]
    x = np.arange(len(goc))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].bar(x, goc.total_cost_mean / 1e6, color=mau, width=0.7)
    ax[0].set(title="(a) Tổng chi phí vận hành", ylabel="Triệu đơn vị", ylim=(1.9, 2.55))
    for i, v in enumerate(goc.total_cost_mean / 1e6):
        ax[0].text(i, v + 0.008, f"{v:.2f}".replace(".", ","), ha="center", fontsize=8, color=CHU)
    ax[1].bar(x, goc.fill_rate_mean * 100, color=mau, width=0.7)
    ax[1].axhline(85, color=CHU, ls="--", lw=0.8)
    ax[1].set(title="(b) Tỷ lệ đáp ứng", ylabel="%", ylim=(80, 93))
    for i, v in enumerate(goc.fill_rate_mean * 100):
        ax[1].text(i, v + 0.15, f"{v:.1f}".replace(".", ","), ha="center", fontsize=8, color=CHU)
    day = np.zeros(len(goc))
    for cot, nhan, m in [("holding_cost_mean", "Lưu kho", XANH), ("stockout_cost_mean", "Thiếu hàng", CAM),
                         ("ordering_cost_mean", "Đặt hàng", NGOC), ("overflow_cost_mean", "Tràn kho", VANG)]:
        v = goc[cot].values / 1e6
        ax[2].bar(x, v, bottom=day, color=m, width=0.7, label=nhan, edgecolor="white", linewidth=1)
        day += v
    ax[2].set(title="(c) Cơ cấu chi phí", ylabel="Triệu đơn vị")
    ax[2].legend(fontsize=8, loc="upper left", ncol=2)
    ax[2].set_ylim(0, 3.0)
    for a in ax:
        a.set_xticks(x, ten, rotation=40, ha="right", fontsize=8)
        a.grid(axis="y", alpha=0.3)
        a.yaxis.set_major_formatter(SO)
    fig.tight_layout()
    fig.savefig(MEDIA / "so_sanh_baseline.png")
    plt.close(fig)


def danh_doi():
    bien = json.loads((RES / "baseline_frontier.json").read_text(encoding="utf-8"))
    bang = bang_tong_hop("main_s42")
    fig, ax = plt.subplots(figsize=(RONG, 3.8), layout="constrained")
    # Duong bien: cau hinh khong bi troi tren mien xac thuc, ve chi phi va ty le dap ung tren mien kiem thu
    for ten, m in [("(s,S)", CAM), ("Newsvendor", NGOC), ("Newsvendor dự báo", TIM)]:
        p = sorted(bien[ten], key=lambda q: q["test_fill"])
        ax.plot([q["test_fill"] * 100 for q in p], [q["test_cost"] / 1e6 for q in p], ".-", color=m,
                lw=1.2, ms=4, label=f"Đường biên {_ten(ten)}")
    for ten in bang.index.drop("IPPO"):
        m = {"(s,S)": CAM, "Newsvendor": NGOC, "Newsvendor dự báo": TIM}.get(ten, XAM)
        ax.plot(bang.loc[ten, "fill_rate_mean"] * 100, bang.loc[ten, "total_cost_mean"] / 1e6, "x",
                color=m, ms=8, mew=2, zorder=5)      # nam tren o vuong IPPO ket hop du bao
    ax.plot([], [], "x", color=XAM, ms=8, mew=2, label="Cấu hình rẻ nhất của đối chứng")
    for tag, nhan, mk in [("main", "IPPO", "o"), ("forecast_safety", "IPPO kết hợp dự báo", "s")]:
        f, c = [], []
        for s in SEEDS:
            r = json.loads((RES / f"same_service_{tag}_s{s}.json").read_text(encoding="utf-8"))["ket_qua"]["IPPO"]
            f.append(r["fill"] * 100)
            c.append(r["cost"] / 1e6)
        ax.plot(f, c, mk, color=XANH if tag == "main" else "#184f95", ms=9, mec="white", mew=1.5,
                label=f"{nhan} (ba hạt giống)")
    ax.set(xlabel="Tỷ lệ đáp ứng trên miền kiểm thử (%)", ylabel="Tổng chi phí vận hành (triệu)",
           xlim=(85, 93), ylim=(1.85, 2.6))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    luu(fig, "danh_doi_chi_phi_dich_vu.png")


def theo_giai_doan():
    """Hinh theo giai doan nhu cau (B1 cua regime_analysis.py), xep hai hang cho vua kho A4."""
    d = json.loads((RES / "regime_analysis_main.json").read_text(encoding="utf-8"))
    b1, gap = d["B1_regimes"], d["B1_cost_gap_IPPO_vs_percent"]
    pols = [("IPPO", "IPPO", XANH), ("(s,S)", "(s,S)", CAM), ("Newsvendor", "Newsvendor", NGOC),
            ("(s,S) (cùng mức PV)", "(s,S) cùng mức phục vụ", VANG),
            ("Newsvendor (cùng mức PV)", "Newsvendor cùng mức phục vụ", HONG)]
    cats = [c for c in b1["IPPO"] if c != "Toàn miền test"]
    nhan = {"Trung bình": "Trung\nbình", "Biến động": "Biến\nđộng", "Ngày có sự kiện": "Có sự\nkiện",
            "Ngày SNAP": "Ngày\nSNAP", "Cuối tuần": "Cuối\ntuần", "Mùa lễ (T11-T12)": "Mùa lễ",
            "Ngày thường": "Ngày\nthường", "Ổn định": "Ổn\nđịnh"}
    x = np.arange(len(cats))
    fig, ax = plt.subplots(2, 1, figsize=(RONG, 5.6), layout="constrained")
    w = 0.8 / len(pols)
    for i, (k, ten, m) in enumerate(pols):
        ax[0].bar(x + (i - 2) * w, [b1[k][c]["fill_rate"] * 100 for c in cats], w * 0.9, label=_ten(ten), color=m)
    ax[0].set(title="(a) Tỷ lệ đáp ứng theo giai đoạn", ylabel="Tỷ lệ đáp ứng (%)", ylim=(75, 95))
    h, l = ax[0].get_legend_handles_labels()
    trong = matplotlib.patches.Rectangle((0, 0), 1, 1, fc="none", ec="none")
    # xep theo cot: IPPO | (s,S) tren, cung muc phuc vu duoi | Newsvendor tren, cung muc phuc vu duoi
    ax[0].legend([h[0], trong, h[1], h[3], h[2], h[4]], [l[0], "", l[1], l[3], l[2], l[4]],
                 ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    refs = [("(s,S) (cùng mức PV)", "So với $(s, S)$ cùng mức phục vụ", VANG),
            ("Newsvendor (cùng mức PV)", "So với Newsvendor cùng mức phục vụ", HONG)]
    for i, (k, ten, m) in enumerate(refs):
        ax[1].bar(x + (i - 0.5) * 0.36, [gap[k][c] for c in cats], 0.34, label=ten, color=m)
    ax[1].axhline(0, c=CHU, lw=0.8)
    ax[1].set(title="(b) Chênh lệch chi phí mỗi ngày của IPPO (âm là IPPO rẻ hơn)", ylabel="%",
              ylim=(min(min(gap[k][c] for c in cats) for k, _, _ in refs) * 1.4, 0.5))
    ax[1].legend(loc="lower right")
    for a in ax:
        a.set_xticks(x, [nhan.get(c, c) for c in cats])
        a.axvline(2.5, color=XAM, ls=":", lw=1)          # tach nhom theo bien dong va nhom theo lich
        a.grid(axis="y", alpha=0.3)
    luu(fig, "hinh_theo_giai_doan_nhu_cau.png")


def hanh_vi():
    """Hinh hanh vi chinh sach (policy_behavior.py): (a), (b) hang tren, (c) hang duoi."""
    d = json.loads((RES / "policy_behavior_main.json").read_text(encoding="utf-8"))
    beh, perm, thr = d["behavior"], d["permutation_importance"], d["threshold"]
    mau = {"IPPO": XANH}
    fig = plt.figure(figsize=(RONG, 6.4), layout="constrained")
    tren, duoi = fig.subfigures(2, 1, height_ratios=[1, 1.05])   # nhan dai cua (c) khong day lech hang tren
    a0, a1 = tren.subplots(1, 2)
    a2 = duoi.subplots()
    for ten, b in beh.items():
        nhan = _ten(ten.replace(" (cùng mức PV)", " cùng mức\nphục vụ"))
        m = mau.get(ten, CAM)
        ox = [r["cover_days"].replace("[", "").replace(")", "").replace(", ", "–").replace("8–inf", "≥8")
              for r in b["bins"]]
        a0.plot(ox, [r["p_order"] * 100 for r in b["bins"]], "o-", color=m, ms=4, label=nhan)
        a1.hist(np.asarray(b["fill_pair"]) * 100, bins=np.linspace(40, 100, 31), alpha=0.6, color=m, label=nhan)
    a0.set(title="(a) Xác suất đặt hàng", xlabel="Số ngày tồn kho", ylabel="%", ylim=(0, 105))
    a0.legend(loc="upper right")
    a1.axvline(thr * 100, c="k", ls="--", lw=1)
    a1.text(thr * 100 - 2, a1.get_ylim()[1] * 0.97, f"ngưỡng {thr * 100:.0f}%", ha="right", va="top", fontsize=8.5)
    a1.set(title="(b) Tỷ lệ đáp ứng của 300 cặp", xlabel="Tỷ lệ đáp ứng (%)", ylabel="Số cặp")
    a1.legend(loc="center left")
    for a in (a0, a1):
        a.grid(axis="y", alpha=0.3)
    items = sorted(perm.items(), key=lambda kv: kv[1]["delta_cost_percent"])
    a2.barh([k.replace(" & ", " và ") for k, _ in items], [v["delta_cost_percent"] for _, v in items],
            color=XANH, height=0.65)
    a2.set(title="(c) Chi phí tăng khi xáo trộn từng nhóm đặc trưng", xlabel="Mức tăng chi phí (%)")
    a2.grid(axis="x", alpha=0.3)
    luu(fig, "hinh_hanh_vi_chinh_sach.png")


def su_co():
    """Chenh lech chi phi moi ngay cua IPPO trong su co (B2 soc tang cau, B3 dut gay), 3 hat giong:
    cot = trung binh, rau = min-max. Bo soc giam x0,5 (IPPO dat hon, da neu trong bai va bang)."""
    kq = []
    for s in SEEDS:
        d = json.loads((RES / f"regime_analysis_main{'' if s == '42' else '_s' + s}.json").read_text(encoding="utf-8"))
        r = {f"Nhu cầu ×{f:g}".replace(".", ","): d["B2_shock"]["results"][str(f)] for f in (1.5, 2.0, 3.0, 4.0)}
        r.update({"Giao thiếu 50%" if "thiếu" in t else t: v["results"] for t, v in d["B3_gian_doan"]["results"].items()})
        kq.append(r)
    su = list(kq[0])
    refs = [("Newsvendor dự báo", "So với Newsvendor dự báo", TIM),
            ("Newsvendor dự báo (cùng mức PV)", "So với Newsvendor dự báo cùng mức phục vụ", HONG),
            ("(s,S) biết sức chứa", "So với (s,S) biết sức chứa", CAM)]
    y = np.arange(len(su))
    fig, ax = plt.subplots(figsize=(RONG, 4.6), layout="constrained")
    for i, (k, ten, m) in enumerate(refs):
        g = np.array([[100 * (r[t]["IPPO"]["Trong sốc"]["cost_per_day"] / r[t][k]["Trong sốc"]["cost_per_day"] - 1)
                       for r in kq] for t in su])
        tb = g.mean(1)
        ax.barh(y + (i - 1) * 0.27, tb, 0.25, color=m, label=_ten(ten),
                xerr=[tb - g.min(1), g.max(1) - tb], error_kw=dict(ecolor=CHU, lw=0.8, capsize=2))
    ax.axvline(0, c=CHU, lw=0.8)
    ax.set_yticks(y, su)
    ax.invert_yaxis()
    ax.set(xlabel="Chênh lệch chi phí mỗi ngày trong sự cố (%), âm là IPPO rẻ hơn")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower left", frameon=False)
    luu(fig, "chi_phi_khi_su_co.png")


if __name__ == "__main__":
    duong_cong_hoc()
    danh_doi()
    theo_giai_doan()
    hanh_vi()
    su_co()
    print("Da ve hinh vao", MEDIA)

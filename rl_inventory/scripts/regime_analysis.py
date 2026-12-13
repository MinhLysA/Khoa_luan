"""
scripts/regime_analysis.py
==========================
THUC NGHIEM B - hieu nang theo GIAI DOAN NHU CAU (khong huan luyen lai, chi
danh gia checkpoint da co tren mien TEST).

Thuc nghiem A (evaluate.py, compare_same_service.py) tinh trung binh ca 365 ngay. O
day ta tach ra theo tung loai ngay de tra loi: IPPO co loi the o giai doan
nhu cau bien dong khong, va chinh sach co dien co tot hon khi nhu cau on dinh
khong?

B1 - Giai doan tu nhien trong du lieu M5 (moi ngay mien test gan nhan):
     * Do bien dong: dev_t = trung binh qua 10 kho |D_wt / MA28_wt - 1|, voi
       MA28 la trung binh 28 ngay TRUOC do. Chia tam phan vi -> On dinh /
       Trung binh / Bien dong.
     * Lich: ngay co su kien (le, the thao...), ngay SNAP, cuoi tuan, mua le
       cuoi nam (thang 11-12).
B2 - Soc cau nhan tao: nhan cau cua mot cua so ngay trong mien test voi mot
     he so (vd x1,5 tang dot bien, x0,5 sut giam), do fill rate / chi phi
     truoc - trong - sau soc va toc do hoi phuc.
B0 - (--cu_soc_that NGAY SO_NGAY) cu soc THAT co san trong du lieu, khong sua cau: vd dong dat
     Manabi 16/04/2016 tren bo doi chung Favorita.
B3 - Dut gay chuoi cung ung (cau giu nguyen): nha cung cap giao thieu 50% trong
     28 ngay, hoac ngung giao 7 / 14 ngay (hang dang tren duong dung lai).

Cac chinh sach: IPPO, 3 baseline tinh chinh truc tiep, va cac baseline da
chinh o CUNG MUC PHUC VU voi IPPO (tu same_service_main_s42.json) - chi so sanh chi phi
giua cac chinh sach co fill rate tuong duong moi cong bang.

So ngay hoi phuc (B2, them 12/2026, khong doi ket qua cu): xem so_ngay_hoi_phuc(). --quan_sat_sau N keo
dai chuoi theo ngay sau soc (mac dinh 28, cua so "Sau soc" van 28 ngay); --den_het: dich chuyen muc cau tu
--shock_start den het mien test (khong co giai doan sau).

Cach dung:
    python scripts/regime_analysis.py --checkpoint checkpoints/best_model_main_s42.pth
    python scripts/regime_analysis.py --episodes 10 --shock_factors 1.5 0.5
    python scripts/regime_analysis.py --bo_b1 --khong_gian_doan --shock_len 120 --shock_factors 1.5 0.7 \
        --quan_sat_sau 56 --tag dich_chuyen_s42
"""
import argparse
import copy
import json

import numpy as np

from common import ROOT, load_config, load_data, make_env, make_policies
from forecast_demand import du_bao_lai

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

PHAY = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

VOL_GROUPS = ["Ổn định", "Trung bình", "Biến động"]
# B3: ten -> tham so env.gian_doan (tu_ngay = --shock_start)
GIAN_DOAN = {"Giao thiếu 50% (28 ngày)": dict(so_ngay=28, ty_le_giao=0.5),
             "Ngừng giao 7 ngày": dict(so_ngay=7, ngung_giao=True),
             "Ngừng giao 14 ngày": dict(so_ngay=14, ngung_giao=True)}


def run_daily(env, action_fn, seeds):
    """Chay cac episode, cong don theo CHI SO NGAY THAT cua du lieu."""
    T = env.demand_data.shape[0]
    acc = {k: np.zeros(T) for k in ["cost", "demand", "stockout", "visits", "order", "inventory"]}
    for s in seeds:
        obs, _ = env.reset(seed=s)
        while True:
            obs, _, term, trunc, info = env.step(action_fn(obs, env))
            d = info["day_index"]
            acc["cost"][d] += (info["cost_holding"] + info["cost_stockout"]
                               + info["cost_ordering"] + info["cost_overflow"])
            acc["demand"][d] += info["demand"]
            acc["stockout"][d] += info["stockout"]
            acc["order"][d] += info["order_requested"]
            acc["inventory"][d] += info["inventory"]
            acc["visits"][d] += 1
            if term or trunc:
                break
    return acc


def theo_cua_so(env, pols, seeds, s0, L, sau=28, tra_acc=False):
    """Fill / chi phi / ton kho / luong dat moi ngay truoc - trong - sau mot su co [s0, s0 + L), va
    fill, ton kho, luong dat, chi phi tung ngay tu 28 ngay truoc (khong som hon dau mien test) toi `sau`
    ngay sau (cua so "Sau soc" luon 28 ngay; bo neu su co keo den het du lieu). tra_acc: tra them acc."""
    T = env.demand_data.shape[0]
    pre, post = (max(s0 - 28, env.val_day), s0), (s0 + L, min(s0 + L + 28, T))
    het = min(s0 + L + sau, T)
    kq, traj, hv, accs = {}, {}, {}, {}
    for name, fn in pols.items():
        acc = accs[name] = run_daily(env, fn, seeds)
        win = {}
        for lab, (x, y) in [("Trước sốc", pre), ("Trong sốc", (s0, s0 + L)), ("Sau sốc", post)]:
            if y <= x:
                continue
            m = np.zeros(T, bool)
            m[x:y] = True
            win[lab] = summarize(acc, m)
        kq[name] = win
        with np.errstate(invalid="ignore", divide="ignore"):
            daily = 1 - acc["stockout"][pre[0]:het] / acc["demand"][pre[0]:het]
        traj[name] = daily.tolist()
        n = np.maximum(acc["visits"][pre[0]:het], 1)
        hv[name] = {"ton_kho": (acc["inventory"][pre[0]:het] / n).tolist(),
                    "dat_hang": (acc["order"][pre[0]:het] / n).tolist(),
                    "chi_phi": (acc["cost"][pre[0]:het] / n).tolist()}
        print(f"  {name:<26s}" + "  ".join(f"{k}: {v['fill_rate']:.1%}" for k, v in win.items()))
    return (kq, traj, hv, accs) if tra_acc else (kq, traj, hv)


def so_ngay_hoi_phuc(fill, chi_phi, x0, s0, L, fill_truoc, chi_phi_truoc, nguong_fill=0.01, nguong_cp=0.05, k=7):
    """Toc do hoi phuc sau mot cu soc [s0, s0 + L) tu chuoi theo ngay bat dau o ngay x0.

    - so_ngay_hoi_phuc_fill: so ngay k >= 0 nho nhat sau khi soc ket thuc sao cho fill rate trung binh
      truot 7 ngay [s0+L+k, s0+L+k+7) KHONG thap hon muc truoc soc qua 1 diem phan tram (muc truoc soc
      = fill gop 28 ngay truoc soc). Trung binh chi dung ngay SAU soc (khong lan ngay dang soc).
    - so_ngay_hoi_phuc_chi_phi: tuong tu, chi phi moi ngay trung binh truot 7 ngay nam trong +-5% muc
      truoc soc (chi phi trung binh moi ngay 28 ngay truoc soc).
    Khong dat trong cua so quan sat -> "không hồi phục" (kem so ngay da quan sat)."""
    fill, chi_phi = np.asarray(fill, float), np.asarray(chi_phi, float)
    sau = np.arange(s0 + L - x0, len(fill))
    n = len(sau) - k + 1
    out = {"dinh_nghia": "k nho nhat sau khi soc ket thuc de trung binh truot 7 ngay sau soc dat: fill >= "
                         "fill_truoc - 1 diem %; chi phi trong +-5% chi_phi_truoc",
           "so_ngay_quan_sat_sau_soc": int(len(sau)), "fill_truoc": float(fill_truoc),
           "chi_phi_truoc": float(chi_phi_truoc)}
    if n <= 0:
        out.update(so_ngay_hoi_phuc_fill="không quan sát được", so_ngay_hoi_phuc_chi_phi="không quan sát được")
        return out
    ma_f = np.array([np.nanmean(fill[sau[i:i + k]]) for i in range(n)])
    ma_c = np.array([np.mean(chi_phi[sau[i:i + k]]) for i in range(n)])
    ok_f = np.flatnonzero(ma_f >= fill_truoc - nguong_fill)
    ok_c = np.flatnonzero(np.abs(ma_c / chi_phi_truoc - 1) <= nguong_cp)
    out["so_ngay_hoi_phuc_fill"] = int(ok_f[0]) if len(ok_f) else "không hồi phục"
    out["so_ngay_hoi_phuc_chi_phi"] = int(ok_c[0]) if len(ok_c) else "không hồi phục"
    out["fill_ma7_tuan_dau_sau_soc"] = float(ma_f[0])
    out["chi_phi_ma7_tuan_dau_sau_soc"] = float(ma_c[0])
    return out


def summarize(acc, mask):
    m = mask & (acc["visits"] > 0)
    dem = acc["demand"][m].sum()
    return {"n_days": int(m.sum()),
            "fill_rate": float(1 - acc["stockout"][m].sum() / max(dem, 1e-9)),
            "cost_per_day": float(acc["cost"][m].sum() / max(acc["visits"][m].sum(), 1)),
            "ton_kho_ngay": float(acc["inventory"][m].sum() / max(acc["visits"][m].sum(), 1)),
            "dat_hang_ngay": float(acc["order"][m].sum() / max(acc["visits"][m].sum(), 1))}


def block_bootstrap_gap(acc_a, acc_b, mask, n_boot=2000, block=7, seed=0):
    """Khoang tin cay 95% cho chenh lech chi phi (A/B - 1) tren cac ngay thuoc
    mask, lay mau lai theo KHOI 7 ngay lien tiep (giu tu tuong quan giua cac
    ngay gan nhau - cac ngay khong doc lap nen khong dung bootstrap tung ngay)."""
    days = np.flatnonzero(mask & (acc_a["visits"] > 0) & (acc_b["visits"] > 0))
    if len(days) == 0:
        return None
    # Tong chi phi (khong chia so lan ghe tung ngay) -> uoc luong diem trung
    # voi cot "Chenh" trong bang (hai chinh sach dung cung seed nen so lan ghe
    # moi ngay bang nhau, ty so tong chi phi = ty so chi phi trung binh/ngay).
    ca = acc_a["cost"][days]
    cb = acc_b["cost"][days]
    blocks = days // block
    uniq = np.unique(blocks)
    idx = [np.flatnonzero(blocks == u) for u in uniq]
    rng = np.random.default_rng(seed)
    gaps = np.empty(n_boot)
    for k in range(n_boot):
        pick = np.concatenate([idx[j] for j in rng.integers(len(idx), size=len(idx))])
        gaps[k] = ca[pick].sum() / cb[pick].sum() - 1
    lo, hi = np.quantile(gaps, [0.025, 0.975])
    return {"gap_percent": float(100 * (ca.sum() / cb.sum() - 1)),
            "ci95_low": float(100 * lo), "ci95_high": float(100 * hi),
            "n_blocks": int(len(uniq)), "significant": bool(lo > 0 or hi < 0)}


def label_days(demand, cal, lo, hi, ngay_0="2011-01-29", ten_snap="Ngày SNAP"):
    """Nhan cho moi ngay trong [lo, hi). ngay_0: ngay dau du lieu (M5: thu Bay). Tra ve dict
    ten nhom -> mask (T,)."""
    T = demand.shape[0]
    wh = demand.sum(axis=2)                                  # (T, n_kho)
    cs = np.cumsum(np.vstack([np.zeros((1, wh.shape[1])), wh]), axis=0)
    ma = (cs[28:-1] - cs[:-29]) / 28.0                       # trung binh 28 ngay truoc t
    dev = np.full(T, np.nan)
    dev[28:] = np.abs(wh[28:] / np.maximum(ma, 1e-9) - 1.0).mean(axis=1)

    in_test = np.zeros(T, bool)
    in_test[lo:hi] = True
    q1, q2 = np.nanquantile(dev[in_test], [1 / 3, 2 / 3])
    groups = {
        "Ổn định": in_test & (dev <= q1),
        "Trung bình": in_test & (dev > q1) & (dev <= q2),
        "Biến động": in_test & (dev > q2),
    }
    if cal is not None:
        thu = (np.datetime64(ngay_0, "D") + np.arange(T)).astype(np.int64) % 7   # 0 = thu Nam (1/1/1970)
        cuoi_tuan = np.isin(thu, [2, 3])                                          # thu Bay, Chu nhat
        month = cal[:, 8:20].argmax(axis=1) + 1
        groups.update({
            "Ngày có sự kiện": in_test & (cal[:, 4:8].sum(axis=1) > 0),
            ten_snap: in_test & (cal[:, 0:3].sum(axis=1) > 0),
            "Cuối tuần": in_test & cuoi_tuan,
            "Mùa lễ (T11-T12)": in_test & np.isin(month, [11, 12]),
            "Ngày thường": in_test & (cal[:, 4:8].sum(axis=1) == 0)
                           & (cal[:, 0:3].sum(axis=1) == 0) & ~cuoi_tuan,
        })
    return groups, dev, (float(q1), float(q2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/best_model_main_s42.pth")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--shock_factors", type=float, nargs="*", default=[1.5, 0.5, 2.0, 3.0, 4.0])
    ap.add_argument("--shock_start", type=int, default=1650,
                    help="Ngay bat dau soc (phai nam trong moi episode test)")
    ap.add_argument("--shock_len", type=int, default=28)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n_boot", type=int, default=2000,
                    help="So lan bootstrap theo khoi tuan cho khoang tin cay")
    ap.add_argument("--bo_b1", action="store_true",
                    help="Bo B1 (giai doan tu nhien), chi chay soc cau va dut gay (hat giong phu)")
    ap.add_argument("--khong_gian_doan", action="store_true", help="Bo B3 (dut gay chuoi cung ung)")
    ap.add_argument("--cu_soc_that", type=int, nargs=2, metavar=("NGAY", "SO_NGAY"),
                    help="B0: cua so cu soc that trong du lieu (khong sua cau)")
    ap.add_argument("--iso_tag", default="main_s42",
                    help="Baseline cung muc phuc vu lay tu same_service_<iso_tag>.json")
    ap.add_argument("--quan_sat_sau", type=int, default=28,
                    help="B2: so ngay sau soc ghi chuoi theo ngay va tinh so ngay hoi phuc")
    ap.add_argument("--den_het", action="store_true",
                    help="B2: dich chuyen muc cau tu --shock_start den het mien test (bo qua --shock_len)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    data = load_data(cfg)
    base_seed = cfg["eval"].get("seed", 1000)
    seeds = [base_seed + i for i in range(a.episodes)]
    suffix = f"_{a.tag}" if a.tag else ""
    out_dir = ROOT / cfg["paths"]["results_dir"]

    env = make_env(cfg, data)
    policies = make_policies(cfg, env, a.checkpoint, iso_tag=a.iso_tag)
    T = env.demand_data.shape[0]
    meta = json.loads((ROOT / cfg["paths"]["data_dir"] / "env_config.json").read_text(encoding="utf-8"))
    groups, dev, (q1, q2) = label_days(
        env.demand_data, data["calendar_features"], env.val_day, T, meta.get("start_date", "2011-01-29"),
        "Ngày lĩnh lương" if meta.get("mode") == "favorita" else "Ngày SNAP")
    if a.den_het:
        a.shock_len = T - a.shock_start
    if not env.val_day + 28 <= a.shock_start <= T - a.shock_len - (0 if a.den_het else 28):
        raise SystemExit(f"--shock_start {a.shock_start}: cua so soc +-28 ngay phai nam trong "
                         f"mien test [{env.val_day}, {T})")

    # --------------------- B0: cu soc that trong du lieu --------------------
    b0 = None
    if a.cu_soc_that:
        n0, l0 = a.cu_soc_that
        print(f"B0 | cu soc that tai ngay [{n0}, {n0 + l0})")
        kq, tr, hv = theo_cua_so(env, policies, seeds, n0, l0)
        b0 = {"start": n0, "len": l0, "results": kq, "daily_fill_from_day": max(n0 - 28, env.val_day),
              "daily_fill": tr, "daily_hanh_vi": hv}
        _plot_soc_that(b0, out_dir / f"soc_that{suffix}.png")

    # ------------------------- B1: giai doan tu nhien -----------------------
    print(f"B1 | {a.episodes} episode | nguong bien dong: q1={q1:.3f}, q2={q2:.3f}")
    b1, accs = {}, {}
    for name, fn in ({} if a.bo_b1 else policies).items():
        acc = accs[name] = run_daily(env, fn, seeds)
        b1[name] = {g: summarize(acc, m) for g, m in groups.items()}
        b1[name]["Toàn miền test"] = summarize(acc, np.ones(T, bool))
        print(f"  {name:<26s}" + "  ".join(
            f"{g}: {b1[name][g]['fill_rate']:.1%}/{b1[name][g]['cost_per_day']:,.0f}"
            for g in VOL_GROUPS))

    # IPPO so voi baseline cung muc phuc vu: chenh lech chi phi theo nhom
    gaps = {}
    for ref in [p for p in policies if p != "IPPO" and b1]:
        gaps[ref] = {g: 100 * (b1["IPPO"][g]["cost_per_day"] / b1[ref][g]["cost_per_day"] - 1)
                     for g in b1["IPPO"]}

    # Khoang tin cay 95% (bootstrap khoi tuan) cho chenh lech chi phi IPPO
    ci = {ref: {g: block_bootstrap_gap(accs["IPPO"], accs[ref], m, a.n_boot)
                for g, m in groups.items()}
          for ref in policies if ref != "IPPO" and b1}
    for ref, per_g in ci.items():
        print(f"  CI95 IPPO vs {ref}: " + "  ".join(
            f"{g}: [{v['ci95_low']:+.1f}, {v['ci95_high']:+.1f}]"
            for g, v in per_g.items() if v and g in VOL_GROUPS))

    # ------------------------- B2: soc cau nhan tao -------------------------
    s0, L = a.shock_start, a.shock_len
    pre = (s0 - 28, s0)
    b2, traj, hoi_phuc, ci_b2, cp_ngay = {}, {}, {}, {}, {}
    for f in a.shock_factors:
        dem = data["demand_data"].astype(np.float32).copy()
        dem[s0:s0 + L] *= f
        F = du_bao_lai(cfg, data, dem)
        env_s = make_env(cfg, data, demand_override=dem, forecast=F)
        pols = make_policies(cfg, env_s, a.checkpoint, du_bao=F or False, iso_tag=a.iso_tag)
        print(f"B2 | soc x{f} tai ngay [{s0}, {s0 + L})")
        kq, traj[str(f)], hv, accs = theo_cua_so(env_s, pols, seeds, s0, L, a.quan_sat_sau, tra_acc=True)
        b2[str(f)] = kq
        cp_ngay[str(f)] = {n: v["chi_phi"] for n, v in hv.items()}
        hoi_phuc[str(f)] = {n: so_ngay_hoi_phuc(traj[str(f)][n], cp_ngay[str(f)][n], pre[0], s0, L,
                                                kq[n]["Trước sốc"]["fill_rate"], kq[n]["Trước sốc"]["cost_per_day"])
                            for n in pols}
        cua_so = {"Trong sốc": (s0, s0 + L), "Sau sốc": (s0 + L, min(s0 + L + 28, T))}
        ci_b2[str(f)] = {}
        for ref in [p for p in pols if p != "IPPO"]:
            ci_b2[str(f)][ref] = {}
            for lab, (x, y) in cua_so.items():
                m = np.zeros(T, bool)
                m[x:y] = True
                ci_b2[str(f)][ref][lab] = block_bootstrap_gap(accs["IPPO"], accs[ref], m, a.n_boot) if y > x else None

    # ------------------- B3: dut gay chuoi cung ung -------------------------
    b3, traj3 = {}, {}
    for ten, gd in ({} if a.khong_gian_doan else GIAN_DOAN).items():
        cfg_g = copy.deepcopy(cfg)
        cfg_g["env"]["gian_doan"] = {"tu_ngay": s0, **gd}
        env_g = make_env(cfg_g, data)
        pols = make_policies(cfg_g, env_g, a.checkpoint, iso_tag=a.iso_tag)
        print(f"B3 | {ten} tu ngay {s0}")
        kq, tr, _ = theo_cua_so(env_g, pols, seeds, s0, gd["so_ngay"])
        b3[ten] = {"so_ngay": gd["so_ngay"], "results": kq}
        traj3[ten] = tr

    out = {"checkpoint": a.checkpoint, "episodes": a.episodes,
           "volatility_thresholds": {"q1": q1, "q2": q2},
           "n_days_per_group": {g: int(m.sum()) for g, m in groups.items()},
           "B0_cu_soc_that": b0, "B1_regimes": b1, "B1_cost_gap_IPPO_vs_percent": gaps,
           "B1_cost_gap_ci95_block_bootstrap": ci,
           "B2_shock": {"start": s0, "len": L, "results": b2,
                        "daily_fill_from_day": pre[0], "daily_fill": traj,
                        "quan_sat_sau": a.quan_sat_sau, "den_het": bool(a.den_het),
                        "daily_cost": cp_ngay, "hoi_phuc": hoi_phuc,
                        "cost_gap_ci95_block_bootstrap": ci_b2,
                        "ghi_chu_ci": "bootstrap khoi 7 ngay tren cac ngay cua cua so; cua so 28 ngay chi co "
                                      "4-5 khoi nen khoang tin cay rat tho; khong phan anh bien thien giua seed huan luyen"},
           "B3_gian_doan": {"start": s0, "results": b3, "daily_fill_from_day": pre[0],
                            "daily_fill": traj3}}
    p = out_dir / f"regime_analysis{suffix}.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da luu {p}")

    if b1:
        _plot(b1, gaps, traj, s0, L, pre, out_dir, suffix)


# Hinh dua vao bao cao: chi 5 chinh sach co trong bang (day du so lieu nam o JSON).
# Mau theo thu tu bang mau phan loai da kiem dinh (xanh duong, cam, xanh ngoc, vang, hong).
HINH = {"IPPO": ("IPPO", "#2a78d6"),
        "(s,S)": ("(s,S)", "#eb6834"),
        "Newsvendor": ("Newsvendor", "#1baf7a"),
        "(s,S) (cùng mức PV)": ("(s,S) cùng mức phục vụ", "#eda100"),
        "Newsvendor (cùng mức PV)": ("Newsvendor cùng mức phục vụ", "#e87ba4")}


def _plot(b1, gaps, traj, s0, L, pre, out_dir, suffix):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    names = [n for n in HINH if n in b1]
    cats = VOL_GROUPS + [g for g in b1["IPPO"] if g not in VOL_GROUPS
                         and g != "Toàn miền test"]
    nhan_cat = [c.replace("Mùa lễ (T11-T12)", "Mùa lễ") for c in cats]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    w = 0.8 / len(names)
    x = np.arange(len(cats))
    for i, n in enumerate(names):
        axes[0].bar(x + i * w, [b1[n][c]["fill_rate"] * 100 for c in cats], w * 0.9,
                    label=HINH[n][0], color=HINH[n][1])
    axes[0].set_xticks(x + 0.4 - w / 2)
    axes[0].set_xticklabels(nhan_cat, rotation=25, ha="right")
    axes[0].set_ylim(75, 96)
    axes[0].set_ylabel("Tỷ lệ đáp ứng (%)")
    axes[0].set_title("(a) Tỷ lệ đáp ứng theo giai đoạn")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2, loc="upper right")

    refs = [r for r in ("(s,S) (cùng mức PV)", "Newsvendor (cùng mức PV)") if r in gaps]
    w2 = 0.8 / max(len(refs), 1)
    for i, r in enumerate(refs):
        axes[1].bar(x + i * w2, [gaps[r][c] for c in cats], w2 * 0.9,
                    label=f"So với {HINH[r][0]}", color=HINH[r][1])
    axes[1].axhline(0, c="#52514e", lw=0.8)
    axes[1].set_xticks(x + 0.4 - w2 / 2)
    axes[1].set_xticklabels(nhan_cat, rotation=25, ha="right")
    axes[1].set_ylabel("Chênh lệch chi phí mỗi ngày (%)\n(âm là IPPO rẻ hơn)")
    axes[1].set_title("(b) Chênh lệch chi phí của IPPO ở cùng mức phục vụ")
    axes[1].grid(axis="y", alpha=0.3)
    thap = min(min(gaps[r][c] for c in cats) for r in refs) if refs else -1
    axes[1].set_ylim(thap * 1.35, 0.5)                  # chua cho cho chu giai duoi cac cot
    axes[1].legend(fontsize=8, loc="lower right")
    for a in fig.axes:                                   # dau thap phan kieu Viet
        a.yaxis.set_major_formatter(PHAY)
    plt.tight_layout()
    plt.savefig(out_dir / f"regime_analysis{suffix}.png", dpi=200)
    plt.close()

    traj = {f: tr for f, tr in traj.items() if f in ("1.5", "0.5")}
    if not traj:
        return
    fig, axes = plt.subplots(1, len(traj), figsize=(7 * len(traj), 4.2), squeeze=False)
    tieu_de = {"1.5": "(a) Nhu cầu tăng 50%", "0.5": "(b) Nhu cầu giảm 50%"}
    for ax, (f, tr) in zip(axes[0], traj.items()):
        for n in [n for n in HINH if n in tr]:
            v = np.asarray(tr[n], float)
            k = 7
            sm = np.convolve(np.nan_to_num(v, nan=1.0), np.ones(k) / k, mode="valid")
            ax.plot(np.arange(len(sm)) + pre[0] + k - 1, sm * 100, label=HINH[n][0],
                    color=HINH[n][1], lw=2.4 if n == "IPPO" else 1.4)
        ax.axvspan(s0, s0 + L, color="#e34948", alpha=0.08, label="28 ngày bị sốc")
        ax.set_title(tieu_de.get(f, f"Nhu cầu nhân {f}"))
        ax.set_xlabel("Ngày trong dữ liệu M5")
        ax.set_ylabel("Tỷ lệ đáp ứng, trung bình trượt 7 ngày (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    for a in fig.axes:
        a.yaxis.set_major_formatter(PHAY)
    plt.tight_layout()
    plt.savefig(out_dir / f"shock_test{suffix}.png", dpi=200)
    plt.close()


def _plot_soc_that(b0, path):
    """Cu soc that (B0): fill, ton kho, luong dat moi ngay cua IPPO va cac doi chung chinh."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    mau = {"IPPO": ("IPPO", "#2a78d6"), "Newsvendor dự báo": ("Newsvendor dự báo", "#eb6834"),
           "Newsvendor dự báo biết sức chứa": ("NV dự báo biết sức chứa", "#1baf7a"),
           "(s,S) biết sức chứa": ("(s,S) biết sức chứa", "#eda100"), "(s,S)": ("(s,S)", "#e87ba4")}
    names = [n for n in mau if n in b0["daily_fill"]]
    x0, s0, L = b0["daily_fill_from_day"], b0["start"], b0["len"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.4))
    for ax, (ten, lay) in zip(axes, [("Tỷ lệ đáp ứng (%)", lambda n: np.asarray(b0["daily_fill"][n], float) * 100),
                                     ("Tồn kho cuối ngày (đơn vị)", lambda n: np.asarray(b0["daily_hanh_vi"][n]["ton_kho"])),
                                     ("Lượng đặt mỗi ngày (đơn vị)", lambda n: np.asarray(b0["daily_hanh_vi"][n]["dat_hang"]))]):
        for n in names:
            v = lay(n)
            ax.plot(np.arange(len(v)) + x0, v, label=mau[n][0], color=mau[n][1], lw=2.4 if n == "IPPO" else 1.3)
        ax.axvspan(s0, s0 + L, color="#e34948", alpha=0.08, label=f"{L} ngày sau sự cố")
        ax.set_ylabel(ten)
        ax.set_xlabel("Ngày trong dữ liệu")
        ax.grid(alpha=0.3)
        ax.yaxis.set_major_formatter(PHAY)
    axes[0].legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


if __name__ == "__main__":
    main()

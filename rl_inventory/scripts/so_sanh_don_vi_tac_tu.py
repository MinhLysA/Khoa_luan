"""
scripts/so_sanh_don_vi_tac_tu.py
================================
Thi nghiem tham do (Phan 3): tac tu theo cap (abl_ref, 300 tac tu) so voi tac tu theo phong ban
(abl_dept, 70) va nganh hang (abl_cat, 30). 1 seed (42), 1.000 tap, cung giao thuc danh gia.

Dau vao (sinh truoc bang evaluate.py / analyze_scale_groups.py / scalability_benchmark.py):
  results/summary_<tag>.json, results/scale_group_v2_<tag>.json, checkpoints/train_state_<tag>.json,
  results/train_log_<tag>.csv, results/scalability.json (tai nguyen mot vong huan luyen theo agent_unit).
Quy tac doc: chenh lech chi phi duoi 1,6% -> "chua ket luan" (1 seed, 1.000 tap).

Ket qua: results/agent_unit_compare.json, results/agent_unit_compare.csv, results/agent_unit_tradeoff.png

Cach dung:
    python scripts/so_sanh_don_vi_tac_tu.py
"""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BIEN_THE = [("abl_ref", "pair", "Cặp kho - mặt hàng"), ("abl_dept", "department", "Kho - phòng ban"),
            ("abl_cat", "category", "Kho - ngành hàng")]
NHAN_NGAN = {"pair": "cặp", "department": "phòng ban", "category": "ngành hàng"}
NGUONG = 1.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=[t for t, _, _ in BIEN_THE])
    a = ap.parse_args()
    R, C = ROOT / "results", ROOT / "checkpoints"
    scal = json.loads((R / "scalability.json").read_text(encoding="utf-8")) if (R / "scalability.json").exists() else None

    out, thieu = {}, []
    for tag, unit, nhan in BIEN_THE:
        if tag not in a.tags:
            continue
        p = R / f"summary_{tag}.json"
        if not p.exists():
            thieu.append(str(p.relative_to(ROOT)))
            continue
        sm = {r["policy"]: r for r in json.loads(p.read_text(encoding="utf-8"))["summary"]}
        ip = sm["IPPO"]
        ep = pd.read_csv(R / f"all_episodes_{tag}.csv")
        ep = ep[ep.policy == "IPPO"].sort_values("episode")
        st = json.loads((C / f"train_state_{tag}.json").read_text(encoding="utf-8"))
        log = pd.read_csv(R / f"train_log_{tag}.csv")
        d = {"agent_unit": unit, "nhan": nhan, "so_don_vi_ra_quyet_dinh": int(st.get("n_pairs", 0)),
             "tong_chi_phi_test_tb": float(ip["total_cost_mean"]), "tong_chi_phi_test_dl": float(ip["total_cost_std"]),
             "chi_phi_tung_tap": ep.total_cost.tolist(),
             "fill_tb": float(ip["fill_rate_mean"]), "ty_le_cap_duoi_85": float(1 - ip["ty_le_cap_dat_mean"]),
             "thoi_gian_huan_luyen_s": float(st["elapsed_s"]), "so_tap": int(st["episode_count"]),
             "thoi_gian_moi_tap_s": float(st["elapsed_s"]) / max(int(st["episode_count"]), 1),
             "thiet_bi": st.get("device")}
        # thoi gian moi tap bo qua cac tap co danh gia val (moi 25 tap): trung vi hieu elapsed
        dt = np.diff(log.elapsed_s.values)
        d["thoi_gian_moi_tap_trung_vi_s"] = float(np.median(dt)) if len(dt) else None
        sg = R / f"scale_group_v2_{tag}.json"
        if sg.exists():
            d["theo_nhom_quy_mo"] = json.loads(sg.read_text(encoding="utf-8"))["IPPO"]
        if scal:
            ok = [r for r in scal["chi_tiet"] if r.get("trang_thai") == "ok" and r["unit"] == unit
                  and r["n_skus"] == 30]
            for r in ok:
                if r["loai"] == "huan_luyen":
                    d["tai_nguyen_vong_huan_luyen"] = {
                        "n_steps": r["n_steps"], "thoi_gian_vong_s": r["vong_huan_luyen_s"]["trung_vi"],
                        "rss_dinh_gb": r["rss_dinh"] / 2 ** 30, "vram_allocated_dinh_gb": r["vram_allocated_dinh"] / 2 ** 30,
                        "nguon": "results/scalability.json (do rieng mot vong, may khong tai khac)"}
                else:
                    d["so_tham_so"] = r["tham_so"]["tong"]
                    d["suy_luan_gpu_ms"] = r.get("suy_luan_cuda_ms", {}).get("trung_vi")
                    d["env_step_ms"] = r["env_step_ms"]["trung_vi"]
        out[tag] = d

    if "abl_ref" in out:
        ref = out["abl_ref"]
        for tag, d in out.items():
            g = 100 * (d["tong_chi_phi_test_tb"] / ref["tong_chi_phi_test_tb"] - 1)
            d["chenh_chi_phi_vs_abl_ref_pct"] = g
            if tag != "abl_ref":
                # cung hat giong danh gia -> ghep cap tung tap
                a_, b_ = np.array(d["chi_phi_tung_tap"]), np.array(ref["chi_phi_tung_tap"])
                n = min(len(a_), len(b_))
                dd = a_[:n] - b_[:n]
                d["so_tap_re_hon_abl_ref"] = int((dd < 0).sum())
                d["doc_ket_qua"] = ("chưa kết luận (|chênh| < 1,6%)" if abs(g) < NGUONG else
                                    ("đắt hơn abl_ref" if g > 0 else "rẻ hơn abl_ref"))
                d["chenh_fill_diem_pct"] = 100 * (d["fill_tb"] - ref["fill_tb"])
    meta = {"lenh": " ".join([Path(sys.executable).name, *sys.argv]), "seed_huan_luyen": 42,
            "thoi_diem": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "commit": subprocess.run(["git", "describe", "--always", "--dirty"], cwd=str(ROOT),
                                     capture_output=True, text=True).stdout.strip(),
            "quy_tac": "1 seed, 1.000 tap: |chenh lech chi phi| < 1,6% -> chua ket luan. Thi nghiem tham do.",
            "thieu": thieu}
    (R / "agent_unit_compare.json").write_text(json.dumps({"meta": meta, "bien_the": out}, indent=2,
                                                          ensure_ascii=False), encoding="utf-8")
    cot = ["tag", "agent_unit", "so_don_vi_ra_quyet_dinh", "tong_chi_phi_test_tb", "chenh_chi_phi_vs_abl_ref_pct",
           "fill_tb", "ty_le_cap_duoi_85", "thoi_gian_huan_luyen_s", "thoi_gian_moi_tap_trung_vi_s", "so_tham_so",
           "doc_ket_qua"]
    nhom = ["Rất thấp (<0,5)", "Thấp (0,5-2)", "Trung bình (2-10)", "Cao (>=10)"]
    with open(R / "agent_unit_compare.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cot + [f"fill {n}" for n in nhom] + [f"chi phi/cap {n}" for n in nhom]
                   + ["rss_dinh_vong_gb", "vram_dinh_vong_gb", "thoi_gian_vong_s"])
        for tag, d in out.items():
            g = d.get("theo_nhom_quy_mo", {})
            tn = d.get("tai_nguyen_vong_huan_luyen", {})
            w.writerow([tag] + [d.get(k, "") for k in cot[1:]] + [g.get(n, {}).get("fill", "") for n in nhom]
                       + [g.get(n, {}).get("cost_per_pair", "") for n in nhom]
                       + [tn.get("rss_dinh_gb", ""), tn.get("vram_allocated_dinh_gb", ""), tn.get("thoi_gian_vong_s", "")])
    if thieu:
        print("THIEU:", thieu)
    ve_hinh(out, R / "agent_unit_tradeoff.png")
    for tag, d in out.items():
        print(f"{tag:<9s} N={d['so_don_vi_ra_quyet_dinh']:<4d} chi phi={d['tong_chi_phi_test_tb']:,.0f} "
              f"({d.get('chenh_chi_phi_vs_abl_ref_pct', 0):+.2f}%) fill={d['fill_tb']:.1%} "
              f"cap<85%={d['ty_le_cap_duoi_85']:.1%} train={d['thoi_gian_huan_luyen_s'] / 60:.1f} phut "
              f"{d.get('doc_ket_qua', '')}")
    print("Da luu results/agent_unit_compare.json, .csv, agent_unit_tradeoff.png")


def ve_hinh(out, path):
    if not out:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    phay = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    cm = 1 / 2.54
    ds = sorted(out.values(), key=lambda d: d["so_don_vi_ra_quyet_dinh"])
    x = np.arange(len(ds))
    nhan = [str(d['so_don_vi_ra_quyet_dinh']) for d in ds]
    fig, axes = plt.subplots(1, 3, figsize=(15.5 * cm, 7.5 * cm))
    hatch = ["//", "..", ""]
    for ax, (ten, f) in zip(axes, [("Chi phí so với theo cặp (%)", lambda d: d.get("chenh_chi_phi_vs_abl_ref_pct", 0)),
                                   ("Mức đáp ứng (%)", lambda d: 100 * d["fill_tb"]),
                                   ("Thời gian huấn luyện (phút)", lambda d: d["thoi_gian_huan_luyen_s"] / 60)]):
        v = [f(d) for d in ds]
        ax.bar(x, v, color="white", edgecolor="#2a2a2a", hatch=None, lw=0.8)
        for i, b in enumerate(ax.patches):
            b.set_hatch(hatch[i % 3])
        ax.set_xticks(x)
        ax.set_xticklabels(nhan, fontsize=9)
        ax.set_ylabel(ten)
        ax.yaxis.set_major_formatter(phay)
        ax.grid(axis="y", alpha=0.3, lw=0.4)
        ax.set_ylim(top=max(v) * 1.12 if max(v) > 0 else 1)
        for i, val in enumerate(v):
            ax.annotate(f"{val:.1f}".replace(".", ","), (i, val), ha="center",
                        va="bottom" if val >= 0 else "top", fontsize=9)
    axes[0].axhline(0, color="#2a2a2a", lw=0.8)
    for s in (-NGUONG, NGUONG):
        axes[0].axhline(s, color="#7f7f7f", lw=0.8, ls=":")
    lo = min(d["fill_tb"] for d in ds) * 100
    axes[1].set_ylim(0, 100)
    fig.text(0.5, 0.01, "Số tác tử: " + "; ".join(f"{d['so_don_vi_ra_quyet_dinh']} = "
                                                  f"{'kho × ' if d['agent_unit'] != 'pair' else ''}{NHAN_NGAN[d['agent_unit']]}"
                                                  for d in ds), ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()

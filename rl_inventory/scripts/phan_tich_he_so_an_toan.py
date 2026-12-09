"""
scripts/phan_tich_he_so_an_toan.py
==================================
T6 - Giai ma he so an toan z ma PS-IPPO ket hop du bao (forecast_safety) da hoc, tren mien test.

1. z thay doi theo trang thai the nao: theo muc day kho, su kien trong 7 ngay toi, do bat dinh
   cua du bao (sigma / du bao), nhom quy mo cau; phan phuong sai z giua cac cap va theo thoi gian.
2. Tach gia tri (cung hat giong danh gia, kiem dinh theo cap):
     Newsvendor du bao            : mot z chung, tinh chinh tren val
     z co dinh theo cap           : moi cap giu z trung binh ma tac tu da chon (khong doi theo ngay)
     PS-IPPO ket hop du bao       : z doi theo trang thai tung ngay
   Chenh lech giua hai dong cuoi = gia tri cua viec dieu chinh theo trang thai.
3. (--cu_soc_that NGAY SO_NGAY) z truoc - trong - sau mot cu soc that trong du lieu (vd dong dat
   Manabi tren Favorita): tac tu co tu nang he so an toan khi cau bat thuong khong.

Cach dung:
    python scripts/phan_tich_he_so_an_toan.py --checkpoint checkpoints/best_model_forecast_safety_s42.pth
"""
import argparse
import json

import numpy as np

from common import ROOT, load_config, load_data, make_env, load_agent
from evaluate import evaluate_policy, paired_test
from baselines.traditional_policies import (ForecastNewsvendor, build_env_state, demand_group_index,
                                            DEMAND_GROUP_NAMES, doc_tham_so)

NGUONG_KHO = [0.5, 0.7, 0.85]
NHAN_KHO = ["< 50%", "50–70%", "70–85%", "≥ 85%"]


def ghi_z(env, agent, seeds):
    """Chay IPPO, ghi z va trang thai cua moi (cap, ngay) -> dict mang phang."""
    z_levels = agent.to_env.z_levels
    cot_kho = env.obs_groups["warehouse"][0]
    cal = env.calendar_features
    co_sk = cal[:, 4:8].sum(axis=1) > 0
    sap_sk = np.array([co_sk[t + 1:t + 8].any() for t in range(len(co_sk))])
    nhom = demand_group_index(env.mean_demand)
    out = {k: [] for k in ("z", "kho", "sap_su_kien", "bat_dinh", "nhom", "cap", "ngay")}
    for s in seeds:
        obs, _ = env.reset(seed=s)
        while True:
            d = env.start_day + env.current_step
            a, _, _ = agent.select_action(obs, deterministic=True)
            f = env.forecast[min(d, len(env.forecast) - 1)].mean(axis=1)
            out["z"].append(z_levels[a])
            out["kho"].append(obs[:, cot_kho])
            out["sap_su_kien"].append(np.full(env.n_pairs, sap_sk[min(d, len(sap_sk) - 1)]))
            out["bat_dinh"].append(env.forecast_sigma[min(d, len(env.forecast) - 1)] / np.maximum(f, 0.1))
            out["nhom"].append(nhom)
            out["cap"].append(np.arange(env.n_pairs))
            out["ngay"].append(np.full(env.n_pairs, d))
            obs, _, te, tr, _ = env.step(agent.env_action(a, env))
            if te or tr:
                break
    return {k: np.concatenate(v) for k, v in out.items()}


def z_theo(z, nhan, ten):
    return {ten[i]: {"z_tb": float(z[nhan == i].mean()), "n": int((nhan == i).sum())}
            for i in range(len(ten)) if (nhan == i).any()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/forecast_safety_factor.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/best_model_forecast_safety_s42.pth")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--ghi_episodes", type=int, default=10, help="So tap ghi z (phan 1)")
    ap.add_argument("--tag", default="forecast_safety_s42")
    ap.add_argument("--cu_soc_that", type=int, nargs=2, metavar=("NGAY", "SO_NGAY"),
                    help="z truoc / trong / sau cu soc that [NGAY, NGAY + SO_NGAY)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    data = load_data(cfg)
    env = make_env(cfg, data)
    agent = load_agent(cfg, env, a.checkpoint)
    base = cfg["eval"].get("seed", 1000)

    # 1. z theo trang thai
    r = ghi_z(env, agent, [base + i for i in range(a.ghi_episodes)])
    z = r["z"]
    tb_cap = np.bincount(r["cap"], z, env.n_pairs) / np.bincount(r["cap"], minlength=env.n_pairs)
    q = np.quantile(r["bat_dinh"], [0.25, 0.5, 0.75])
    phan1 = {
        "z_levels": [float(x) for x in agent.to_env.z_levels],
        "z_tb": float(z.mean()),
        "theo_muc_day_kho": z_theo(z, np.digitize(r["kho"], NGUONG_KHO), NHAN_KHO),
        "theo_su_kien_7_ngay_toi": {"Có sự kiện": float(z[r["sap_su_kien"]].mean()),
                                    "Không": float(z[~r["sap_su_kien"]].mean())},
        "theo_bat_dinh_du_bao": z_theo(z, np.digitize(r["bat_dinh"], q),
                                       ["Q1 (thấp)", "Q2", "Q3", "Q4 (cao)"]),
        "theo_nhom_cau": z_theo(z, r["nhom"], DEMAND_GROUP_NAMES),
        # phuong sai tong = giua cac cap (z TB tung cap) + theo thoi gian trong tung cap
        "ty_le_phuong_sai_giua_cap": float(np.var(tb_cap[r["cap"]]) / max(np.var(z), 1e-12)),
        "ty_le_ngay_z_khac_z_tb_cap": float(np.mean(np.abs(z - tb_cap[r["cap"]]) > 0.1)),
    }
    if a.cu_soc_that:
        n0, l0 = a.cu_soc_that
        cua_so = {"Trước sự cố": (max(n0 - 28, env.val_day), n0), "Trong sự cố": (n0, n0 + l0),
                  "Sau sự cố": (n0 + l0, n0 + l0 + 28)}
        phan1["theo_cu_soc_that"] = {k: float(z[(r["ngay"] >= x) & (r["ngay"] < y)].mean())
                                     for k, (x, y) in cua_so.items()}
    print(f"z TB {phan1['z_tb']:.3f}; phuong sai giua cap {phan1['ty_le_phuong_sai_giua_cap']:.0%}")
    for k in ("theo_muc_day_kho", "theo_su_kien_7_ngay_toi", "theo_bat_dinh_du_bao", "theo_nhom_cau",
              *(["theo_cu_soc_that"] if a.cu_soc_that else [])):
        print(f"  {k}: {phan1[k]}")

    # 2. Tach gia tri: z chung (NV du bao) -> z co dinh theo cap -> z theo trang thai
    seeds = dict(n_episodes=a.episodes, base_seed=base)
    lt = agent.to_env.lead_time
    z_co_dinh = ForecastNewsvendor(env.n_pairs, env.forecast, env.forecast_sigma, lead_time=lt)
    z_co_dinh.z = tb_cap
    nv = doc_tham_so(ROOT / cfg["paths"]["results_dir"]).get("Newsvendor dự báo")
    dong = {"PS-IPPO kết hợp dự báo": evaluate_policy(env, agent, is_ppo=True, name="IPPO+DB", **seeds),
            "z cố định theo cặp": evaluate_policy(env, z_co_dinh, name="z co dinh", **seeds)}
    if nv:
        dong["Newsvendor dự báo"] = evaluate_policy(
            env, ForecastNewsvendor(env.n_pairs, env.forecast, env.forecast_sigma, **nv),
            name="NV du bao", **seeds)
    c = {k: v.sort_values("episode").total_cost.values for k, v in dong.items()}
    phan2 = {k: {"cost": float(v.total_cost.mean()), "fill": float(v.fill_rate.mean()),
                 "ty_le_cap_dat": float(v.ty_le_cap_dat.mean())} for k, v in dong.items()}
    rl = c["PS-IPPO kết hợp dự báo"]
    so_sanh = {"theo_trang_thai_vs_co_dinh_theo_cap": paired_test(rl, c["z cố định theo cặp"])}
    if nv:
        so_sanh["co_dinh_theo_cap_vs_nv_du_bao"] = paired_test(c["z cố định theo cặp"], c["Newsvendor dự báo"])
        so_sanh["theo_trang_thai_vs_nv_du_bao"] = paired_test(rl, c["Newsvendor dự báo"])
    for k, v in so_sanh.items():
        print(f"  {k}: {v['gap_percent']:+.2f}% (p = {v['p_paired']:.1e})")

    p = ROOT / cfg["paths"]["results_dir"] / f"he_so_an_toan_{a.tag}.json"
    p.write_text(json.dumps({"checkpoint": a.checkpoint, "episodes": a.episodes,
                             "ghi_episodes": a.ghi_episodes, "z_theo_trang_thai": phan1,
                             "tach_gia_tri": phan2, "kiem_dinh": so_sanh},
                            indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da luu {p}")


if __name__ == "__main__":
    main()

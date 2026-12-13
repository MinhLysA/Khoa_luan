"""
scripts/evaluate.py
===================
Danh gia va so sanh IPPO voi ba chinh sach co dien (EOQ, (s,S), Newsvendor).

Ghi ra results/ (hau to --tag): summary (bang tong hop + kiem dinh thong ke)
va all_episodes (tung episode).
"""

import sys
import json
import yaml
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.inventory_env import MultiWarehouseInventoryEnv, load_forecast
from env.grouped_env import tao_moi_truong_tac_tu
from build_results import dinh_dang_danh_gia, ghi_ket_qua
from agents.ppo_agent import PPOAgent
from baselines.traditional_policies import (
    EOQPolicy, SsPolicy, NewsvendorPolicy, CapacityAwareSs, ForecastNewsvendor,
    CapacityAwareForecastNewsvendor, NV_DB_K, build_env_state, demand_group_index,
    expand_group_params, doc_tham_so)


def run_episode(env, policy, is_ppo=False, seed=None, deterministic=True,
                start_day=None):
    obs, _ = env.reset(seed=seed, options={"start_day": start_day})
    hold = stock = order = over = svc = 0.0
    demand_tot = stockout_tot = 0.0
    cau_cap = thieu_cap = 0.0
    n_order_events = 0
    inv_trace, don_ngay, cau_ngay = [], [], []

    while True:
        if is_ppo:
            action, _, _ = policy.select_action(obs, deterministic=deterministic)
            action = policy.env_action(action, env)
        else:
            action = policy.get_action(build_env_state(env))

        obs, _, terminated, truncated, info = env.step(action)

        hold  += info["cost_holding"]
        stock += info["cost_stockout"]
        order += info["cost_ordering"]
        over  += info["cost_overflow"]
        svc   += info["cost_service_penalty"]

        demand_tot     += info["demand"]
        stockout_tot   += info["stockout"]
        cau_cap = cau_cap + info["demand_pairs"]
        thieu_cap = thieu_cap + info["stockout_pairs"]
        n_order_events += info["n_orders"]
        inv_trace.append(info["inventory"])
        don_ngay.append(info["order_requested"])
        cau_ngay.append(info["demand"])

        if terminated or truncated:
            break

    fill_rate = (demand_tot - stockout_tot) / max(demand_tot, 1e-6)
    # Muc phuc vu theo tung cap (bo cap khong co cau trong tap)
    co_cau = cau_cap > 0
    fill_cap = 1.0 - thieu_cap[co_cau] / cau_cap[co_cau]
    res = {
        "total_cost":    hold + stock + order + over,
        "holding_cost":  hold, "stockout_cost": stock,
        "ordering_cost": order, "overflow_cost": over,
        "service_penalty_shaping": svc,
        "fill_rate": fill_rate, "stockout_units": stockout_tot,
        "ty_le_cap_dat": float(np.mean(fill_cap >= env.muc_dv)),
        "fill_cap_p10": float(np.quantile(fill_cap, 0.10)),
        "demand_units": demand_tot, "n_order_events": n_order_events,
        "avg_inventory": float(np.mean(inv_trace)),
        "inventory_std": float(np.std(inv_trace)),
        # Hieu ung roi da: phuong sai luong dat (truoc khi bi cat) so voi phuong sai nhu cau
        "bullwhip": float(np.var(don_ngay) / max(np.var(cau_ngay), 1e-6)),
    }
    return res


def paired_test(a, b):
    """So sanh theo cap hai day chi phi cung hat giong: hieu trung binh, khoang
    tin cay 95% (phan phoi t), kiem dinh t theo cap, Wilcoxon, hieu ung d_z."""
    n = min(len(a), len(b))
    a, b = np.asarray(a[:n], float), np.asarray(b[:n], float)
    d = a - b
    se = d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    try:
        p_w = float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        p_w = float("nan")
    return {"n": int(n), "gap_percent": float(100 * (a.mean() / b.mean() - 1)),
            "mean_diff": float(d.mean()), "ci95_low": float(d.mean() - h),
            "ci95_high": float(d.mean() + h),
            "p_paired": float(stats.ttest_rel(a, b).pvalue), "p_wilcoxon": p_w,
            "d_z": float(d.mean() / (d.std(ddof=1) + 1e-9)),
            "n_ippo_cheaper": int((d < 0).sum())}


def evaluate_policy(env, policy, n_episodes, is_ppo=False, name="", base_seed=1000,
                    start_days=None):
    rows = []
    for i in range(n_episodes):
        r = run_episode(env, policy, is_ppo=is_ppo, seed=base_seed + i,
                        start_day=None if start_days is None else start_days[i])
        r["episode"] = i
        r["policy"] = name
        rows.append(r)
    df = pd.DataFrame(rows)
    print(f"  {name:<12s} cost={df.total_cost.mean():>13,.0f} "
          f"(+/-{df.total_cost.std():>11,.0f})  fill={df.fill_rate.mean():6.1%}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model_main_s42.pth")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--mode", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--tag", type=str, default="",
                        help="Hau to ten file ket qua, vd --tag seed1 -> summary_seed1.json")
    # Ngay bat dau co dinh, trai deu tren mien test, chung cho moi chinh sach.
    parser.add_argument("--fixed_windows", action="store_true")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env_cfg, paths = cfg["env"], cfg["paths"]
    n_episodes = args.episodes or cfg["eval"]["n_episodes"]
    base_seed = cfg["eval"].get("seed", 1000)
    suffix = f"_{args.tag}" if args.tag else ""

    results_dir = ROOT / paths["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    demand_data = calendar_features = price_per_pair = price_series = None
    p = ROOT / paths["data_dir"] / "demand_data.npy"
    if p.exists():
        demand_data = np.load(str(p))
    p = ROOT / paths["data_dir"] / "calendar_features.npy"
    if p.exists():
        calendar_features = np.load(str(p))
        if calendar_features.size == 0:
            calendar_features = None
    p = ROOT / paths["data_dir"] / "price_per_pair.npy"
    if p.exists():
        price_per_pair = np.load(str(p))
    p = ROOT / paths["data_dir"] / "price_series.npy"
    if p.exists():
        price_series = np.load(str(p))

    env = MultiWarehouseInventoryEnv(config=env_cfg, demand_data=demand_data,
                                     calendar_features=calendar_features,
                                     price_per_pair=price_per_pair,
                                     price_series=price_series,
                                     mode=args.mode)

    print("=" * 70)
    print(f"DANH GIA | mode={args.mode} | {n_episodes} episodes | n_pairs={env.n_pairs}")
    print(f"Suc chua tung kho: {np.round(env.suc_chua_kho).astype(int).tolist()}")
    print("=" * 70)

    params_path = results_dir / "baseline_params.json"
    tuned = {}
    if params_path.exists():
        tuned = doc_tham_so(results_dir)
        print(f"Da nap tham so baseline da tinh chinh tu {results_dir.name}/baseline_params*.json")
    else:
        # Dung han: baseline tham so mac dinh khong dat fill 85% -> bang so sanh
        # sai ma khong ai de y (da xay ra o lan chay thu 29/09).
        sys.exit(f"LOI: chua co {params_path} -> chay scripts/tune_baselines.py "
                 "--tune_mode val --per_group truoc khi danh gia.")

    all_dfs = []
    start_days = None
    if args.fixed_windows and env.demand_data is not None:
        lo, hi = {"test": (env.val_day, env.demand_data.shape[0]),
                  "val": (env.split_day, env.val_day)}.get(args.mode, (0, env.split_day))
        hi -= env.episode_length
        start_days = np.linspace(lo, max(hi, lo), n_episodes).round().astype(int).tolist()
        print(f"Cua so co dinh: ngay bat dau {start_days[0]}..{start_days[-1]}")

    ckpt = ROOT / args.checkpoint
    # IPPO chay tren moi truong theo don vi tac tu (agent_unit pair: chinh env); baseline van theo cap
    env_ippo = tao_moi_truong_tac_tu(env, env_cfg, ROOT / paths["data_dir"])
    if ckpt.exists():
        agent = PPOAgent(obs_per_pair=env_ippo.obs_per_pair, n_pairs=env_ippo.n_pairs,
                         n_action_levels=env_ippo.n_action_levels, config=cfg.get("ppo", {}))
        try:
            agent.load(str(ckpt), env=env)
            agent.network.eval()
            all_dfs.append(evaluate_policy(env_ippo, agent, n_episodes, is_ppo=True,
                                           name="IPPO", base_seed=base_seed,
                                           start_days=start_days))
        except (RuntimeError, KeyError) as e:
            print(f"  [IPPO] khong nap duoc checkpoint: {e}")
    else:
        print(f"  [IPPO] khong tim thay {ckpt}")

    specs = [
        ("EOQ", EOQPolicy, dict(ordering_cost=env.cp_dh, holding_cost=env.cp_lk,
                                lead_time=env.tg_giao_tb, q_factor=1.0)),
        ("(s,S)", SsPolicy, dict(service_level=0.90, lead_time=env.tg_giao_tb,
                                 q_factor=1.0, ordering_cost=env.cp_dh,
                                 holding_cost=env.cp_lk)),
        ("Newsvendor", NewsvendorPolicy, dict(holding_cost=env.cp_lk,
                                              stockout_cost=env.cp_th,
                                              lead_time=env.tg_giao_tb)),
    ]
    # Hai baseline nay chi danh gia khi da tinh chinh
    if "(s,S) biết sức chứa" in tuned:
        specs.append(("(s,S) biết sức chứa", CapacityAwareSs,
                      dict(lead_time=env.tg_giao_tb, ordering_cost=env.cp_dh,
                           holding_cost=env.cp_lk)))
    if "Newsvendor dự báo" in tuned:
        F, sigma = load_forecast(results_dir)
        if F.shape[1] == env.n_pairs:           # hold-out 6 SKU: du bao da hoc ca SKU chua gap
            specs.append(("Newsvendor dự báo", ForecastNewsvendor, dict(forecast=F, sigma=sigma)))
            if NV_DB_K in tuned:
                specs.append((NV_DB_K, CapacityAwareForecastNewsvendor, dict(forecast=F, sigma=sigma)))
    for name, cls, kw in specs:
        kw.update(tuned.get(name, {}))
        pol = cls(n_pairs=env.n_pairs, **kw)
        all_dfs.append(evaluate_policy(env, pol, n_episodes, name=name,
                                       base_seed=base_seed, start_days=start_days))

    # Baseline tinh chinh theo nhom quy mo cau (tune_baselines.py --per_group).
    group_path = results_dir / "baseline_params_group.json"
    if group_path.exists():
        by_name = json.loads(group_path.read_text(encoding="utf-8"))["params"]
        gi = demand_group_index(env.mean_demand)
        for name, cls, kw in specs:
            if name in by_name:
                pol = cls(n_pairs=env.n_pairs, **{**kw, **expand_group_params(by_name[name], gi)})
                all_dfs.append(evaluate_policy(env, pol, n_episodes, name=f"{name} theo nhóm",
                                               base_seed=base_seed, start_days=start_days))

    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(results_dir / f"all_episodes{suffix}.csv", index=False)

    metrics = ["total_cost", "holding_cost", "stockout_cost", "ordering_cost",
               "overflow_cost", "fill_rate", "avg_inventory", "n_order_events",
               "inventory_std", "service_penalty_shaping", "bullwhip",
               "ty_le_cap_dat", "fill_cap_p10"]
    summary = df_all.groupby("policy")[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()

    stat_out = {}
    if "IPPO" in df_all.policy.values:
        ppo_cost = df_all[df_all.policy == "IPPO"].sort_values("episode").total_cost.values
        others = summary[summary.policy != "IPPO"]
        best_name = others.loc[others.total_cost_mean.idxmin(), "policy"]

        # IPPO va baseline dung cung hat giong -> kiem dinh theo cap tren hieu so chi phi.
        per = {name: paired_test(ppo_cost, df_all[df_all.policy == name]
                                 .sort_values("episode").total_cost.values)
               for name in others.policy}
        stat_out = {"best_baseline": best_name, **per[best_name],
                    "per_baseline": per, "fixed_windows": bool(args.fixed_windows),
                    "n_episodes": int(n_episodes), "mode": args.mode}

    json.dump({"summary": summary.to_dict(orient="records"),
               "stat": stat_out,
               "capacity_per_warehouse": [float(x) for x in env.suc_chua_kho],
               "n_pairs": int(env.n_pairs), "mode": args.mode,
               "meta": {"checkpoint": args.checkpoint, "config": args.config,
                        "n_episodes": int(n_episodes),
                        "thoi_diem": datetime.now().strftime("%Y-%m-%d %H:%M")}},
              open(results_dir / f"summary{suffix}.json", "w"), indent=2)

    print()
    print("\n".join(dinh_dang_danh_gia(json.loads(
        (results_dir / f"summary{suffix}.json").read_text(encoding="utf-8")))))
    print(f"\nDa luu ket qua vao {results_dir}; so lieu tong: {ghi_ket_qua(ROOT).name}")


if __name__ == "__main__":
    main()

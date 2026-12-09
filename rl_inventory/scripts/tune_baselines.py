"""
scripts/tune_baselines.py
=========================
Tim kiem luoi tham so cho cac chinh sach baseline tren chinh moi truong mo
phong (mac dinh mien val, khong bao gio mien test) de so sanh voi IPPO cong bang.

Ket qua luu vao results/baseline_params.json va duoc evaluate.py tu dong nap.

Cach dung:
    python scripts/tune_baselines.py --episodes 3
"""

import sys
import json
import yaml
import argparse
import itertools
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.inventory_env import MultiWarehouseInventoryEnv, load_forecast
from baselines.traditional_policies import (
    EOQPolicy, SsPolicy, NewsvendorPolicy, CapacityAwareSs, ForecastNewsvendor,
    CapacityAwareForecastNewsvendor, NV_DB_K,
    build_env_state, demand_group_index, expand_group_params, DEMAND_GROUP_NAMES, DEMAND_GROUP_EDGES)


# Ty so toi han cua Newsvendor: mo xuong 0,30 vi tren val, CR = 0,60 (can duoi cu) van cho fill
# cao hon 85% (Newsvendor du bao: 88,1%), nen can duoi cu dang chan cau hinh re hon.
CR_LUOI = [0.30, 0.40, 0.50, 0.60, 0.75, 0.85, 0.90, 0.95, 0.99]


def danh_gia(env, policy, n_episodes, base_seed):
    """Tra ve (chi phi trung binh, fill rate trung binh)."""
    costs, fills = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=base_seed + i)
        hold = stock = order = over = 0.0
        dem = so = 0.0
        while True:
            action = policy.get_action(build_env_state(env))
            obs, _, te, tr, info = env.step(action)
            # Chi phi lay thang tu info cua env (mot nguon su that).
            hold  += info["cost_holding"]
            stock += info["cost_stockout"]
            order += info["cost_ordering"]
            over  += info["cost_overflow"]
            dem += info["demand"]; so += info["stockout"]
            if te or tr:
                break
        costs.append(hold + stock + order + over)
        fills.append((dem - so) / max(dem, 1e-6))
    return float(np.mean(costs)), float(np.mean(fills))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--episodes", type=int, default=3)
    # Mac dinh tinh chinh tren mien val, cung mien IPPO dung de chon checkpoint.
    ap.add_argument("--tune_mode", choices=["train", "val"], default="val")
    ap.add_argument("--per_group", action="store_true",
                    help="Tinh chinh them mot bo tham so rieng cho moi nhom quy mo cau")
    ap.add_argument("--passes", type=int, default=1, help="So vong tim kiem theo toa do")
    ap.add_argument("--only", nargs="+", default=None,
                    help="Chi tinh chinh cac baseline nay, ghi vao baseline_params_bo_sung.json "
                         "(giu nguyen baseline_params.json da co)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    env_cfg, paths = cfg["env"], cfg["paths"]

    demand_data = calendar_features = None
    p = ROOT / paths["data_dir"] / "demand_data.npy"
    if p.exists():
        demand_data = np.load(str(p))
    p = ROOT / paths["data_dir"] / "calendar_features.npy"
    if p.exists():
        calendar_features = np.load(str(p))

    # Tinh chinh tren mien train/val, KHONG BAO GIO tren mien test
    env = MultiWarehouseInventoryEnv(config=env_cfg, demand_data=demand_data,
                                     calendar_features=calendar_features,
                                     mode=args.tune_mode)
    print(f"Tinh chinh baseline tren mien {args.tune_mode.upper()}")
    LT = env.tg_giao_tb
    seed = 7777

    # Cung tieu chi chon checkpoint IPPO: chi phi thap nhat trong so cau hinh dat
    # fill >= muc_dv; khong cau hinh nao dat thi lay fill cao nhat.
    luoi = {
        "EOQ": (EOQPolicy, [dict(q_factor=qf, lead_time=lt, ordering_cost=env.cp_dh,
                                 holding_cost=env.cp_lk)
                            for qf, lt in itertools.product([0.5, 1.0, 1.5, 2.0, 3.0],
                                                            [1.0, LT, 3.0, 4.0, 5.0])]),
        "(s,S)": (SsPolicy, [dict(service_level=sl, q_factor=qf, lead_time=lt,
                                  ordering_cost=env.cp_dh, holding_cost=env.cp_lk)
                             for sl, qf, lt in itertools.product(
                                 [0.70, 0.80, 0.90, 0.95, 0.99], [0.5, 1.0, 1.5],
                                 [1.0, LT, 3.0, 4.0])]),
        "Newsvendor": (NewsvendorPolicy, [dict(cr_override=float(cr), lead_time=lt,
                                               holding_cost=env.cp_lk, stockout_cost=env.cp_th)
                                          for cr, lt in itertools.product(
                                              CR_LUOI,
                                              [1.0, LT, 3.0, 4.0])]),
        # (s,S) biet suc chua: them kappa vao luoi cua (s,S)
        "(s,S) biết sức chứa": (CapacityAwareSs, [
            dict(service_level=sl, q_factor=qf, lead_time=lt, kappa=kp,
                 ordering_cost=env.cp_dh, holding_cost=env.cp_lk)
            for sl, qf, lt, kp in itertools.product(
                [0.70, 0.80, 0.90, 0.95, 0.99], [0.5, 1.0, 1.5], [1.0, LT, 3.0, 4.0],
                [0.8, 1.0, 1.1, 1.2, 1.5])]),
    }
    an = {"ordering_cost", "holding_cost", "stockout_cost", "forecast", "sigma"}
    results_dir = ROOT / paths["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    if (results_dir / "forecast_test.npy").exists():       # sau forecast_demand.py
        F, sigma = load_forecast(results_dir)
        luoi["Newsvendor dự báo"] = (ForecastNewsvendor, [
            dict(cr_override=float(cr), lead_time=lt, forecast=F, sigma=sigma)
            for cr, lt in itertools.product(CR_LUOI,
                                            [1.0, 2.0, 3.0, 4.0])])
        # kappa giong (s,S) biet suc chua
        luoi[NV_DB_K] = (CapacityAwareForecastNewsvendor, [
            dict(cr_override=float(cr), lead_time=lt, kappa=kp, forecast=F, sigma=sigma)
            for cr, lt, kp in itertools.product(CR_LUOI, [1.0, 2.0, 3.0, 4.0],
                                                [0.8, 1.0, 1.1, 1.2, 1.5])])
    if args.only:
        thieu = [t for t in args.only if t not in luoi]
        if thieu:
            sys.exit(f"Khong co baseline {thieu} (thieu du bao? chon trong {list(luoi)})")
        luoi = {t: luoi[t] for t in args.only}
    results, chi_tiet = {}, {}
    for ten, (cls, grid) in luoi.items():
        print(f"\n[{ten}] quet {len(grid)} cau hinh")
        ung_vien = []
        for kw in grid:
            c, f = danh_gia(env, cls(env.n_pairs, **kw), args.episodes, seed)
            ung_vien.append((c, f, {k: v for k, v in kw.items() if k not in an}))
        dat = [u for u in ung_vien if u[1] >= env.muc_dv]
        c, f, kw = min(dat, key=lambda u: u[0]) if dat else max(ung_vien, key=lambda u: u[1])
        results[ten] = kw
        chi_tiet[ten] = {"cost": c, "fill": f, "feasible": bool(dat),
                         "n_feasible": len(dat), "n_grid": len(grid)}
        print(f"   => {kw}  cost={c:,.0f}  fill={f:.1%}  "
              f"({'dat' if dat else 'KHONG dat'} fill >= {env.muc_dv:.0%}; "
              f"{len(dat)}/{len(grid)} cau hinh dat)")
    hau_to = "_bo_sung" if args.only else ""
    (ROOT / paths["results_dir"] / f"baseline_tuning{hau_to}.json").write_text(
        json.dumps({"tune_mode": args.tune_mode, "muc_dv": env.muc_dv,
                    "chon": chi_tiet}, indent=2, ensure_ascii=False), encoding="utf-8")
    out = ROOT / paths["results_dir"] / f"baseline_params{hau_to}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDa luu tham so baseline da tinh chinh vao {out}")

    if args.per_group and not args.only:
        co_dien = {k: luoi[k] for k in ("EOQ", "(s,S)", "Newsvendor")}
        tune_theo_nhom(env, co_dien, an, results, args, seed, paths)


def tune_theo_nhom(env, luoi, an, results, args, seed, paths):
    """Baseline manh hon: moi nhom quy mo cau (4 nhom) co bo tham so
    rieng, thay vi mot bo chung cho ca 300 cap. Tim kiem theo toa do: xuat
    phat tu bo tham so chung, lan luot toi uu tham so cua tung nhom (giu cac
    nhom khac), cung tieu chi: chi phi thap nhat trong so cau hinh dat fill
    rate toan he thong >= muc_dv."""
    gi = demand_group_index(env.mean_demand)
    print(f"\n=== TINH CHINH THEO NHOM QUY MO CAU ({args.passes} vong) ===")
    print("  So cap moi nhom:", {DEMAND_GROUP_NAMES[g]: int((gi == g).sum()) for g in range(4)})
    out, chi_tiet = {}, {}
    for ten, (cls, grid) in luoi.items():
        co_dinh = {k: v for k, v in grid[0].items() if k in an}
        ung_vien = [{k: v for k, v in kw.items() if k not in an} for kw in grid]
        cur = {str(g): dict(results[ten]) for g in range(4)}

        def chay(ts):
            kw = {**co_dinh, **expand_group_params(ts, gi)}
            return danh_gia(env, cls(env.n_pairs, **kw), args.episodes, seed)

        best_c, best_f = chay(cur)
        for _ in range(args.passes):
            for g in map(str, range(4)):
                for cand in ung_vien:
                    if cand == cur[g]:
                        continue
                    thu = {**cur, g: cand}
                    c, f = chay(thu)
                    kha_thi_moi, kha_thi_cu = f >= env.muc_dv, best_f >= env.muc_dv
                    tot_hon = ((kha_thi_moi and (not kha_thi_cu or c < best_c))
                               or (not kha_thi_moi and not kha_thi_cu and f > best_f))
                    if tot_hon:
                        cur, best_c, best_f = thu, c, f
        out[ten] = cur
        chi_tiet[ten] = {"cost": best_c, "fill": best_f, "feasible": bool(best_f >= env.muc_dv)}
        print(f"[{ten} theo nhom] cost={best_c:,.0f}  fill={best_f:.1%}")
        for g in range(4):
            print(f"   {DEMAND_GROUP_NAMES[g]:<18}: {cur[str(g)]}")
    (ROOT / paths["results_dir"] / "baseline_params_group.json").write_text(
        json.dumps({"groups": DEMAND_GROUP_NAMES, "edges": DEMAND_GROUP_EDGES,
                    "params": out, "chon": chi_tiet}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print("Da luu results/baseline_params_group.json")


if __name__ == "__main__":
    main()

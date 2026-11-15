"""
scripts/analyze_scale_groups.py
================================
Phan tich hau nghiem (Cau hoi nghien cuu 2): fill rate va chi phi cuc bo cua IPPO
va (s,S) theo 4 nhom quy mo cau (nguong mean_demand co dinh, uoc luong tu mien
train). Khong huan luyen lai - chi danh gia checkpoint da co tren mien TEST.
Ket qua: results/scale_group_v2_<tag>.json.

Cach dung:
    python scripts/analyze_scale_groups.py --checkpoint checkpoints/best_model_main_s42.pth
"""
import sys
import json
import yaml
import argparse
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.inventory_env import MultiWarehouseInventoryEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--checkpoint", type=str, default="checkpoints/best_model_main_s42.pth")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    env_cfg, paths = cfg["env"], cfg["paths"]

    demand = calf = price = price_series = None
    p = ROOT / paths["data_dir"] / "demand_data.npy"
    if p.exists():
        demand = np.load(str(p))
    p = ROOT / paths["data_dir"] / "calendar_features.npy"
    if p.exists():
        calf = np.load(str(p))
        if calf.size == 0:
            calf = None
    p = ROOT / paths["data_dir"] / "price_per_pair.npy"
    if p.exists():
        price = np.load(str(p))
    p = ROOT / paths["data_dir"] / "price_series.npy"
    if p.exists():
        price_series = np.load(str(p))

    env = MultiWarehouseInventoryEnv(env_cfg, demand, calf, price, price_series, mode="test")
    bang_4_nhom(cfg, env, args, ROOT / paths["results_dir"])


NHOM_4 = [("Rất thấp (<0,5)", 0.0, 0.5), ("Thấp (0,5-2)", 0.5, 2.0),
          ("Trung bình (2-10)", 2.0, 10.0), ("Cao (>=10)", 10.0, np.inf)]


def bang_4_nhom(cfg, env, args, results_dir):
    """Bang theo 4 nhom quy mo cau (nguong co dinh) cho IPPO va (s,S) tinh
    chinh truc tiep - dung cho Bang 'Hieu nang theo nhom quy mo' o Chuong 4.
    fill = fill rate GOP cua nhom (tong thieu / tong cau); cost_per_pair = chi
    phi cuc bo (gom phat muc phuc vu) trung binh moi cap moi episode."""
    from common import make_policies
    pols = make_policies(cfg, env, args.checkpoint, include_iso=False)
    base_seed = cfg["eval"].get("seed", 1000)
    md = env.mean_demand
    out = {}
    for name in ["IPPO", "(s,S)"]:
        cost = np.zeros(env.n_pairs); dem = np.zeros(env.n_pairs); st = np.zeros(env.n_pairs)
        for i in range(args.episodes):
            obs, _ = env.reset(seed=base_seed + i)
            while True:
                obs, _, te, tr, info = env.step(pols[name](obs, env))
                cost += -info["local_rewards"]; dem += info["demand_pairs"]
                st += info["stockout_pairs"]
                if te or tr:
                    break
        out[name] = {}
        for ten, lo, hi in NHOM_4:
            m = (md >= lo) & (md < hi)
            out[name][ten] = {"n_pairs": int(m.sum()),
                              "fill": float(1 - st[m].sum() / max(dem[m].sum(), 1e-9)),
                              "cost_per_pair": float(cost[m].mean() / args.episodes)}
        print(name, {k: f"{v['fill']:.1%}" for k, v in out[name].items()})
    suffix = f"_{args.tag}" if args.tag else ""
    path = results_dir / f"scale_group_v2{suffix}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da luu {path}")


if __name__ == "__main__":
    main()

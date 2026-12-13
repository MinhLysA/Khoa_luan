"""
scripts/train.py
================
Vong lap huan luyen IPPO cho bai toan ton kho da kho - da SKU.

- Moi episode ghi mot dong vao results/train_log{tag}.csv; fill_rate la fill
  rate cua ca episode (1 - tong thieu / tong cau).
- Dinh ky danh gia deterministic tren mien val; best_model la checkpoint chi
  phi van hanh thap nhat trong so cac lan dat fill >= ppo.min_fill_to_save
  (chua lan nao dat thi tam giu lan fill cao nhat, in ro feasible=False).
- --resume nap trong so + Adam, doc checkpoints/train_state{tag}.json de noi
  tiep episode_count, tieu chi chon best_model va ghi tiep log.
"""

import sys
import csv
import json
import yaml
import time
import argparse
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.inventory_env import MultiWarehouseInventoryEnv
from env.grouped_env import tao_moi_truong_tac_tu
from agents.ppo_agent import PPOAgent, pair_groups
from agents.rollout_buffer import RolloutBuffer
from build_results import dinh_dang_train, ghi_ket_qua

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


LOG_FIELDS = ["episode", "global_step", "elapsed_s", "reward_raw", "reward_smooth",
              "fill_rate", "stockout", "cost_holding", "cost_stockout",
              "cost_ordering", "cost_overflow", "cost_service_penalty",
              "cost_total", "entropy", "approx_kl", "clip_frac", "value_loss",
              "explained_variance", "lr_scale", "ent_coef",
              "eval_reward", "eval_cost", "eval_fill", "eval_feasible"]


def load_data(paths):
    demand_data = None
    p = ROOT / paths["data_dir"] / "demand_data.npy"
    if p.exists():
        demand_data = np.load(str(p))
    calendar_features = None
    p = ROOT / paths["data_dir"] / "calendar_features.npy"
    if p.exists():
        calendar_features = np.load(str(p))
    price_per_pair = None
    p = ROOT / paths["data_dir"] / "price_per_pair.npy"
    if p.exists():
        price_per_pair = np.load(str(p))
    price_series = None
    p = ROOT / paths["data_dir"] / "price_series.npy"
    if p.exists():
        price_series = np.load(str(p))
    return demand_data, calendar_features, price_per_pair, price_series


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default=None,
                        help="Duong dan checkpoint de hoc tiep")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env_cfg, ppo_cfg, paths = cfg["env"], cfg["ppo"], cfg["paths"]
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    total_episodes = args.episodes or ppo_cfg["total_episodes"]
    n_steps = int(ppo_cfg["n_steps"])

    checkpoint_dir = ROOT / paths["checkpoint_dir"]
    log_dir        = ROOT / paths["log_dir"]
    results_dir    = ROOT / paths["results_dir"]
    for d in (checkpoint_dir, log_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)

    demand_data, calendar_features, price_per_pair, price_series = load_data(paths)
    if demand_data is None:
        print("Khong tim thay demand_data.npy -> dung Poisson ngau nhien")

    env = MultiWarehouseInventoryEnv(config=env_cfg, demand_data=demand_data,
                                     calendar_features=calendar_features,
                                     price_per_pair=price_per_pair,
                                     price_series=price_series, mode="train")
    # Chon best_model tren mien val, khong cham mien test.
    eval_env = MultiWarehouseInventoryEnv(config=env_cfg, demand_data=demand_data,
                                          calendar_features=calendar_features,
                                          price_per_pair=price_per_pair,
                                          price_series=price_series, mode="val")
    # env.agent_unit (mac dinh pair -> giu nguyen moi truong goc): tac tu theo nganh hang / phong ban
    env = tao_moi_truong_tac_tu(env, env_cfg, ROOT / paths["data_dir"])
    eval_env = tao_moi_truong_tac_tu(eval_env, env_cfg, ROOT / paths["data_dir"])
    eval_every      = int(ppo_cfg.get("eval_every_episodes", 25))
    eval_n_episodes = int(ppo_cfg.get("eval_n_episodes", 2))

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[!] Yeu cau GPU nhung may khong co CUDA -> chay tren CPU.")
        device = "cpu"

    agent = PPOAgent(obs_per_pair=env.obs_per_pair, n_pairs=env.n_pairs,
                     n_action_levels=env.n_action_levels, config=ppo_cfg, device=device)
    if agent.param_groups:
        agent.set_groups(pair_groups(agent.param_groups, env))
    if env.lagrange_dim:
        agent.lagrange_env = env
    buffer = RolloutBuffer(buffer_size=n_steps, obs_per_pair=env.obs_per_pair,
                           n_pairs=env.n_pairs, device=device, group_size=env.n_skus,
                           normalize_per_pair=ppo_cfg.get("normalize_adv_per_pair", True))

    suffix = f"_{args.tag}" if args.tag else ""
    state_path = checkpoint_dir / f"train_state{suffix}.json"

    # Trang thai noi tiep khi --resume (ghi de neu doc duoc state_path).
    resumed_episode_count = 0
    resumed_global_step   = 0
    resumed_elapsed_s     = 0.0
    resumed_reward_window = []
    resumed_best_feasible_cost  = float("inf")
    resumed_best_feasible_found = False
    resumed_fallback_best_fill  = -float("inf")
    da_resume = False

    if args.resume:
        rp = ROOT / args.resume
        if rp.exists():
            agent.load(str(rp), load_optimizer=True, env=env)
            print(f"Da nap trong so + optimizer tu {rp} de hoc tiep.")
            if state_path.exists():
                st = json.loads(state_path.read_text(encoding="utf-8"))
                resumed_episode_count = int(st.get("episode_count", 0))
                resumed_global_step   = int(st.get("global_step", 0))
                resumed_elapsed_s     = float(st.get("elapsed_s", 0.0))
                resumed_reward_window = list(st.get("reward_window", []))
                # JSON khong co Infinity: None = chua co gia tri -> +-inf.
                v = st.get("best_feasible_cost")
                resumed_best_feasible_cost = float("inf") if v is None else float(v)
                resumed_best_feasible_found = bool(st.get("best_feasible_found", False))
                v = st.get("fallback_best_fill")
                resumed_fallback_best_fill = -float("inf") if v is None else float(v)
                da_resume = True
                print(f"Da nap {state_path.name}: noi tiep tu episode "
                      f"{resumed_episode_count}, best_feasible_found="
                      f"{resumed_best_feasible_found}.")
            else:
                print(f"KHONG THAY {state_path.name} (khac --tag?). Tiep "
                      f"tuc voi trong so da nap nhung episode_count, lich su "
                      f"log va tieu chi chon best_model se BAT DAU LAI TU 0 -"
                      f" kiem tra ky --tag truoc khi chay dai.")
        else:
            print(f"Khong tim thay {rp}, bat dau tu dau.")

    def run_deterministic_eval():
        """(reward, chi phi van hanh, fill rate) tren ca episode. Chi phi van hanh
        khong gom phat SLA (giong scripts/evaluate.py)."""
        rewards, costs, fills = [], [], []
        if eval_env.lagrange_dim:
            eval_env.set_lagrange(env.get_lagrange())
        for i in range(eval_n_episodes):
            o, _ = eval_env.reset(seed=90000 + i)
            ep_r, ep_cost = 0.0, 0.0
            ep_demand, ep_stockout = 0.0, 0.0
            while True:
                a, _, _ = agent.select_action(o, deterministic=True)
                o, _, term, trunc, inf = eval_env.step(agent.env_action(a, eval_env))
                ep_r    += inf["raw_reward"]
                ep_cost += (inf["cost_holding"] + inf["cost_stockout"]
                           + inf["cost_ordering"] + inf["cost_overflow"])
                ep_demand   += inf["demand"]
                ep_stockout += inf["stockout"]
                if term or trunc:
                    break
            rewards.append(ep_r)
            costs.append(ep_cost)
            fills.append(1.0 - ep_stockout / max(ep_demand, 1e-6))
        return float(np.mean(rewards)), float(np.mean(costs)), float(np.mean(fills))

    writer = None
    if TENSORBOARD_AVAILABLE:
        # TensorBoard co the loi voi duong dan co dau tieng Viet tren Windows;
        # chi la log phu (nguon chinh la train_log*.csv) nen bo qua neu loi.
        try:
            writer = SummaryWriter(
                log_dir=str(log_dir / f"PPO{suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
        except Exception as e:
            print(f"[!] Khong khoi tao duoc TensorBoard SummaryWriter ({e!r}); "
                  f"bo qua, chi dung results/train_log{suffix}.csv.")
            writer = None

    log_path = results_dir / f"train_log{suffix}.csv"
    tiep_noi_log = da_resume and log_path.exists()
    log_file = open(log_path, "a" if tiep_noi_log else "w",
                    newline="", encoding="utf-8")
    cot_log = LOG_FIELDS + (["lam_tb", "lam_cham_tran"] if env.lagrange_dim else [])
    log_writer = csv.DictWriter(log_file, fieldnames=cot_log)
    if not tiep_noi_log:
        log_writer.writeheader()

    print("=" * 68)
    print("HUAN LUYEN IPPO (parameter sharing)")
    print(f"  device={device}  obs_per_pair={env.obs_per_pair}  n_pairs={env.n_pairs}")
    print(f"  n_actions={env.n_action_levels}  order_relative={env.use_relative_orders}")
    print(f"  suc chua tung kho = {np.round(env.suc_chua_kho).astype(int).tolist()}")
    print(f"  mau/update = {n_steps} x {env.n_pairs} = {n_steps*env.n_pairs:,}")
    print(f"  nhat ky -> {log_path}")
    print("=" * 68)

    best_feasible_cost  = resumed_best_feasible_cost
    best_feasible_found = resumed_best_feasible_found
    fallback_best_fill  = resumed_fallback_best_fill
    episode_count = resumed_episode_count
    global_step = resumed_global_step
    reward_window = resumed_reward_window
    anneal     = bool(ppo_cfg.get("anneal_lr", True))
    anneal_ent = bool(ppo_cfg.get("anneal_ent", True))
    min_fill_to_save = float(ppo_cfg.get("min_fill_to_save", 0.0))
    t0 = time.time() - resumed_elapsed_s

    obs, _ = env.reset(seed=seed)
    ep_reward, ep_stockout = 0.0, 0.0
    ep_demand_true, ep_stockout_true = 0.0, 0.0
    ep_costs = {"cost_holding": 0.0, "cost_stockout": 0.0, "cost_ordering": 0.0,
                "cost_overflow": 0.0, "cost_service_penalty": 0.0}
    last_metrics = {}
    last_eval = (float("nan"), float("nan"), float("nan"))
    last_ckpt_ep = last_latest_ep = episode_count

    while episode_count < total_episodes:
        buffer.reset()

        for _ in range(n_steps):
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(agent.env_action(action, env))

            # Episode bi cat vi het gio: V(s_{t+1}) van can bootstrap.
            nv = None
            if truncated and not terminated:
                _, _, nv = agent.select_action(next_obs)

            buffer.add(obs, action, log_prob, info["local_scaled_rewards"], value,
                       terminated=terminated,
                       episode_end=(terminated or truncated),
                       next_value=nv)

            ep_reward   += info["raw_reward"]
            ep_stockout += info["stockout"]
            ep_demand_true   += info["demand"]
            ep_stockout_true += info["stockout"]
            for k in ep_costs:
                ep_costs[k] += info[k]
            global_step += 1
            obs = next_obs

            if terminated or truncated:
                episode_count += 1
                episode_fill = 1.0 - ep_stockout_true / max(ep_demand_true, 1e-6)
                reward_window.append(ep_reward)
                if len(reward_window) > 20:
                    reward_window.pop(0)

                eval_feasible = ""
                if episode_count % eval_every == 0:
                    last_eval = run_deterministic_eval()
                    _, det_cost, det_f = last_eval
                    feasible = det_f >= min_fill_to_save
                    eval_feasible = feasible
                    print(f"  [Eval] Ep {episode_count:5d}  det_cost={det_cost:>14,.0f}"
                          f"  det_fill={det_f:.3f}  feasible={feasible}")
                    if feasible and det_cost < best_feasible_cost:
                        best_feasible_cost = det_cost
                        best_feasible_found = True
                        agent.save(str(checkpoint_dir / f"best_model{suffix}.pth"))
                        print(f"         -> luu best_model (feasible, cost={det_cost:,.0f})")
                    elif not best_feasible_found and det_f > fallback_best_fill:
                        fallback_best_fill = det_f
                        agent.save(str(checkpoint_dir / f"best_model{suffix}.pth"))
                        print(f"         -> luu best_model (fallback, CHUA feasible, fill={det_f:.3f})")

                row = {f: "" for f in cot_log}
                row.update({
                    "episode": episode_count, "global_step": global_step,
                    "elapsed_s": round(time.time() - t0, 1),
                    "reward_raw": ep_reward,
                    "reward_smooth": float(np.mean(reward_window)),
                    "fill_rate": episode_fill,
                    "stockout": ep_stockout,
                    "cost_total": sum(ep_costs.values()),
                    "entropy": last_metrics.get("entropy", ""),
                    "approx_kl": last_metrics.get("approx_kl", ""),
                    "clip_frac": last_metrics.get("clip_frac", ""),
                    "value_loss": last_metrics.get("value_loss", ""),
                    "explained_variance": last_metrics.get("explained_variance", ""),
                    "ent_coef": agent.ent_coef,
                    "eval_reward": last_eval[0], "eval_cost": last_eval[1],
                    "eval_fill": last_eval[2], "eval_feasible": eval_feasible,
                })
                row.update(ep_costs)
                if env.lagrange_dim:
                    row.update(lam_tb=float(env.lam.mean()),
                               lam_cham_tran=float((env.lam >= env.lag_max - 1e-6).mean()))
                log_writer.writerow(row)
                log_file.flush()

                # Trang thai cho --resume, ghi moi episode.
                state_path.write_text(json.dumps({
                    "episode_count": episode_count,
                    "global_step": global_step,
                    "elapsed_s": round(time.time() - t0, 1),
                    "reward_window": reward_window,
                    "best_feasible_cost": (None if best_feasible_cost == float("inf")
                                           else best_feasible_cost),
                    "best_feasible_found": best_feasible_found,
                    "fallback_best_fill": (None if fallback_best_fill == -float("inf")
                                           else fallback_best_fill),
                    # thong tin lan chay cho results/KET_QUA.txt
                    "config": args.config, "seed": seed, "total_episodes": total_episodes,
                    "device": device, "obs_per_pair": int(env.obs_per_pair),
                    "n_pairs": int(env.n_pairs),
                    "agent_unit": env_cfg.get("agent_unit", "pair"),
                }), encoding="utf-8")

                if episode_count % 10 == 0:
                    print(f"Ep {episode_count:5d}/{total_episodes}"
                          f"  reward={ep_reward:>14,.0f}"
                          f"  smooth={np.mean(reward_window):>14,.0f}"
                          f"  fill={episode_fill:.3f}"
                          f"  ent={last_metrics.get('entropy', float('nan')):.3f}"
                          f"  ev={last_metrics.get('explained_variance', float('nan')):.2f}")

                if writer:
                    writer.add_scalar("train/episode_reward", ep_reward, episode_count)
                    writer.add_scalar("train/fill_rate", episode_fill, episode_count)
                    for k, v in ep_costs.items():
                        writer.add_scalar(f"cost/{k}", v, episode_count)

                ep_reward, ep_stockout = 0.0, 0.0
                ep_demand_true, ep_stockout_true = 0.0, 0.0
                ep_costs = {k: 0.0 for k in ep_costs}
                obs, _ = env.reset()
                if episode_count >= total_episodes:
                    break

        frac = 1.0 - episode_count / max(total_episodes, 1)
        if anneal:
            agent.set_lr_scale(max(0.1, frac))
        if anneal_ent:
            agent.set_ent_scale(max(0.0, frac))

        _, _, last_value = agent.select_action(obs)
        buffer.compute_gae(last_values=last_value,
                           gamma=ppo_cfg["gamma"], gae_lambda=ppo_cfg["gae_lambda"])
        last_metrics = agent.update(buffer)

        if writer:
            for k, v in last_metrics.items():
                writer.add_scalar(f"loss/{k}", v, global_step)

        if last_metrics.get("explained_variance", 0) < -0.5:
            print("  [!] explained_variance am manh -> critic chua bam duoc return.")
        if last_metrics.get("approx_kl", 0) > 0.05:
            print("  [!] approx_kl > 0.05 -> policy nhay qua manh, giam lr_actor.")

        # Moi lan cap nhat PPO ung voi ~2,8 episode nen episode_count co the
        # nhay qua dung moc 200 -> so sanh theo khoang cach tu lan luu truoc.
        if episode_count // 200 > last_ckpt_ep // 200:
            agent.save(str(checkpoint_dir / f"checkpoint_ep{episode_count}{suffix}.pth"))
            last_ckpt_ep = episode_count
        # Checkpoint "moi nhat" moi ~25 episode: khi bi ngat giua chung,
        # --resume chi mat toi da ~25 episode thay vi toi da 200.
        if episode_count - last_latest_ep >= 25:
            agent.save(str(checkpoint_dir / f"checkpoint_latest{suffix}.pth"))
            last_latest_ep = episode_count

    agent.save(str(checkpoint_dir / f"final_model{suffix}.pth"))
    if not (checkpoint_dir / f"best_model{suffix}.pth").exists():
        agent.save(str(checkpoint_dir / f"best_model{suffix}.pth"))
    log_file.close()
    if writer:
        writer.close()
    print("=" * 68)
    if best_feasible_found:
        print(f"HOAN TAT sau {time.time()-t0:.0f}s. "
              f"Best FEASIBLE checkpoint (fill>={min_fill_to_save:.0%}): "
              f"cost={best_feasible_cost:,.0f}")
    else:
        print(f"HOAN TAT sau {time.time()-t0:.0f}s.")
        print(f"  [!] KHONG checkpoint nao dat fill >= {min_fill_to_save:.0%} trong "
              f"suot qua trinh huan luyen; best_model{suffix}.pth la FALLBACK theo "
              f"fill rate cao nhat (fill={fallback_best_fill:.3f}), feasible=False. "
              f"Can xem xet tang so episode, giam min_fill_to_save, hoac tang phi_dv.")
    print(f"  checkpoint : {checkpoint_dir / f'best_model{suffix}.pth'}")
    print(f"  nhat ky    : {log_path}")
    print("\n".join(dinh_dang_train(log_path, json.loads(state_path.read_text(encoding="utf-8")),
                                     min_fill_to_save)))
    print(f"  so lieu tong: {ghi_ket_qua(ROOT)}")


if __name__ == "__main__":
    train()

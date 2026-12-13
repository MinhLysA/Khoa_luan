"""
scripts/common.py
=================
Tien ich dung chung cho cac script phan tich hau nghiem (regime_analysis.py,
policy_behavior.py): nap du lieu, tao moi truong, nap IPPO va cac baseline
(ca ban tinh chinh truc tiep lan ban cung muc phuc vu tu same_service_main_s42.json).
"""
import sys
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.inventory_env import MultiWarehouseInventoryEnv, load_forecast
from env.grouped_env import tao_moi_truong_tac_tu
from agents.ppo_agent import PPOAgent
from baselines.traditional_policies import (POLICY_REGISTRY, NV_DB_K, build_env_state,
                                            demand_group_index, expand_group_params, doc_tham_so)


def load_config(path="config.yaml"):
    return yaml.safe_load(open(ROOT / path, encoding="utf-8"))


def load_data(cfg):
    """Tra ve dict cac mang du lieu da tien xu ly (None neu thieu file)."""
    d = ROOT / cfg["paths"]["data_dir"]
    out = {}
    for key in ["demand_data", "calendar_features", "price_per_pair", "price_series"]:
        p = d / f"{key}.npy"
        out[key] = np.load(str(p)) if p.exists() else None
    if out["calendar_features"] is not None and out["calendar_features"].size == 0:
        out["calendar_features"] = None
    return out


def make_env(cfg, data, mode="test", demand_override=None, forecast=None):
    demand = data["demand_data"] if demand_override is None else demand_override
    return MultiWarehouseInventoryEnv(
        config=cfg["env"], demand_data=demand,
        calendar_features=data["calendar_features"],
        price_per_pair=data["price_per_pair"],
        price_series=data["price_series"], mode=mode, forecast=forecast)


def tac_tu_env(cfg, env):
    """Moi truong theo don vi tac tu (env.agent_unit): pair -> chinh env, nhom -> GroupedAgentEnv."""
    if cfg.get("env", {}).get("agent_unit", "pair") in ("pair", None):
        return env
    return tao_moi_truong_tac_tu(env, cfg["env"], ROOT / cfg["paths"]["data_dir"])


def load_agent(cfg, env, checkpoint):
    agent = PPOAgent(env.obs_per_pair, env.n_pairs, env.n_action_levels,
                     config=cfg["ppo"], device="cpu")
    agent.load(str(ROOT / checkpoint), env=env)
    agent.network.eval()
    return agent


def make_policies(cfg, env, checkpoint, include_iso=True, include_group=True,
                  du_bao=True, iso_tag="main_s42"):
    """dict ten -> action_fn(obs, env). Gom IPPO, 3 baseline tinh chinh truc
    tiep (baseline_params.json) va - neu co same_service_<iso_tag>.json (luoi min) - cac
    baseline duoc chinh de dat CUNG MUC PHUC VU voi IPPO (so sanh chi phi cong bang)."""
    results = ROOT / cfg["paths"]["results_dir"]
    agent = load_agent(cfg, env, checkpoint)
    pols = {"IPPO": lambda obs, e: agent.env_action(
        agent.select_action(obs, deterministic=True)[0], e)}
    g = tac_tu_env(cfg, env)
    if g is not env:      # agent_unit nhom: gop quan sat cap -> tac tu, mo rong hanh dong ve tung cap
        pols["IPPO"] = lambda obs, e: agent.env_action(
            agent.select_action(g.gop_quan_sat(obs), deterministic=True)[0], g)

    defaults = {
        "EOQ": dict(ordering_cost=env.cp_dh, holding_cost=env.cp_lk,
                    lead_time=env.tg_giao_tb),
        "(s,S)": dict(service_level=0.90, lead_time=env.tg_giao_tb,
                      ordering_cost=env.cp_dh, holding_cost=env.cp_lk),
        "Newsvendor": dict(holding_cost=env.cp_lk, stockout_cost=env.cp_th,
                           lead_time=env.tg_giao_tb),
        "(s,S) biết sức chứa": dict(lead_time=env.tg_giao_tb, ordering_cost=env.cp_dh,
                                    holding_cost=env.cp_lk),
    }
    # du_bao=False khi cau mo phong bi doi ma khong tinh lai du bao; (F, sigma) la du bao da tinh lai
    if du_bao and (results / "forecast_test.npy").exists():
        F, sigma = du_bao if isinstance(du_bao, tuple) else load_forecast(results)
        defaults["Newsvendor dự báo"] = dict(forecast=F, sigma=sigma)
        defaults[NV_DB_K] = dict(forecast=F, sigma=sigma)

    def build(name, params):
        pol = POLICY_REGISTRY[name](n_pairs=env.n_pairs, **{**defaults[name], **params})
        return lambda obs, e, pol=pol: pol.get_action(build_env_state(e))

    tuned = doc_tham_so(results)
    for name in defaults:
        if name in tuned or name in ("EOQ", "(s,S)", "Newsvendor"):
            pols[name] = build(name, tuned.get(name, {}))

    # Baseline tinh chinh theo nhom quy mo cau (manh hon bo tham so chung)
    p = results / "baseline_params_group.json"
    if include_group and p.exists():
        gi = demand_group_index(env.mean_demand)
        for name, by_group in json.loads(p.read_text(encoding="utf-8"))["params"].items():
            if name in defaults:
                pols[f"{name} theo nhóm"] = build(name, expand_group_params(by_group, gi))

    # Cung muc phuc vu: luoi min cua seed chinh (compare_same_service.py)
    p = results / f"same_service_{iso_tag}.json"
    if include_iso and p.exists():
        iso = json.loads(p.read_text(encoding="utf-8"))
        for name, r in iso.get("ket_qua", {}).items():
            # noi suy: chi phi la uoc tinh, params la diem gan nhat tren duong bien
            goc = name.removesuffix(" theo nhóm")
            lech = abs(r.get("fill_cau_hinh", r.get("fill") or 0) - (r.get("fill") or 0))
            if goc in defaults and r.get("params") and not r.get("khong_dat") and lech <= 0.01:
                tham_so = r["params"] if goc == name else expand_group_params(
                    r["params"], demand_group_index(env.mean_demand))
                pols[f"{name} (cùng mức PV)"] = build(goc, tham_so)
    return pols

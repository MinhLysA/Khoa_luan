"""
tests/test_grouped_env.py
=========================
Kiem thu tac tu theo nganh hang / phong ban (env/grouped_env.py) va hoi quy agent_unit = pair.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from env.inventory_env import MultiWarehouseInventoryEnv
from env.grouped_env import GroupedAgentEnv, make_groups, tao_moi_truong_tac_tu
from test_env import make_env

TOP_ITEMS = json.loads((ROOT / "data/processed/env_config.json").read_text(encoding="utf-8"))["top_items"] \
    if (ROOT / "data/processed/env_config.json").exists() else None


@pytest.mark.skipif(TOP_ITEMS is None, reason="chua co data/processed/env_config.json")
def test_nhom_nganh_hang_va_phong_ban_dung_so_luong_va_kich_thuoc():
    g, ten = make_groups(TOP_ITEMS, "category")
    assert ten == ["FOODS", "HOBBIES", "HOUSEHOLD"]
    assert np.bincount(g).tolist() == [10, 10, 10]
    g, ten = make_groups(TOP_ITEMS, "department")
    assert dict(zip(ten, np.bincount(g).tolist())) == {
        "FOODS_1": 2, "FOODS_2": 1, "FOODS_3": 7, "HOBBIES_1": 8, "HOBBIES_2": 2,
        "HOUSEHOLD_1": 8, "HOUSEHOLD_2": 2}


def _grouped(**kw):
    base = make_env(**kw)                               # 3 kho x 4 SKU
    return GroupedAgentEnv(base, [0, 0, 1, 1], ["A", "B"]), base


def test_so_tac_tu_kich_thuoc_va_mien_gia_tri_quan_sat():
    g, base = _grouped()
    obs, _ = g.reset(seed=0)
    assert g.n_pairs == 6 and obs.shape == (6, base.obs_per_pair) == (6, g.obs_per_pair)
    assert g.n_action_levels == base.n_action_levels
    rng = np.random.default_rng(0)
    for _ in range(30):
        obs, _, te, tr, info = g.step(rng.integers(0, g.n_action_levels, g.n_pairs))
        assert obs.min() >= 0.0 and obs.max() <= 1.0 and np.isfinite(obs).all()
        assert info["local_scaled_rewards"].shape == (6,)
        assert info["demand_pairs"].shape == (12,)       # thong tin danh gia van theo cap


def test_hanh_dong_nhom_mo_rong_cho_tung_mat_hang():
    g, base = _grouped()
    g.reset(seed=0)
    a = np.array([1, 2, 3, 4, 5, 0])                    # kho 0: A=1, B=2; kho 1: 3, 4; kho 2: 5, 0
    assert g.mo_rong(a).tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0, 0]
    _, _, _, _, info = g.step(a)
    assert np.allclose(info["order_qty_pairs"], base.action_to_qty(g.mo_rong(a)))


def test_quan_sat_va_phan_thuong_la_trung_binh_thanh_vien_share_tinh_lai():
    g, base = _grouped()
    g.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(5):
        obs, _, _, _, info = g.step(rng.integers(0, 6, 6))
    op = base._get_observation()
    share = base.obs_groups["warehouse"][1]
    khac = [c for c in range(base.obs_per_pair) if c != share]
    assert np.allclose(obs[0, khac], op[[0, 1]][:, khac].mean(axis=0), atol=1e-6)
    assert np.allclose(info["local_scaled_rewards"][0], info["local_scaled_rewards_pairs"][[0, 1]].mean())
    inv = base.inventory.reshape(3, 4)
    assert np.isclose(obs[0, share], min(inv[0, :2].sum() / inv[0].sum() * 2 / 3, 1.0), atol=1e-6)
    # chieu chung trong kho (muc day kho, lich) giu nguyen gia tri
    util = base.obs_groups["warehouse"][0]
    assert np.isclose(obs[0, util], op[0, util]) and np.allclose(obs[0, -7:], op[0, -7:])


def test_agent_unit_pair_tra_ve_dung_moi_truong_goc_va_ket_qua_giong_tung_bit(tmp_path):
    env = make_env()
    assert tao_moi_truong_tac_tu(env, {**env.config}, tmp_path) is env
    assert tao_moi_truong_tac_tu(env, {**env.config, "agent_unit": "pair"}, tmp_path) is env
    with pytest.raises(ValueError):
        tao_moi_truong_tac_tu(env, {**env.config, "agent_unit": "sai"}, tmp_path)
    a, b = make_env(), make_env()
    oa, _ = a.reset(seed=3)
    ob, _ = tao_moi_truong_tac_tu(b, {**b.config, "agent_unit": "pair"}, tmp_path).reset(seed=3)
    rng = np.random.default_rng(3)
    for _ in range(20):
        act = rng.integers(0, 6, a.n_pairs)
        ra, rb = a.step(act), b.step(act)
        assert np.array_equal(ra[0], rb[0]) and ra[1] == rb[1]
        assert np.array_equal(ra[4]["local_scaled_rewards"], rb[4]["local_scaled_rewards"])


def test_tao_moi_truong_nhom_doc_top_items(tmp_path):
    (tmp_path / "env_config.json").write_text(json.dumps(
        {"top_items": ["FOODS_1_1", "FOODS_3_2", "HOBBIES_1_3", "HOBBIES_1_4"]}), encoding="utf-8")
    env = make_env()
    g = tao_moi_truong_tac_tu(env, {**env.config, "agent_unit": "category"}, tmp_path)
    assert g.n_pairs == 6 and g.group_names == ["FOODS", "HOBBIES"]
    d = tao_moi_truong_tac_tu(env, {**env.config, "agent_unit": "department"}, tmp_path)
    assert d.n_pairs == 9 and d.group_names == ["FOODS_1", "FOODS_3", "HOBBIES_1"]


def test_nhom_dat_bu_moi_mat_hang_theo_ton_kho_cua_no():
    """base_stock: nhom chon z chung, tung cap dat bu nhu BaseStockActions tren moi truong goc."""
    from agents.ppo_agent import PPOAgent
    from baselines.traditional_policies import BaseStockActions
    g, base = _grouped()
    bs = {"z_levels": [-0.25, 0.0, 0.25, 0.5, 0.8, 1.2], "lead_time": 4.0}
    agent = PPOAgent(g.obs_per_pair, g.n_pairs, g.n_action_levels,
                     {"action_mode": "base_stock", "mini_batch_size": 64, "base_stock": bs})
    g.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(10):
        a = rng.integers(0, 6, g.n_pairs)
        ky_vong = BaseStockActions(base.n_pairs, **bs)(g.mo_rong(a), base)
        thuc = agent.env_action(a, g)
        assert thuc.shape == (base.n_pairs,) and np.array_equal(thuc, ky_vong)
        _, _, _, _, info = g.step(thuc)
        assert np.allclose(info["order_qty_pairs"], base.action_to_qty(ky_vong))
    # cung nhom, cung z: cap day kho khong dat, cap het hang dat (khong con dat dong loat nhu direct)
    g.reset(seed=0)
    base.inventory[0], base.inventory[1] = 1e4, 0.0
    q = base.action_to_qty(agent.env_action(np.full(g.n_pairs, 3), g))
    assert q[0] == 0 and q[1] > 0


def test_ppo_hoc_duoc_tren_moi_truong_nhom():
    from agents.ppo_agent import PPOAgent
    from agents.rollout_buffer import RolloutBuffer
    g, _ = _grouped()
    agent = PPOAgent(g.obs_per_pair, g.n_pairs, g.n_action_levels, {"mini_batch_size": 64})
    buf = RolloutBuffer(32, g.obs_per_pair, g.n_pairs, group_size=g.n_skus)
    obs, _ = g.reset(seed=0)
    for _ in range(32):
        a, lp, v = agent.select_action(obs)
        nobs, _, te, tr, info = g.step(a)
        buf.add(obs, a, lp, info["local_scaled_rewards"], v, te, te or tr)
        obs = nobs
    buf.compute_gae(agent.select_action(obs)[2])
    m = agent.update(buf)
    assert np.isfinite(m["policy_loss"])

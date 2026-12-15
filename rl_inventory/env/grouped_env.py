"""
env/grouped_env.py
==================
Tac tu theo nganh hang / phong ban (thi nghiem tham do, env.agent_unit): mot tac tu
= (kho, nhom mat hang) thay vi (kho, mat hang). Lop boc KHONG sua logic moi truong goc;
mac dinh agent_unit = pair thi tao_moi_truong_tac_tu() tra ve chinh moi truong goc.

Be ngoai giong moi truong goc de dung lai nguyen mang va PPO: n_pairs = n_kho x n_nhom,
obs_per_pair = 44, n_action_levels = 6.

- Hanh dong: moi tac tu chon 1 trong 6 muc tuong doi; muc do ap cho moi mat hang trong
  nhom, luong dat tung mat hang van theo cau trung binh cua chinh no (action_to_qty goc).
  Voi ppo.action_mode = base_stock, muc la he so an toan z chung cua nhom; moi mat hang
  tu dat bu len muc muc tieu theo ton kho cua chinh no (PPOAgent.env_action).
- Quan sat (n_kho x n_nhom, 44), moi chieu trong [0, 1]:
    * dac trung theo cap (ton kho, vi the ton kho, lich su cau, pipeline, fill rate,
      quy mo, tin hieu gia): trung binh KHONG trong so cua cac cap thanh vien;
    * dac trung chung trong kho (muc day kho util, thu trong tuan, lich, co SNAP cua
      bang): giong nhau giua cac cap cung kho nen trung binh giu nguyen gia tri;
    * ty trong (share): tinh lai = ton kho ca nhom / ton kho ca kho, nhan n_nhom / 3
      (cung thang voi share * n_skus / 3 cua moi truong goc), cat ve [0, 1].
- Phan thuong tac tu: trung binh phan thuong cuc bo da chuan hoa cua cac cap thanh vien
  (info["local_scaled_rewards"]); ban theo cap giu o info["local_scaled_rewards_pairs"].
  Moi khoa khac cua info (chi phi, thieu hang, cau theo cap) lay nguyen tu moi truong goc.
"""
import json
from pathlib import Path

import numpy as np
from gymnasium import spaces

AGENT_UNITS = ("pair", "category", "department")


def make_groups(top_items, unit):
    """Chi so nhom cua tung SKU va ten nhom (sap xep chu cai).
    category: phan truoc dau '_' dau tien (FOODS); department: hai phan dau (FOODS_3)."""
    if unit not in ("category", "department"):
        raise ValueError(f"agent_unit khong hop le cho nhom: {unit}")
    k = 1 if unit == "category" else 2
    nhan = ["_".join(str(s).split("_")[:k]) for s in top_items]
    ten = sorted(set(nhan))
    return np.array([ten.index(n) for n in nhan], dtype=np.int64), ten


class GroupedAgentEnv:
    """Boc MultiWarehouseInventoryEnv: tac tu = (kho, nhom). Thuoc tinh khong dinh nghia
    o day (mean_demand, muc_dv, val_day, ...) lay tu moi truong goc (theo cap)."""

    def __init__(self, base, groups, group_names=None):
        if base.lagrange_dim or base.config.get("supply_cover"):
            raise ValueError("agent_unit nhom chua ho tro lagrange_per_pair / supply_cover")
        self.base = base
        self.groups = np.asarray(groups, dtype=np.int64)
        if len(self.groups) != base.n_skus:
            raise ValueError(f"groups co {len(self.groups)} SKU, moi truong co {base.n_skus}")
        self.group_names = list(group_names or range(self.groups.max() + 1))
        G, W, S = len(self.group_names), base.n_warehouses, base.n_skus
        if G == S:      # step() phan biet hanh dong nhom / tung cap bang kich thuoc
            raise ValueError("moi nhom chi 1 SKU: dung agent_unit = pair")
        self.n_groups = G
        self.n_warehouses = W
        self.n_skus = G                       # so "don vi" moi kho (RolloutBuffer group_size)
        self.n_pairs = W * G
        self.obs_per_pair = base.obs_per_pair
        self.n_action_levels = base.n_action_levels
        # cap p = w*S + s -> tac tu w*G + nhom(s)
        self.agent_of_pair = (np.arange(W)[:, None] * G + self.groups[None, :]).reshape(-1)
        self.group_size = np.bincount(self.groups, minlength=G).astype(np.float32)
        self._dem = np.bincount(self.agent_of_pair, minlength=self.n_pairs).astype(np.float32)
        wh = base.obs_groups.get("warehouse")
        self._share_col = (wh[1] if wh and wh[1] not in base._drop_cols else None)
        self.action_space = spaces.MultiDiscrete([self.n_action_levels] * self.n_pairs)
        self.observation_space = spaces.Box(0.0, 1.0, (self.n_pairs, self.obs_per_pair), np.float32)

    def __getattr__(self, name):
        if name == "base":                    # tranh de quy khi chua gan base
            raise AttributeError(name)
        return getattr(self.base, name)

    # ------------------------------------------------------------------ #
    def mo_rong(self, action):
        """Hanh dong tac tu (n_kho*n_nhom,) -> hanh dong tung cap (n_kho*n_skus,)."""
        return np.asarray(action, dtype=np.int64)[self.agent_of_pair]

    def gop_trung_binh(self, x):
        """Trung binh khong trong so theo tac tu cua mang (n_cap, ...) -> (n_tac_tu, ...)."""
        x = np.asarray(x, dtype=np.float64)
        out = np.zeros((self.n_pairs,) + x.shape[1:])
        np.add.at(out, self.agent_of_pair, x)
        return (out / self._dem.reshape((-1,) + (1,) * (x.ndim - 1))).astype(np.float32)

    def gop_quan_sat(self, obs_pairs):
        """Quan sat cap (n_cap, 44) cua trang thai HIEN TAI cua base -> (n_tac_tu, 44)."""
        obs = self.gop_trung_binh(obs_pairs)
        if self._share_col is not None:
            b = self.base
            inv = b.inventory.reshape(b.n_warehouses, b.n_skus).astype(np.float64)
            inv_g = np.zeros((b.n_warehouses, self.n_groups))
            np.add.at(inv_g.T, self.groups, inv.T)
            tong = inv.sum(axis=1, keepdims=True)
            obs[:, self._share_col] = (inv_g / np.maximum(tong, 1e-6)
                                       * self.n_groups / 3.0).reshape(-1)
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def reset(self, seed=None, options=None):
        obs, info = self.base.reset(seed=seed, options=options)
        return self.gop_quan_sat(obs), info

    def step(self, action):
        """Nhan hanh dong nhom (n_kho*n_nhom,) hoac da mo rong ve tung cap (PPOAgent.env_action)."""
        action = np.asarray(action)
        if action.size != self.base.n_pairs:
            action = self.mo_rong(action)
        obs, reward, term, trunc, info = self.base.step(action)
        info["local_scaled_rewards_pairs"] = info["local_scaled_rewards"]
        info["local_scaled_rewards"] = self.gop_trung_binh(info["local_scaled_rewards"])
        return self.gop_quan_sat(obs), reward, term, trunc, info


def tao_moi_truong_tac_tu(env, env_cfg, data_dir):
    """agent_unit = pair (mac dinh): tra ve CHINH env. Nguoc lai boc env theo nhom lay tu
    top_items trong <data_dir>/env_config.json (cat theo sku_indices neu co)."""
    unit = (env_cfg or {}).get("agent_unit", "pair") or "pair"
    if unit not in AGENT_UNITS:
        raise ValueError(f"agent_unit khong hop le: {unit}; chon trong {AGENT_UNITS}")
    if unit == "pair":
        return env
    meta = json.loads((Path(data_dir) / "env_config.json").read_text(encoding="utf-8"))
    items = meta["top_items"]
    if env_cfg.get("sku_indices") is not None:
        items = [items[i] for i in env_cfg["sku_indices"]]
    g, ten = make_groups(items[:env.n_skus], unit)
    return GroupedAgentEnv(env, g, ten)

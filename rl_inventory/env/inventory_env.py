"""
Moi truong Gymnasium cho bai toan Quan ly Ton kho Da Kho - Da SKU.

Moi cap (kho, SKU) la mot tac tu. Suc chua tinh rieng theo cau cua tung kho;
hang moi ve vuot dung luong con trong bi tu choi luc nhap (van bi phat).
Du lieu chia 3 mien khong chong lan: train [0, split_day), val [split_day,
val_day) de chon checkpoint, test [val_day, T) de bao cao. Phan thuong chuan
hoa theo don vi chi phi rieng cua tung cap.

Tuy chon (tat mac dinh, mo hinh chinh 44 chieu): include_forecast (2 chieu du
bao tu <forecast_dir, mac dinh results>/forecast_*.npy), lagrange_per_pair (he so phat lambda_i rieng
tung cap, cap nhat bang PID), supply_cover (nguon cung chung cho moi mat hang).
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any


def load_forecast(results_dir=None):
    """Ghep du bao ba mien theo chi so ngay that -> (F, sigma):
    F (T, n_pairs, 3): du bao cau ngay t, t+1, t+2, chi dung du lieu toi t-1.
    sigma (T, n_pairs): do lech chuan sai so du bao 28 ngay truoc t."""
    d = Path(__file__).resolve().parent.parent / (results_dir or "results")   # tuong doi -> theo goc du an
    F = np.concatenate([np.load(d / f"forecast_{m}.npy") for m in ("train_oof", "val", "test")])
    return F.astype(np.float32), np.load(d / "forecast_sigma.npy").astype(np.float32)


def cot_snap(stores):
    """Cot SNAP cua tung kho trong calendar_features (0..2 = CA/TX/WI). Kho ngoai 3 bang cua M5
    (Favorita: EC_<so cua hang>) dung cot 0, noi bo du lieu do dat ngay linh luong."""
    return [{"CA": 0, "TX": 1, "WI": 2}.get(str(s).split("_")[0], 0) for s in stores]


class MultiWarehouseInventoryEnv(gym.Env):
    """Moi truong Gymnasium cho Quan ly Ton kho Da Kho - Da SKU."""

    metadata = {"render_modes": ["human"]}

    def __init__(self,
                 config: Optional[Dict[str, Any]] = None,
                 demand_data: Optional[np.ndarray] = None,
                 calendar_features: Optional[np.ndarray] = None,
                 price_per_pair: Optional[np.ndarray] = None,
                 price_series: Optional[np.ndarray] = None,
                 mode: str = "train",
                 forecast: Optional[Tuple[np.ndarray, np.ndarray]] = None):
        super().__init__()

        self.config = config or {}
        self.n_warehouses = int(self.config.get("n_warehouses", 10))
        self.n_skus       = int(self.config.get("n_skus", 50))
        # Tap con SKU (thi nghiem hold-out): cat moi mang du lieu theo truc SKU.
        self.sku_indices = self.config.get("sku_indices")
        if self.sku_indices is not None:
            idx = list(self.sku_indices)
            W = self.n_warehouses
            if demand_data is not None:
                demand_data = demand_data[:, :, idx]
            if price_per_pair is not None:
                price_per_pair = np.asarray(price_per_pair).reshape(W, -1)[:, idx]
            if price_series is not None:
                price_series = np.asarray(price_series).reshape(
                    price_series.shape[0], W, -1)[:, :, idx]
            self.n_skus = len(idx)
        self.n_pairs      = self.n_warehouses * self.n_skus
        self.mode         = mode                      # "train" | "val" | "test"

        # -- Tham so chi phi -------------------------------------------------
        self.cp_lk  = float(self.config.get("cp_lk",  1.0))    # luu kho / dv / ngay
        self.cp_th  = float(self.config.get("cp_th",  10.0))   # thieu hang / dv
        self.cp_dh  = float(self.config.get("cp_dh",  5.0))    # dat hang / lan dat
        self.pt_tk  = float(self.config.get("pt_tk",  5.0))    # phat tran kho / dv
        self.phi_dv = float(self.config.get("phi_dv", 3.0))    # he so phat muc phuc vu
        self.muc_dv = float(self.config.get("muc_dv", 0.85))   # nguong fill rate (beta)
        # lam = he so phat dang dung: hang so phi_dv, hoac mang lambda_i (lagrange_per_pair)
        self.lam = self.phi_dv
        self._lag0 = None
        self.lagrange_dim = int(bool(self.config.get("lagrange_per_pair", False)))
        pid = self.config.get("lagrange", {}) or {}
        self.lag_kp = float(pid.get("kp", 1.0))
        self.lag_ki = float(pid.get("ki", 1.0))
        self.lag_kd = float(pid.get("kd", 0.0))
        self.lag_max = float(pid.get("lambda_max", 20.0))

        self._capacity_cfg       = self.config.get("warehouse_capacity", "auto")
        self.capacity_cover_days = float(self.config.get("capacity_cover_days", 8.0))

        self.tg_giao_min = int(self.config.get("lead_time_min", 1))
        self.tg_giao_max = int(self.config.get("lead_time_max", 3))
        self.tg_giao_tb  = 0.5 * (self.tg_giao_min + self.tg_giao_max)
        self.ch_ls       = int(self.config.get("lookback", 7))
        self.do_dai_tap  = int(self.config.get("episode_length", 365))
        self.cua_so_dv   = int(self.config.get("fill_rate_window", 30))
        # split_day = ranh gioi train/val; val_day = ranh gioi val/test (thieu -> = split_day).
        self.split_day   = int(self.config.get("split_day", 1450))
        self.val_day     = int(self.config.get("val_day", self.split_day))

        self.use_relative_orders = bool(self.config.get("use_relative_orders", True))
        self.order_multipliers   = np.asarray(
            self.config.get("order_multipliers", [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]),
            dtype=np.float32)
        self.order_levels_abs = np.asarray(
            self.config.get("order_levels", [0, 10, 20, 30, 40, 50]), dtype=np.float32)
        self.n_action_levels = (len(self.order_multipliers) if self.use_relative_orders
                                else len(self.order_levels_abs))

        self.lead_time_max  = self.tg_giao_max
        self.lookback       = self.ch_ls
        self.episode_length = self.do_dai_tap

        self.demand_data       = demand_data
        self.calendar_features = calendar_features
        self.calendar_dim = calendar_features.shape[1] if calendar_features is not None else 0
        self.price_per_pair    = (np.asarray(price_per_pair, dtype=np.float32).reshape(-1)
                                  if price_per_pair is not None else None)
        # Gia theo ngay (T, n_pairs); price_per_pair la gia trung binh mien train.
        self.price_series = (np.asarray(price_series, dtype=np.float32).reshape(
                                 price_series.shape[0], -1)
                             if price_series is not None else None)
        # Tin hieu gia chi bat khi config yeu cau ro (xem config.yaml).
        self.price_signal_dim = int(
            bool(self.config.get("include_price_signal", False))
            and self.price_series is not None and self.price_per_pair is not None)

        # -- Cau trung binh tung cap, uoc luong CHI TU TAP HUAN LUYEN --------
        self.min_mean_demand = float(self.config.get("min_mean_demand", 0.05))
        if demand_data is not None:
            n_train = min(self.split_day, demand_data.shape[0])
            train_slice = demand_data[:n_train].reshape(n_train, -1)
            self.mean_demand = np.maximum(train_slice.mean(axis=0),
                                          self.min_mean_demand).astype(np.float32)
            self.std_demand = np.maximum(train_slice.std(axis=0), 1e-3).astype(np.float32)
        else:
            self.mean_demand = np.full(self.n_pairs, 10.0, dtype=np.float32)
            self.std_demand  = np.full(self.n_pairs, 3.0, dtype=np.float32)

        # Suc chua rieng cho tung kho, theo cau cua chinh kho do.
        cau_tung_kho = self.mean_demand.reshape(
            self.n_warehouses, self.n_skus).sum(axis=1)                  # (n_wh,)
        if isinstance(self._capacity_cfg, str) and self._capacity_cfg.lower() == "auto":
            self.suc_chua_kho = (cau_tung_kho * self.capacity_cover_days).astype(np.float32)
        else:
            self.suc_chua_kho = np.full(self.n_warehouses, float(self._capacity_cfg),
                                        dtype=np.float32)
        self.cau_tung_kho = cau_tung_kho.astype(np.float32)

        self.order_qty_table = self._build_order_table()
        self.order_levels = (self.order_levels_abs if not self.use_relative_orders
                             else self.order_multipliers)

        # Thang chuan hoa quan sat
        self.obs_cover_days = float(self.config.get("obs_cover_days", 20.0))
        self.inv_max = (self.mean_demand * self.obs_cover_days).astype(np.float32)

        # Don gia thieu hang rieng tung cap tu gia ban that (neu bat), nguoc lai = cp_th.
        self.use_real_price_stockout = bool(
            self.config.get("use_real_price_stockout", False))
        self.margin_ratio = float(self.config.get("margin_ratio", 0.3))
        self.cp_th_min    = float(self.config.get("cp_th_min", 0.5))
        if self.use_real_price_stockout and self.price_per_pair is not None:
            self.cp_th_pair = np.maximum(
                self.price_per_pair * self.margin_ratio, self.cp_th_min
            ).astype(np.float32)
        else:
            self.cp_th_pair = np.full(self.n_pairs, self.cp_th, dtype=np.float32)

        # Don vi chi phi tung cap de chuan hoa phan thuong = chi phi "mot ngay xau":
        # het hang ca ngay + mot lan dat. cp_dh giu mau so khac 0 o SKU gan nhu khong ban.
        self.reward_norm_pair = (self.cp_th_pair * self.mean_demand + self.cp_dh).astype(np.float32)
        self.normalize_reward_per_pair = bool(
            self.config.get("normalize_reward_per_pair", True))
        # "demand": phat SLA = phi*cp_th*mean_demand*hut (SKU ban cham bi phat nhe).
        # "normalized": phat = phi*(cp_th*mean_demand + cp_dh)*hut -> moi cap cung muc phat.
        self.service_penalty_mode = str(self.config.get("service_penalty_mode", "demand"))
        self.sla_scale = (self.cp_th * self.mean_demand
                          + (self.cp_dh if self.service_penalty_mode == "normalized" else 0.0)
                          ).astype(np.float32)
        # Khoi tao lich su cau / cua so fill rate bang du lieu that truoc start_day.
        self.warm_start_history = bool(self.config.get("warm_start_history", False))
        # "local": moi cap nhan phan thuong rieng; "global": phan thuong toan mang luoi.
        self.reward_mode = str(self.config.get("reward_mode", "local"))
        if self.reward_mode not in ("local", "global"):
            raise ValueError(f"reward_mode khong hop le: {self.reward_mode}")
        self.reward_scale = float(self.config.get("reward_scale", 1.0))

        # -- Khong gian hanh dong & quan sat ---------------------------------
        self.action_space = spaces.MultiDiscrete([self.n_action_levels] * self.n_pairs)

        # obs = ton kho(1) + ton kho+pipeline theo ngay cau(1) + lich su cau(L)
        #     + pipeline(LT) + fill_rate(1) + dac trung quy mo(1)
        #     + muc su dung kho(1) + ty trong trong kho(1) + tin hieu giam gia (0/1)
        #     + [tuy chon] + day_of_week(7) + calendar(cal_dim)
        # event_lookahead: so ngay toi su kien ke tiep (/30) va co su kien trong 7 ngay toi.
        self.event_lookahead_dim = 2 if (
            self.config.get("include_event_lookahead", False)
            and calendar_features is not None) else 0
        if self.event_lookahead_dim:
            co_su_kien = calendar_features[:, 4:8].sum(axis=1) > 0
            T_cal = len(co_su_kien)
            gap = np.full(T_cal, 60.0, dtype=np.float32)
            nxt = None
            for t in range(T_cal - 1, -1, -1):
                if co_su_kien[t]:
                    nxt = t
                gap[t] = 60.0 if nxt is None else float(nxt - t)
            self.event_gap = gap
        self.forecast_dim = 2 if self.config.get("include_forecast", False) else 0
        if self.forecast_dim:
            self.forecast, self.forecast_sigma = forecast or load_forecast(self.config.get("forecast_dir"))
            if demand_data is not None and len(self.forecast) != demand_data.shape[0]:
                raise ValueError(f"Du bao co {len(self.forecast)} ngay, du lieu co {demand_data.shape[0]}: "
                                 "sai forecast_dir?")
        # Nguon cung chung: san luong ngay moi mat hang gioi han tren toan mang, thieu thi
        # chia theo ty le don. supply_hide_obs giu 44 chieu de danh gia zero-shot mo hinh chinh.
        self.supply_cover = self.config.get("supply_cover")
        self.supply_dim = 1 if self.supply_cover and not self.config.get("supply_hide_obs", False) else 0
        self.obs_per_pair = (1 + 1 + self.lookback + self.lead_time_max
                             + 1 + 1 + 1 + 1 + self.price_signal_dim
                             + self.event_lookahead_dim + self.forecast_dim
                             + self.lagrange_dim + self.supply_dim + 7 + self.calendar_dim)
        # Vi tri tung nhom dac trung (cho obs_drop va scripts/policy_behavior.py).
        L, LT, c = self.lookback, self.lead_time_max, 0
        self.obs_groups = {}
        for ten, n in [("inventory", 2), ("demand_history", L), ("pipeline", LT),
                       ("fill_rate", 1), ("scale", 1), ("warehouse", 2),
                       ("price", self.price_signal_dim),
                       ("event_lookahead", self.event_lookahead_dim),
                       ("forecast", self.forecast_dim), ("lagrange", self.lagrange_dim),
                       ("supply", self.supply_dim)]:
            if n:
                self.obs_groups[ten] = list(range(c, c + n))
            c += n
        self.obs_groups["calendar"] = list(range(c, self.obs_per_pair))
        # Ablation: dat = 0 mot so nhom dac trung ma khong doi kich thuoc mang.
        self.obs_drop = list(self.config.get("obs_drop", []) or [])
        bad = [g for g in self.obs_drop if g not in self.obs_groups]
        if bad:
            raise ValueError(f"obs_drop khong hop le: {bad}; chon trong {list(self.obs_groups)}")
        self._drop_cols = sorted(c for g in self.obs_drop for c in self.obs_groups[g])
        # Moi kho chi giu co SNAP cua bang minh (calendar cot 0..2 = snap_CA/TX/WI).
        self._snap_mask = None
        stores = self.config.get("warehouse_stores")
        if stores and self.calendar_dim:
            if len(stores) != self.n_warehouses:
                raise ValueError(f"warehouse_stores co {len(stores)} kho, "
                                 f"can {self.n_warehouses}")
            mask = np.eye(3, dtype=np.float32)[cot_snap(stores)]
            self._snap_mask = np.repeat(mask, self.n_skus, axis=0)
            c0 = self.obs_groups["calendar"][0] + 7          # sau 7 chieu thu
            self._snap_cols = slice(c0, c0 + 3)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.n_pairs, self.obs_per_pair), dtype=np.float32)

        self.scale_feat = np.clip(
            np.log1p(self.mean_demand) / np.log1p(150.0), 0.0, 1.0).astype(np.float32)
        self.nguon_cung = (self.supply_cover * self.mean_demand.reshape(
            self.n_warehouses, self.n_skus).sum(axis=0) if self.supply_cover else None)
        self.ty_le_cung = np.ones(self.n_skus, dtype=np.float32)
        # Dut gay chuoi cung ung (chi dung khi danh gia, giu nguyen so chieu quan sat), theo ngay
        # that [tu_ngay, tu_ngay + so_ngay): ty_le_giao < 1 -> nha cung cap chi giao phan do cua moi
        # don, phan con lai bi huy; ngung_giao -> hang dang tren duong dung lai, khong ve kho.
        self.gian_doan = self.config.get("gian_doan")

        # Danh gia tren toan bo mien test [val_day, T); chi thoi gian giao hang ngau nhien.
        self.test_full_horizon = bool(self.config.get("test_full_horizon", False))
        if self.test_full_horizon and mode == "test" and demand_data is not None:
            self.do_dai_tap = self.episode_length = int(demand_data.shape[0] - self.val_day)

        self.current_step = 0
        self.inventory = None
        self.pipeline_orders = None

    # ------------------------------------------------------------------ #
    def _build_order_table(self) -> np.ndarray:
        """Bang luong dat hang (n_pairs, n_levels), tang nghiem ngat.

        Muc 0 luon bang 0 (khong dat hang). Cac muc con lai lam tron len va ep
        tang it nhat 1 don vi so voi muc truoc, de khong bao gio co hai hanh
        dong cho cung mot ket qua.
        """
        if not self.use_relative_orders:
            return np.tile(self.order_levels_abs,
                           (self.n_pairs, 1)).astype(np.float32)

        raw = (self.order_multipliers[None, :] *
               self.mean_demand[:, None] * self.tg_giao_tb)
        tbl = np.ceil(raw).astype(np.float32)
        tbl[:, 0] = 0.0
        for k in range(1, tbl.shape[1]):
            tbl[:, k] = np.maximum(tbl[:, k], tbl[:, k - 1] + 1.0)
        tbl[:, 0] = 0.0
        return tbl

    def action_to_qty(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.int64)
        return self.order_qty_table[np.arange(self.n_pairs), action]

    def qty_to_action(self, target_qty: np.ndarray) -> np.ndarray:
        diffs = np.abs(self.order_qty_table -
                       np.asarray(target_qty, dtype=np.float32)[:, None])
        return np.argmin(diffs, axis=1).astype(np.int64)

    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None,
              options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        he_so_bd = float(self.config.get("initial_cover_days", 3.0))
        self.inventory = np.round(self.mean_demand * he_so_bd).astype(np.float32)

        self.pipeline_orders    = np.zeros((self.lead_time_max, self.n_pairs), dtype=np.float32)
        self.ty_le_cung = np.ones(self.n_skus, dtype=np.float32)
        self.demand_history     = np.zeros((self.lookback, self.n_pairs), dtype=np.float32)
        self.demand_fr_window   = np.zeros((self.cua_so_dv, self.n_pairs), dtype=np.float32)
        self.stockout_fr_window = np.zeros((self.cua_so_dv, self.n_pairs), dtype=np.float32)
        self.fill_rate_per_pair = np.ones(self.n_pairs, dtype=np.float32)
        if self.lagrange_dim:
            # Mien train giu lambda qua cac tap; val/test xuat phat lai tu gia tri da hoc.
            if self._lag0 is None:
                self.set_lagrange((np.full(self.n_pairs, self.phi_dv),
                                   np.full(self.n_pairs, self.phi_dv / self.lag_ki),
                                   np.zeros(self.n_pairs)))
            elif self.mode != "train":
                self.set_lagrange(self._lag0)

        if self.demand_data is not None:
            T = self.demand_data.shape[0]
            L = self.do_dai_tap
            # Episode luon nam gon trong mien cua no.
            if self.mode == "test":
                lo = self.val_day
                hi = max(T - L, lo + 1)
            elif self.mode == "val":
                lo = self.split_day
                hi = max(self.val_day - L, lo + 1)
            else:
                lo = 0
                hi = max(self.split_day - L, 1)
            self.start_day = int(self.np_random.integers(lo, hi))
        else:
            self.start_day = 0
        if options and options.get("start_day") is not None:
            self.start_day = int(options["start_day"])

        if self.warm_start_history and self.demand_data is not None:
            L, W, s0 = self.lookback, self.cua_so_dv, self.start_day
            flat = self.demand_data.reshape(self.demand_data.shape[0], -1)
            if s0 >= L:
                self.demand_history = flat[s0 - L:s0].astype(np.float32).copy()
            if s0 >= W:
                self.demand_fr_window = flat[s0 - W:s0].astype(np.float32).copy()

        self.current_step = 0
        return self._get_observation(), {}

    # ------------------------------------------------------------------ #
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.int64)

        # -- B1: Hanh dong -> luong dat hang --------------------------------
        order_qty = self.action_to_qty(action).astype(np.float32)
        don_yeu_cau = float(order_qty.sum())
        if self.nguon_cung is not None:
            don = order_qty.reshape(self.n_warehouses, self.n_skus)
            self.ty_le_cung = np.minimum(self.nguon_cung / np.maximum(don.sum(axis=0), 1e-6),
                                         1.0).astype(np.float32)
            order_qty = (don * self.ty_le_cung).reshape(-1)
        dut_gay = self._dang_dut_gay()
        if dut_gay:
            order_qty = order_qty * float(self.gian_doan.get("ty_le_giao", 1.0))
        ngung_giao = dut_gay and bool(self.gian_doan.get("ngung_giao", False))

        # -- B2: Nhan hang tu pipeline --------------------------------------
        hang_ve = (np.zeros(self.n_pairs, dtype=np.float32) if ngung_giao
                   else self.pipeline_orders[0].copy())

        # Chi tu choi phan hang moi vuot dung luong con trong; ton kho cu khong bi giam.
        inv_before_wh = self.inventory.reshape(self.n_warehouses, self.n_skus)
        incoming_wh   = hang_ve.reshape(self.n_warehouses, self.n_skus)

        used_capacity = inv_before_wh.sum(axis=1)
        free_capacity = np.maximum(self.suc_chua_kho - used_capacity, 0.0)
        incoming_total = incoming_wh.sum(axis=1)

        accept_ratio = np.ones(self.n_warehouses, dtype=np.float32)
        vuot_kho = incoming_total > free_capacity
        accept_ratio[vuot_kho] = (free_capacity[vuot_kho]
                                  / np.maximum(incoming_total[vuot_kho], 1e-6))

        accepted_wh = incoming_wh * accept_ratio[:, None]
        rejected_wh = incoming_wh - accepted_wh

        self.inventory = (inv_before_wh + accepted_wh).reshape(-1).astype(np.float32)
        overflow = rejected_wh.reshape(-1).astype(np.float32)

        # -- B3: Dich pipeline, ghi don hang moi (ngung giao: hang dung yen) -
        if not ngung_giao:
            self.pipeline_orders = np.roll(self.pipeline_orders, shift=-1, axis=0)
            self.pipeline_orders[-1] = 0.0
        lead_times = self.np_random.integers(
            self.tg_giao_min, self.tg_giao_max + 1, size=self.n_pairs)
        np.add.at(self.pipeline_orders,
                  (lead_times - 1, np.arange(self.n_pairs)), order_qty)

        # -- B4: Cau phat sinh, ban hang ------------------------------------
        if self.demand_data is not None:
            day_idx = min(self.start_day + self.current_step,
                          self.demand_data.shape[0] - 1)
            demand = self.demand_data[day_idx].reshape(-1).astype(np.float32)
        else:
            demand = self.np_random.poisson(lam=self.mean_demand).astype(np.float32)

        sold     = np.minimum(self.inventory, demand)
        stockout = demand - sold
        self.inventory = self.inventory - sold

        # -- B5: Cap nhat lich su -------------------------------------------
        self.demand_history = np.roll(self.demand_history, shift=-1, axis=0)
        self.demand_history[-1] = demand

        self.demand_fr_window = np.roll(self.demand_fr_window, shift=-1, axis=0)
        self.demand_fr_window[-1] = demand
        self.stockout_fr_window = np.roll(self.stockout_fr_window, shift=-1, axis=0)
        self.stockout_fr_window[-1] = stockout

        tong_nc = self.demand_fr_window.sum(axis=0)
        tong_th = self.stockout_fr_window.sum(axis=0)
        self.fill_rate_per_pair = np.where(
            tong_nc > 1e-6, 1.0 - tong_th / np.maximum(tong_nc, 1e-6), 1.0
        ).astype(np.float32)

        # PID tren fill rate cua so (fill tung ngay khong xac dinh khi cau = 0);
        # chan tich phan de khong vuot lambda_max.
        if self.lagrange_dim and (self.current_step + 1) % self.cua_so_dv == 0:
            e = self.muc_dv - self.fill_rate_per_pair
            self._lag_sum = np.clip(self._lag_sum + e, 0.0, self.lag_max / self.lag_ki)
            self.lam = np.clip(self.lag_ki * self._lag_sum + self.lag_kp * e
                               + self.lag_kd * (e - self._lag_prev), 0.0, self.lag_max)
            self._lag_prev = e

        # -- B6: Reward ------------------------------------------------------
        raw_reward, local_rewards, cost_breakdown = self._calculate_reward(
            self.inventory, stockout, order_qty, overflow, self.fill_rate_per_pair)

        if self.normalize_reward_per_pair:
            local_scaled = local_rewards / (self.reward_norm_pair * self.reward_scale)
        else:
            local_scaled = local_rewards / (100.0 * self.reward_scale)
        # Phan thuong toan cuc: chia tong mau so de giu cung thang do voi phan thuong cuc bo.
        if self.reward_mode == "global":
            mau = (self.reward_norm_pair.sum() if self.normalize_reward_per_pair
                   else 100.0 * self.n_pairs) * self.reward_scale
            local_scaled = np.full(self.n_pairs, local_rewards.sum() / mau, dtype=np.float32)
        scaled_reward = float(local_scaled.mean())

        self.current_step += 1
        terminated = False
        truncated  = self.current_step >= self.episode_length

        inv_wh_end = self.inventory.reshape(self.n_warehouses, self.n_skus)
        info = {
            "demand":          float(demand.sum()),
            "demand_pairs":    demand,
            "sold":            float(sold.sum()),
            "stockout":        float(stockout.sum()),
            "stockout_pairs":  stockout,
            "overflow":        float(overflow.sum()),
            "order_qty":       float(order_qty.sum()),
            "order_qty_pairs": order_qty,
            "order_requested": don_yeu_cau,
            "n_orders":        int((order_qty > 0).sum()),
            "inventory":       float(self.inventory.sum()),
            "raw_reward":      raw_reward,
            "local_rewards":   local_rewards,
            "op_cost_pairs":   self.chi_phi_cap.copy(),
            "local_scaled_rewards": local_scaled.astype(np.float32),
            "fill_rate_mean":  float(self.fill_rate_per_pair.mean()),
            "cost_holding":         cost_breakdown["cost_holding"],
            "cost_stockout":        cost_breakdown["cost_stockout"],
            "cost_ordering":        cost_breakdown["cost_ordering"],
            "cost_overflow":        cost_breakdown["cost_overflow"],
            "cost_service_penalty": cost_breakdown["cost_service_penalty"],
            "cost_total":           sum(cost_breakdown.values()),
            "inventory_pairs": self.inventory.copy(),
            # Du lieu cap kho cho app
            "inv_wh":       inv_wh_end.sum(axis=1).astype(np.float32),
            "cap_wh":       self.suc_chua_kho.copy(),
            "util_wh":      (inv_wh_end.sum(axis=1) / self.suc_chua_kho).astype(np.float32),
            "overflow_wh":  overflow.reshape(self.n_warehouses, self.n_skus).sum(axis=1),
            "order_wh":     order_qty.reshape(self.n_warehouses, self.n_skus).sum(axis=1),
            "received_accepted": float(accepted_wh.sum()),
            "day_index":    int(min(self.start_day + self.current_step - 1,
                                    (self.demand_data.shape[0] - 1)
                                    if self.demand_data is not None else 0)),
        }
        if self.lagrange_dim:
            info["lambda_pairs"] = self.lam.copy()
        return self._get_observation(), scaled_reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    def _dang_dut_gay(self) -> bool:
        if not self.gian_doan:
            return False
        ngay = self.start_day + self.current_step
        tu = int(self.gian_doan["tu_ngay"])
        return tu <= ngay < tu + int(self.gian_doan["so_ngay"])

    def set_lagrange(self, state):
        """Dat trang thai PID (lambda, tong sai so, sai so truoc) lam diem xuat phat."""
        self._lag0 = tuple(np.array(x, dtype=np.float32) for x in state)
        self.lam, self._lag_sum, self._lag_prev = (x.copy() for x in self._lag0)

    def get_lagrange(self):
        return tuple(x.copy() for x in (self.lam, self._lag_sum, self._lag_prev))

    def _get_observation(self) -> np.ndarray:
        day_of_week = np.zeros(7, dtype=np.float32)
        if self.calendar_features is not None:
            day_idx = min(self.start_day + self.current_step,
                          len(self.calendar_features) - 1)
            cal_vec = self.calendar_features[day_idx].astype(np.float32)
            day_of_week[(self.start_day + self.current_step) % 7] = 1.0
        else:
            cal_vec = np.empty(0, dtype=np.float32)
            day_of_week[self.current_step % 7] = 1.0

        global_ctx = np.concatenate([day_of_week, cal_vec]).astype(np.float32)
        obs = np.zeros((self.n_pairs, self.obs_per_pair), dtype=np.float32)

        L  = self.lookback
        LT = self.lead_time_max
        md = self.mean_demand[:, None]

        inv_wh   = self.inventory.reshape(self.n_warehouses, self.n_skus)
        tong_kho = inv_wh.sum(axis=1, keepdims=True)
        util     = np.repeat(tong_kho / self.suc_chua_kho[:, None], self.n_skus,
                             axis=1).reshape(-1)
        share    = (inv_wh / np.maximum(tong_kho, 1e-6)).reshape(-1)

        c = 0
        # ton kho quy ve so ngay cau
        obs[:, c] = self.inventory / self.inv_max;                        c += 1
        # ton kho + pipeline (vi the ton kho) quy ve so ngay cau
        obs[:, c] = (self.inventory + self.pipeline_orders.sum(axis=0)) / self.inv_max
        c += 1
        # Lich su cau: thang log de khong bao hoa
        obs[:, c:c+L] = np.log1p(self.demand_history.T) / np.log1p(md * 10.0 + 1.0)
        c += L
        obs[:, c:c+LT] = self.pipeline_orders.T / self.inv_max[:, None];   c += LT
        obs[:, c] = self.fill_rate_per_pair;                               c += 1
        obs[:, c] = self.scale_feat;                                       c += 1
        obs[:, c] = util;                                                  c += 1
        obs[:, c] = share * self.n_skus / 3.0;                             c += 1
        # Tin hieu giam gia: 0 = gia binh thuong/tang, cang gan 1 cang giam sau.
        if self.price_signal_dim:
            day_idx = min(self.start_day + self.current_step,
                          len(self.price_series) - 1)
            gia_hom_nay = self.price_series[day_idx]
            ty_le_gia = gia_hom_nay / np.maximum(self.price_per_pair, 1e-6)
            obs[:, c] = np.clip(1.0 - ty_le_gia, 0.0, 1.0);                c += 1
        if self.event_lookahead_dim:
            d = min(self.start_day + self.current_step, len(self.event_gap) - 1)
            obs[:, c] = min(self.event_gap[d] / 30.0, 1.0)
            obs[:, c + 1] = float(self.event_gap[d] <= 7)
            c += 2
        if self.forecast_dim:
            d = min(self.start_day + self.current_step, len(self.forecast) - 1)
            thang = np.log1p(self.mean_demand * 10.0 + 1.0)
            obs[:, c] = np.log1p(self.forecast[d].mean(axis=1)) / thang
            obs[:, c + 1] = np.log1p(self.forecast_sigma[d]) / thang
            c += 2
        if self.lagrange_dim:
            obs[:, c] = self.lam / self.lag_max
            c += 1
        if self.supply_dim:
            obs[:, c] = np.tile(self.ty_le_cung, self.n_warehouses)
            c += 1
        obs[:, c:] = global_ctx[None, :]
        if self._snap_mask is not None:
            obs[:, self._snap_cols] *= self._snap_mask
        if self._drop_cols:
            obs[:, self._drop_cols] = 0.0

        return np.clip(obs, 0.0, 1.0)

    # ------------------------------------------------------------------ #
    def _calculate_reward(self, tk, th, sl_dh, tran, fill_rate):
        """Ham thuong phan ra cuc bo cho tung cap kho-SKU (don vi tien goc).

        Chi phi thieu hang dung cp_th_pair (gia ban that neu bat). Phat SLA dung
        hang so cp_th co dinh: muc tieu fill rate la quy dinh quan tri, khong ty
        le theo gia SKU.
        """
        chi_phi_lk = self.cp_lk * tk
        chi_phi_th = self.cp_th_pair * th
        chi_phi_dh = self.cp_dh * (sl_dh > 0)
        phi_tran   = self.pt_tk * tran

        shortfall   = np.maximum(0.0, self.muc_dv - fill_rate)
        phi_phat_dv = self.lam * shortfall * self.sla_scale

        self.chi_phi_cap = chi_phi_lk + chi_phi_th + chi_phi_dh + phi_tran
        R_local = -(self.chi_phi_cap + phi_phat_dv)

        breakdown = {
            "cost_holding":         float(np.sum(chi_phi_lk)),
            "cost_stockout":        float(np.sum(chi_phi_th)),
            "cost_ordering":        float(np.sum(chi_phi_dh)),
            "cost_overflow":        float(np.sum(phi_tran)),
            "cost_service_penalty": float(np.sum(phi_phat_dv)),
        }
        return float(np.sum(R_local)), R_local.astype(np.float32), breakdown

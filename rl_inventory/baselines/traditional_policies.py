"""
baselines/traditional_policies.py
=================================
Ba chinh sach ton kho co dien dung lam moc so sanh.

  1. EOQ         (Harris, 1913)
  2. (s, S)      (Scarf, 1960)
  3. Newsvendor  (Arrow, Harris & Marschak, 1951)

Luong dat hang duoc luong tu hoa qua env.qty_to_action() (bang muc dat hang
phu thuoc tung cap). Moi tham so deu tinh chinh duoc bang scripts/tune_baselines.py.

Giao dien chung:
    policy.get_action(env_state) -> np.ndarray (n_pairs,) chi so hanh dong
trong do env_state phai chua: inventory, demand_history, pipeline_orders,
qty_to_action (callable), mean_demand.

Bo sung de so sanh cung thong tin voi IPPO:
  CapacityAwareSs: (s,S) biet suc chua kho, cat don khi vuot phan con trong.
  ForecastNewsvendor: order-up-to theo du bao ngoai (du bao roi toi uu).
  BaseStockActions: RL chon he so an toan z thay vi muc dat hang.
"""

import numpy as np
from scipy import stats
from typing import Dict, Any, Optional


class BasePolicy:
    """Lop co so cho cac chinh sach baseline."""

    def __init__(self, n_pairs: int):
        self.n_pairs = n_pairs

    @staticmethod
    def _stats(env_state: Dict[str, Any]):
        """Uoc luong cau trung binh / do lech chuan tu cua so lich su."""
        dh = env_state["demand_history"]                     # (lookback, n_pairs)
        mean_d = np.mean(dh, axis=0)
        std_d  = np.std(dh, axis=0)
        # Khi cua so lich su con rong (dau episode), lui ve mean_demand da uoc
        # luong tu du lieu huan luyen thay vi de bang 0.
        fallback = env_state.get("mean_demand")
        if fallback is not None:
            mean_d = np.where(mean_d > 1e-6, mean_d, fallback)
        mean_d = np.maximum(mean_d, 1e-6)
        std_d  = np.maximum(std_d, 1e-6)
        return mean_d, std_d

    def get_action(self, env_state: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError


class EOQPolicy(BasePolicy):
    """
    EOQ (Harris, 1913):  Q* = sqrt(2 * D * K / h)

    Dat hang khi vi the ton kho xuong duoi diem dat lai ROP = mu_L.
    Tham so tinh chinh: q_factor (he so nhan Q*), lead_time (gia dinh).
    """

    def __init__(self, n_pairs: int, ordering_cost: float = 50.0,
                 holding_cost: float = 1.0, lead_time: float = 2.0,
                 q_factor: float = 1.0, **kwargs):
        super().__init__(n_pairs)
        self.K = ordering_cost
        self.h = holding_cost
        self.lead_time = lead_time
        self.q_factor = q_factor

    def get_action(self, env_state: Dict[str, Any]) -> np.ndarray:
        mean_d, _ = self._stats(env_state)
        inv_pos = env_state["inventory"] + env_state["pipeline_orders"].sum(axis=0)

        eoq = self.q_factor * np.sqrt(2.0 * mean_d * self.K / self.h)
        rop = mean_d * self.lead_time
        target = np.where(inv_pos <= rop, eoq, 0.0)
        return env_state["qty_to_action"](target)


class SsPolicy(BasePolicy):
    """
    Chinh sach (s, S) (Scarf, 1960).

        s = mu_L + z * sigma_L
        S = s + q_factor * EOQ
        Neu vi the ton kho <= s: dat S - vi the ton kho, nguoc lai khong dat.

    Tham so tinh chinh: service_level (qua z), lead_time, q_factor.
    """

    def __init__(self, n_pairs: int, service_level: float = 0.90,
                 lead_time: float = 2.0, q_factor: float = 1.0,
                 ordering_cost: float = 50.0, holding_cost: float = 1.0, **kwargs):
        super().__init__(n_pairs)
        self.service_level = service_level
        self.lead_time = lead_time
        self.q_factor = q_factor
        self.K = ordering_cost
        self.h = holding_cost
        self.z = stats.norm.ppf(service_level)

    def _order_qty(self, env_state: Dict[str, Any]) -> np.ndarray:
        mean_d, std_d = self._stats(env_state)
        inv_pos = env_state["inventory"] + env_state["pipeline_orders"].sum(axis=0)

        mu_L    = mean_d * self.lead_time
        sigma_L = std_d * np.sqrt(self.lead_time)
        s = mu_L + self.z * sigma_L

        eoq = self.q_factor * np.sqrt(2.0 * mean_d * self.K / self.h)
        S = s + eoq

        return np.where(inv_pos <= s, np.maximum(0.0, S - inv_pos), 0.0)

    def get_action(self, env_state: Dict[str, Any]) -> np.ndarray:
        return env_state["qty_to_action"](self._order_qty(env_state))


def cat_theo_suc_chua(q: np.ndarray, env_state: Dict[str, Any], kappa: float) -> np.ndarray:
    """Co ty le phan don cua moi kho khi tong don vuot phan con trong
    kappa * suc_chua - (ton kho + hang dang ve) cua kho do."""
    shape = (env_state["n_warehouses"], env_state["n_skus"])
    q = q.reshape(shape)
    vi_the = env_state["inventory"] + env_state["pipeline_orders"].sum(axis=0)
    room = kappa * env_state["suc_chua_kho"] - vi_the.reshape(shape).sum(axis=1)
    he_so = np.clip(room / np.maximum(q.sum(axis=1), 1e-9), 0.0, 1.0)
    return (q * he_so[:, None]).reshape(-1)


class CapacityAwareSs(SsPolicy):
    """(s,S) biet suc chua: cat don theo cho trong cua kho (cat_theo_suc_chua)."""

    def __init__(self, n_pairs: int, kappa: float = 1.0, **kwargs):
        super().__init__(n_pairs, **kwargs)
        self.kappa = kappa

    def get_action(self, env_state: Dict[str, Any]) -> np.ndarray:
        return env_state["qty_to_action"](
            cat_theo_suc_chua(self._order_qty(env_state), env_state, self.kappa))


class NewsvendorPolicy(BasePolicy):
    """
    Mo hinh Newsvendor (Arrow, Harris & Marschak, 1951).

        Critical ratio CR = p / (p + h)
        S* = mu_L + z_CR * sigma_L

    LUU Y LY THUYET: CR tuong ung voi CYCLE SERVICE LEVEL (alpha), khong phai
    fill rate (beta). Voi p = 10, h = 1 thi CR = 10/11 ~ 0.909 la xac suat
    khong het hang trong mot chu ky, khong the so sanh truc tiep voi nguong
    fill rate muc_dv = 0.85.

    Tham so tinh chinh: cr_override (thay CR ly thuyet), lead_time.
    """

    def __init__(self, n_pairs: int, holding_cost: float = 1.0,
                 stockout_cost: float = 10.0, lead_time: float = 2.0,
                 cr_override: Optional[float] = None, **kwargs):
        super().__init__(n_pairs)
        self.h = holding_cost
        self.p = stockout_cost
        self.lead_time = lead_time
        cr = cr_override if cr_override is not None else self.p / (self.p + self.h)
        # Cho phep CR la mang theo tung cap (baseline tinh chinh theo nhom quy mo cau)
        self.critical_ratio = np.clip(np.asarray(cr, dtype=float), 0.01, 0.999)
        self.z_cr = stats.norm.ppf(self.critical_ratio)

    def get_action(self, env_state: Dict[str, Any]) -> np.ndarray:
        mean_d, std_d = self._stats(env_state)
        inv_pos = env_state["inventory"] + env_state["pipeline_orders"].sum(axis=0)

        mu_L    = mean_d * self.lead_time
        sigma_L = std_d * np.sqrt(self.lead_time)
        S_star = mu_L + self.z_cr * sigma_L

        target = np.maximum(0.0, S_star - inv_pos)
        return env_state["qty_to_action"](target)


class ForecastNewsvendor(BasePolicy):
    """
    Du bao roi toi uu: S = mu_{L+1} + z * sigma * sqrt(L+1), voi mu_{L+1} la
    tong du bao L+1 ngay (ngay ngoai 3 ngay du bao lay gia tri ngay thu 3).

    forecast (T, n_pairs, 3) va sigma (T, n_pairs) tra theo env_state["day"];
    sigma la sai so du bao truot 28 ngay nen khong dung du lieu tu ngay t.
    Tham so tinh chinh: cr_override (qua z), lead_time.
    """

    def __init__(self, n_pairs: int, forecast: np.ndarray, sigma: np.ndarray,
                 cr_override: float = 0.9, lead_time: float = 2.0, **kwargs):
        super().__init__(n_pairs)
        self.forecast, self.sigma = forecast, sigma
        self.so_ngay = int(round(lead_time)) + 1
        self.z = stats.norm.ppf(np.clip(cr_override, 0.01, 0.999))

    def _order_qty(self, env_state: Dict[str, Any]) -> np.ndarray:
        t = min(env_state["day"], len(self.forecast) - 1)
        f, n = self.forecast[t], self.so_ngay
        mu = f[:, :min(n, 3)].sum(axis=1) + max(n - 3, 0) * f[:, 2]
        S = mu + self.z * self.sigma[t] * np.sqrt(n)
        inv_pos = env_state["inventory"] + env_state["pipeline_orders"].sum(axis=0)
        return np.maximum(0.0, S - inv_pos)

    def get_action(self, env_state: Dict[str, Any]) -> np.ndarray:
        return env_state["qty_to_action"](self._order_qty(env_state))


class CapacityAwareForecastNewsvendor(ForecastNewsvendor):
    """Du bao roi toi uu co biet suc chua: lenh dat cua Newsvendor du bao bi cat theo
    cho trong cua kho nhu (s,S) biet suc chua. Doi chung cung loai thong tin voi
    IPPO ket hop du bao khi kho chat (du bao + trang thai kho)."""

    def __init__(self, n_pairs: int, kappa: float = 1.0, **kwargs):
        super().__init__(n_pairs, **kwargs)
        self.kappa = kappa

    def get_action(self, env_state: Dict[str, Any]) -> np.ndarray:
        return env_state["qty_to_action"](
            cat_theo_suc_chua(self._order_qty(env_state), env_state, self.kappa))


# --------------------------------------------------------------------------- #
# Tien ich dung chung cho evaluate.py va tune_baselines.py
# --------------------------------------------------------------------------- #
def build_env_state(env) -> Dict[str, Any]:
    """Dong goi trang thai moi truong theo dung giao dien ma baseline can."""
    return {
        "inventory":       env.inventory.copy(),
        "demand_history":  env.demand_history.copy(),
        "pipeline_orders": env.pipeline_orders.copy(),
        "mean_demand":     env.mean_demand.copy(),
        "qty_to_action":   env.qty_to_action,
        "suc_chua_kho":    env.suc_chua_kho,
        "n_skus":          env.n_skus,
        "n_warehouses":    env.n_warehouses,
        "day":             env.start_day + env.current_step,
    }


class BaseStockActions:
    """Hanh dong cua tac tu la chi so trong z_levels; dung lai dung logic
    SsPolicy de doi z thanh muc dat that. q_factor = 0: order-up-to thuan tuy.
    du_bao=True (he so an toan tren nen du bao): dung logic ForecastNewsvendor, can env.include_forecast.
    kappa: cat don theo cho trong cua kho nhu cac doi chung "biet suc chua" (cat_theo_suc_chua)."""

    def __init__(self, n_pairs: int, z_levels, lead_time: float = 3.0,
                 q_factor: float = 0.0, ordering_cost: float = 5.0, holding_cost: float = 1.0,
                 du_bao: bool = False, kappa: Optional[float] = None):
        self.z_levels = np.asarray(z_levels, dtype=float)
        self.lead_time = lead_time
        self.kappa = kappa
        kw = dict(lead_time=lead_time, q_factor=q_factor, ordering_cost=ordering_cost, holding_cost=holding_cost)
        self.pol = (None if du_bao else CapacityAwareSs(n_pairs, kappa=kappa, **kw) if kappa
                    else SsPolicy(n_pairs, **kw))

    def __call__(self, z_idx: np.ndarray, env) -> np.ndarray:
        if self.pol is None:
            kw = dict(forecast=env.forecast, sigma=env.forecast_sigma, lead_time=self.lead_time)
            self.pol = (CapacityAwareForecastNewsvendor(env.n_pairs, kappa=self.kappa, **kw) if self.kappa
                        else ForecastNewsvendor(env.n_pairs, **kw))
        self.pol.z = self.z_levels[np.asarray(z_idx)]
        return self.pol.get_action(build_env_state(env))


# --------------------------------------------------------------------------- #
# Baseline tinh chinh THEO NHOM QUY MO CAU: moi nhom co bo tham so rieng.
# Moi tham so (service_level, q_factor, lead_time, cr_override) deu nhan duoc
# mang (n_pairs,), nen chi can "trai" tham so cua nhom ra tung cap.
# --------------------------------------------------------------------------- #
DEMAND_GROUP_EDGES = [0.5, 2.0, 10.0]       # nguong cau TB/ngay (mien train)
DEMAND_GROUP_NAMES = ["Rất thấp (<0,5)", "Thấp (0,5-2)", "Trung bình (2-10)", "Cao (>=10)"]


def demand_group_index(mean_demand) -> np.ndarray:
    """Chi so nhom (0..3) cua tung cap theo cau trung binh."""
    return np.digitize(np.asarray(mean_demand), DEMAND_GROUP_EDGES)


def expand_group_params(params_by_group: Dict[str, Dict[str, float]],
                        group_idx: np.ndarray) -> Dict[str, np.ndarray]:
    """{'0': {...}, '1': {...}, ...} -> {ten_tham_so: mang (n_pairs,)}."""
    keys = set().union(*[p.keys() for p in params_by_group.values()])
    return {k: np.array([params_by_group[str(g)][k] for g in group_idx], dtype=float)
            for k in keys}


POLICY_REGISTRY = {
    "EOQ": EOQPolicy,
    "(s,S)": SsPolicy,
    "Newsvendor": NewsvendorPolicy,
    "(s,S) biết sức chứa": CapacityAwareSs,
    "Newsvendor dự báo": ForecastNewsvendor,
    "Newsvendor dự báo biết sức chứa": CapacityAwareForecastNewsvendor,
}
NV_DB_K = "Newsvendor dự báo biết sức chứa"


def doc_tham_so(results_dir) -> Dict[str, Dict[str, Any]]:
    """Tham so baseline da tinh chinh: baseline_params.json, cong them
    baseline_params_bo_sung.json (baseline them o dot cai tien, tinh chinh rieng
    de khong phai tinh chinh lai va danh gia lai moi thu da co)."""
    import json
    from pathlib import Path
    out = {}
    for ten in ("baseline_params.json", "baseline_params_bo_sung.json"):
        p = Path(results_dir) / ten
        if p.exists():
            out.update(json.loads(p.read_text(encoding="utf-8")))
    return out

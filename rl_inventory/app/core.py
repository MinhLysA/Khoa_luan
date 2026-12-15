"""
app/core.py
===========
Lõi của demo: nạp dữ liệu rút gọn (app/demo_data/ cho M5, app/demo_data/favorita/ cho
Favorita), mô hình IPPO và các baseline, chạy mô phỏng INFERENCE trên miền test; đọc số
liệu báo cáo từ results/. Bộ dữ liệu đang xem nằm ở st.session_state["bo"] (mặc định M5).
Không có đường code nào gọi huấn luyện.
"""
import sys
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
DEMO = APP / "demo_data"
RESULTS = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.inventory_env import MultiWarehouseInventoryEnv
from scripts.common import make_policies

# Màu nét vẽ plotly: tông trung bình, đọc được trên cả theme sáng và tối.
# TEAL (tên cũ) = màu nhấn của IPPO; ORANGE = chính sách đang so / cảnh báo; GREY = baseline; INK = đường mốc.
TEAL, ORANGE, GREY, INK = "#4361F5", "#EF8A3C", "#AEB6C8", "#8A93A8"
SHADE, ORANGE_SHADE = "rgba(138,147,168,.16)", "rgba(239,138,60,.14)"
# Màu cho HTML: biến CSS định nghĩa trong CSS bên dưới, tự đổi theo theme sáng/tối
MUTED, BORDER, TEAL_SOFT, ORANGE_SOFT = "var(--muted)", "var(--line)", "var(--accent-soft)", "var(--warn-soft)"
# Mỗi bộ dữ liệu: gói demo, thư mục kết quả, ngày sốc mặc định (--shock_start của
# scripts/regime_analysis.py), tên file kết quả (None = chưa chạy cho bộ này) và có giá bán thật không.
BO = {
    "m5": dict(ten="Walmart · Mỹ", dir=DEMO, res=RESULTS, soc=1650, gia=True, soc_that=None,
               kq=dict(summary="summary_main_s42.json", multiseed="multiseed_main.json",
                       du_bao="multiseed_forecast_safety.json", cung_muc="same_service_main_s42.json",
                       quy_mo="scale_group_v2_main.json", phan_thuong="rq3_multiseed.json",
                       soc="regime_analysis_main.json")),
    "fav": dict(ten="Favorita · Ecuador", dir=DEMO / "favorita", res=RESULTS / "favorita", soc=1386,
                gia=False, soc_that="trận động đất",
                kq=dict(summary="summary_fav_s42.json", multiseed="multiseed_fav.json",
                        du_bao="multiseed_fav_fs.json", cung_muc="same_service_fav_s42.json",
                        quy_mo=None, phan_thuong=None, soc="regime_analysis_fav_s42.json")),
}


def bo() -> str:
    """Khóa bộ dữ liệu đang xem (ngoài phiên Streamlit, vd khi chạy test: M5)."""
    try:
        b = st.session_state.get("bo", "m5")
    except Exception:
        b = "m5"
    return b if b in BO else "m5"


def bo_info() -> dict:
    return BO[bo()]


def nganh(meta) -> list:
    """Các ngành hàng của bộ dữ liệu (phần trước dấu _ của mã mặt hàng)."""
    return sorted({s.split("_")[0] for s in meta["skus"]})


COST_PARTS = [("holding_cost", "Lưu kho"), ("stockout_cost", "Thiếu hàng"),
              ("ordering_cost", "Đặt hàng"), ("overflow_cost", "Tràn kho")]
WEEKDAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"]
# 20 chiều lịch, đúng bố cục scripts/data_preprocessing.generate_calendar_features
CALENDAR_NAMES = (["SNAP CA (0/1)", "SNAP TX (0/1)", "SNAP WI (0/1)", "Không có sự kiện (0/1)",
                   "Sự kiện thể thao (0/1)", "Sự kiện văn hóa (0/1)", "Ngày lễ quốc gia (0/1)",
                   "Ngày lễ tôn giáo (0/1)"] + [f"Tháng {m} (0/1)" for m in range(1, 13)])
ROLE = {"inventory": "Thông tin trạng thái", "demand_history": "Thông tin trạng thái",
        "pipeline": "Thông tin trạng thái", "fill_rate": "Thông tin trạng thái",
        "scale": "Thông tin trạng thái", "warehouse": "Tín hiệu cấp kho",
        "price": "Tín hiệu giá", "event_lookahead": "Tín hiệu lịch",
        "calendar": "Tín hiệu lịch"}


# --------------------------------------------------------------------------- #
# Dữ liệu demo, mô hình, mô phỏng
# --------------------------------------------------------------------------- #
@st.cache_resource
def _load_demo(b: str):
    d = BO[b]["dir"]
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    with np.load(d / "demo.npz") as z:
        return meta, {k: z[k] for k in z.files}


def load_demo():
    """(meta, arrays) của bộ dữ liệu đang xem - do scripts/build_demo_data.py tạo."""
    return _load_demo(bo())


def make_env(meta, arr) -> MultiWarehouseInventoryEnv:
    """Dựng lại môi trường gốc từ dữ liệu rút gọn.

    Env tra dữ liệu theo CHỈ SỐ NGÀY TUYỆT ĐỐI và tự ước lượng mean_demand từ
    demand[:split_day], nên ta dựng mảng đủ dài: miền test đặt đúng vị trí, miền
    train là các dòng hằng số = mean_demand gốc. Để float64 thì trung bình cộng
    lại ĐÚNG TỪNG BIT -> sức chứa, bảng đặt hàng, thang chuẩn hóa obs giống hệt
    lúc đánh giá (tests/test_demo.py kiểm tra)."""
    e = meta["env"]
    W, S, T, v0 = e["n_warehouses"], e["n_skus"], meta["n_days_total"], meta["val_day"]
    demand = np.zeros((T, W, S))
    demand[:e["split_day"]] = arr["mean_demand"].reshape(W, S)
    demand[v0:] = arr["demand"]
    cal = np.zeros((T, arr["calendar"].shape[1]), np.float32)
    cal[v0:] = arr["calendar"]
    price = np.zeros((T, W, S), np.float32)
    price[v0:] = arr["price"]
    return MultiWarehouseInventoryEnv(e, demand, cal, arr["price_per_pair"], price, mode="test")


@st.cache_resource
def _base_env(b: str) -> MultiWarehouseInventoryEnv:
    return make_env(*_load_demo(b))


def base_env() -> MultiWarehouseInventoryEnv:
    """Một env chỉ để tra hằng số (sức chứa, bảng đặt hàng, nhóm obs) - không step."""
    return _base_env(bo())


@st.cache_resource
def _load_policies(b: str):
    meta, _ = _load_demo(b)
    d = BO[b]["dir"]
    cfg = {"env": meta["env"], "ppo": meta["ppo"], "paths": {"results_dir": str(d.relative_to(ROOT))}}
    return make_policies(cfg, _base_env(b), str((d / "best_model.pth").relative_to(ROOT)),
                         include_iso=False, include_group=False, du_bao=False)


def load_policies():
    """Tên -> action_fn(obs, env): IPPO (deterministic) + các baseline đã tinh chỉnh."""
    return _load_policies(bo())


def state_at(policy: str, day: int) -> dict:
    """Chạy mô phỏng từ đầu miền test tới ĐẦU ngày `day` (0 = ngày đầu tiên),
    trả về trạng thái lúc ra quyết định và hành động của chính sách."""
    return _state_at(bo(), policy, day)


@st.cache_data(show_spinner="Đang chạy mô phỏng tới ngày đã chọn…", max_entries=64)
def _state_at(b: str, policy: str, day: int) -> dict:
    meta, arr = _load_demo(b)
    env = make_env(meta, arr)
    act = _load_policies(b)[policy]
    obs, _ = env.reset(seed=meta["seed"])
    for _ in range(day):
        obs, *_ = env.step(act(obs, env))
    a = np.asarray(act(obs, env))
    return {"obs": obs, "action": a, "qty": env.action_to_qty(a),
            "inv": env.inventory.copy(), "pipe": env.pipeline_orders.sum(axis=0),
            "dem7": env.demand_history.mean(axis=0)}


def rollout(policy: str) -> dict:
    """Kết quả rollout đã chạy sẵn trên toàn miền test (mảng theo ngày)."""
    _, arr = load_demo()
    pre = f"{policy}|"
    return {k[len(pre):]: v for k, v in arr.items() if k.startswith(pre)}


SOC_CUA_SO = 28      # số ngày trước / sau sốc dùng để so sánh


def shock_rollout(policy: str, start: int, length: int, factor: float, kho=None, nganh=None) -> dict:
    return _shock_rollout(bo(), policy, start, length, factor, kho, nganh)


@st.cache_data(show_spinner=False, max_entries=64)
def _shock_rollout(b: str, policy: str, start: int, length: int, factor: float, kho=None, nganh=None) -> dict:
    """Chạy lại `policy` (deterministic, toàn miền test, hạt giống meta) với nhu cầu các ngày
    [start, start + length) nhân `factor` trên các cặp thuộc `kho` / `nganh` (None = toàn
    mạng). Chỉ suy luận. factor = 1 cho đúng lượt không sốc. Trả về mảng theo ngày, cộng
    toàn mạng: demand, stockout, order, overflow, cost (lưu kho + thiếu + đặt + tràn)."""
    meta, arr = _load_demo(b)
    P = pairs(meta)
    m = np.ones(len(P), bool)
    if kho:
        m &= P["Kho"].isin(kho).to_numpy()
    if nganh:
        m &= P["Ngành"].isin(nganh).to_numpy()
    dem = arr["demand"].copy()
    dem[start:start + length] *= np.where(m, factor, 1.0).reshape(dem.shape[1:]).astype(dem.dtype)
    env = make_env(meta, {**arr, "demand": dem})
    act = _load_policies(b)[policy]
    obs, _ = env.reset(seed=meta["seed"])
    rec = []
    while True:
        obs, _, te, tr, i = env.step(act(obs, env))
        rec.append((i["demand"], i["stockout"], i["order_qty"], i["overflow"],
                    i["cost_holding"] + i["cost_stockout"] + i["cost_ordering"] + i["cost_overflow"]))
        if te or tr:
            break
    return dict(zip(("demand", "stockout", "order", "overflow", "cost"), np.array(rec).T))


def shock_metrics(s: dict, b: dict, start: int, length: int, muc_dv: float, pad: int = SOC_CUA_SO) -> dict:
    """Chỉ số kịch bản sốc của một chính sách; s, b = mảng theo ngày có sốc / không sốc.
    Fill rate `pad` ngày trước, trong, `pad` ngày sau sốc (cắt ở mép miền test); thiếu hàng
    và chi phí tăng thêm trên [start, end + pad); ve_lai = số ngày từ lúc sốc bắt đầu tới
    khi fill rate trượt 7 ngày về lại >= muc_dv sau lần đầu xuống dưới (None: không xuống
    dưới mục tiêu, inf: chưa về lại trong cửa sổ)."""
    end = start + length
    hi = min(end + pad, len(s["demand"]))

    def fr(a, z):
        d = s["demand"][a:z].sum()
        return 1 - s["stockout"][a:z].sum() / d if d > 0 else float("nan")

    roll = np.array([fr(max(k - 6, 0), k + 1) for k in range(start, hi)])
    duoi = np.flatnonzero(roll < muc_dv)
    lai = np.flatnonzero(roll[duoi[0]:] >= muc_dv) if len(duoi) else []
    w = slice(start, hi)
    return {"truoc": fr(max(start - pad, 0), start), "trong": fr(start, end), "sau": fr(end, hi),
            "thieu_them": float(s["stockout"][w].sum() - b["stockout"][w].sum()),
            "chi_phi_them": float(s["cost"][w].sum() - b["cost"][w].sum()),
            "ve_lai": None if not len(duoi) else int(duoi[0] + lai[0]) if len(lai) else float("inf")}


def test_dates(meta) -> list:
    start = date.fromisoformat(meta["test_start"])
    return [start + timedelta(days=i) for i in range(meta["n_days_total"] - meta["val_day"])]


def pairs(meta) -> pd.DataFrame:
    """Một dòng cho mỗi cặp (kho, SKU), đúng thứ tự cặp trong env."""
    S = len(meta["skus"])
    return pd.DataFrame([{"Kho": f"K{w + 1:02d}", "Cửa hàng": st_id, "SKU": sku,
                          "Ngành": sku.split("_")[0], "w": w, "s": s, "pair": w * S + s}
                         for w, st_id in enumerate(meta["stores"])
                         for s, sku in enumerate(meta["skus"])])


def dong_de_nghi(policy: str, day: int) -> pd.DataFrame:
    """Các dòng có lượng đặt > 0 của chính sách trong ngày, đã kèm đơn giá."""
    meta, arr = load_demo()
    s = state_at(policy, day)
    so = {"Tồn kho": s["inv"], "Hàng đang về": s["pipe"], "Nhu cầu TB 7 ngày": s["dem7"],
          "Số lượng đề nghị": s["qty"]}
    if bo_info()["gia"]:
        so["Đơn giá ($)"] = arr["price"][day].reshape(-1)
    df = pairs(meta).assign(**so)
    return df[df["Số lượng đề nghị"] > 0].astype({c: float for c in so}).round(2)


def lap_phieu(dong: pd.DataFrame, ngay: date) -> pd.DataFrame:
    """Gắn mã phiếu (mỗi kho mỗi ngày một phiếu) và ngày cần hàng cho từng dòng.
    Ngày cần hàng = ngày lập + số ngày tồn còn bán được, tối thiểu ngày lập + 1."""
    ton, tb7 = dong["Tồn kho"].to_numpy(), dong["Nhu cầu TB 7 ngày"].to_numpy()
    so_ngay = np.maximum(np.floor(ton / np.where(tb7 > 0, tb7, np.inf)), 1).astype(int)
    return dong.assign(**{
        "Mã phiếu": f"PR-{ngay:%Y%m%d}-" + dong["Kho"] + "-001",
        "Ngày cần hàng": [f"{ngay + timedelta(days=int(n)):%d/%m/%Y}" for n in so_ngay],
        **({"Thành tiền ($)": (dong["Số lượng đề nghị"] * dong["Đơn giá ($)"]).round(2)}
           if "Đơn giá ($)" in dong else {}),
        "Trạng thái": "Nháp"}).reset_index(drop=True)


def tom_tat_phieu(df: pd.DataFrame) -> pd.DataFrame:
    """Một dòng cho mỗi phiếu, không tính dòng đã bỏ; phiếu lẫn trạng thái hiện là 'Một phần'."""
    giu = df["Trạng thái"] != "Đã bỏ"
    tien = "Thành tiền ($)" in df
    d = df.assign(**{c: df[c].where(giu, 0) for c in ("Số lượng đề nghị", "Thành tiền ($)") if c in df})
    return (d.groupby(["Mã phiếu", "Kho", "Cửa hàng"], as_index=False)
              .agg(**{"Số dòng": ("Số lượng đề nghị", lambda x: int((x > 0).sum())),
                      "Tổng số lượng": ("Số lượng đề nghị", "sum"),
                      **({"Thành tiền ($)": ("Thành tiền ($)", "sum")} if tien else {}),
                      "Trạng thái": ("Trạng thái", lambda x: x.iloc[0] if x.nunique() == 1 else "Một phần")}))


def obs_labels(env, meta) -> list:
    """(vai trò, nhóm, tên) cho từng chiều obs, theo env.obs_groups."""
    L, LT, cover = env.lookback, env.lead_time_max, env.obs_cover_days
    day0 = date.fromisoformat(meta["test_start"]) - timedelta(days=meta["val_day"])
    names = {
        "inventory": [f"Tồn kho / (cầu TB × {cover:g} ngày)",
                      f"Vị thế tồn kho (tồn + hàng đang về) / (cầu TB × {cover:g} ngày)"],
        "demand_history": [f"Nhu cầu ngày t−{L - i}: log1p(d) / log1p(10·cầu TB + 1)"
                           for i in range(L)],
        "pipeline": [f"Hàng về {'hôm nay' if k == 0 else f'sau {k} ngày'} / (cầu TB × {cover:g} ngày)"
                     for k in range(LT)],
        "fill_rate": [f"Fill rate {env.cua_so_dv} ngày gần nhất"],
        "scale": ["Quy mô cầu: log1p(cầu TB) / log1p(150)"],
        "warehouse": ["util: tổng tồn kho của kho / sức chứa kho",
                      f"share: tồn của cặp / tổng tồn của kho × {env.n_skus} / 3"],
        "price": ["Mức giảm giá: clip(1 − giá hôm nay / giá TB miền train, 0, 1)"],
        "event_lookahead": ["Số ngày tới sự kiện kế tiếp / 30", "Có sự kiện trong 7 ngày tới"],
        "calendar": ([f"Ngày trong tuần: {WEEKDAYS[(day0 + timedelta(days=k)).weekday()]} "
                      f"(ô {k} = chỉ số ngày mod 7)" for k in range(7)] + CALENDAR_NAMES),
    }
    out = [(ROLE[g], g, names[g][i]) for g, idx in env.obs_groups.items()
           for i in range(len(idx))]
    if len(out) != env.obs_per_pair:
        raise RuntimeError(f"Nhãn obs ({len(out)}) lệch số chiều env ({env.obs_per_pair})")
    return out


# --------------------------------------------------------------------------- #
# Số liệu báo cáo (results/) - không hardcode, thiếu file thì trả None
# --------------------------------------------------------------------------- #
def _tim_ket_qua(name: str):
    """results/<bộ>/<name> nếu có, không thì bản đóng gói <gói demo>/ketqua/<name> (đi kèm git,
    để máy chạy demo không cần thư mục results/)."""
    b = bo_info()
    for d in (b["res"], b["dir"] / "ketqua"):
        if (d / name).exists():
            return d / name
    return None


@st.cache_data(show_spinner=False)
def _doc(path: str):
    p = Path(path)
    return pd.read_csv(p) if p.suffix == ".csv" else json.loads(p.read_text(encoding="utf-8"))


def read_results(name: str):
    p = _tim_ket_qua(name)
    return None if p is None else _doc(str(p))


def kq(loai: str):
    """Số liệu báo cáo loại `loai` (khóa trong BO[...]["kq"]) của bộ đang xem, hoặc None."""
    name = bo_info()["kq"].get(loai)
    return read_results(name) if name else None


LAN_KHAC = ("s1", "s2")      # hai lần huấn luyện còn lại; lần s42 là mô hình chạy trong demo


def cac_lan(name: str) -> list:
    """Tên file của cùng một kết quả ở mọi lần huấn luyện: `name` (lần s42) rồi các lần trong LAN_KHAC."""
    goc = name[:-len(".json")].removesuffix("_s42")
    return [name] + [f"{goc}_{s}.json" for s in LAN_KHAC]


def kq_cac_lan(loai: str) -> list:
    """Số liệu loại `loai` của mọi lần huấn luyện có file (lần s42 đứng đầu); [] nếu không có."""
    name = bo_info()["kq"].get(loai)
    return [r for r in map(read_results, cac_lan(name)) if r is not None] if name else []


def _tb_ippo(cac: list) -> dict:
    """cac: các dict chính sách -> {giai đoạn: {chỉ số: số}} của từng lần huấn luyện.
    Trả dict của lần đầu với IPPO thay bằng trung bình các lần (baseline không phụ thuộc lần huấn luyện)."""
    ds = [c["IPPO"] for c in cac if c and "IPPO" in c]
    tb = {gd: {k: float(np.mean([d[gd][k] for d in ds])) for k in v} for gd, v in ds[0].items()}
    return {**cac[0], "IPPO": tb}


def summary(meta=None):
    """summary của các lần huấn luyện -> (DataFrame theo chính sách, stat, dict gốc lần đầu) hoặc None.
    Dòng IPPO là trung bình các lần huấn luyện; per_baseline: chênh lệch trung bình, số lượt cộng
    dồn, `ro` = lần nào cũng chênh có ý nghĩa và cùng chiều. Baseline giống nhau ở mọi lần."""
    ds = kq_cac_lan("summary")
    if not ds:
        return None
    bang_ = [pd.DataFrame(d["summary"]).set_index("policy") for d in ds]
    df = bang_[0].copy()
    df.loc["IPPO"] = pd.concat([b.loc["IPPO"] for b in bang_], axis=1).mean(axis=1)
    pers = [d["stat"].get("per_baseline", {}) for d in ds]
    per = {}
    for p in pers[0]:
        ts = [x[p] for x in pers if p in x]
        g = [t["gap_percent"] for t in ts]
        per[p] = dict(gap_percent=float(np.mean(g)), n=sum(t["n"] for t in ts),
                      n_ippo_cheaper=sum(t["n_ippo_cheaper"] for t in ts),
                      ro=all(t["p_paired"] < 0.05 for t in ts) and (max(g) < 0 or min(g) > 0))
    return df, {**ds[0]["stat"], "per_baseline": per, "n_lan": len(ds)}, ds[0]


def _gop_soc(khoi: list):
    """Gộp các khối sốc (B2 / B0) của nhiều lần huấn luyện có cùng kịch bản: IPPO lấy trung bình."""
    khoi = [k for k in khoi if k and k.get("results")]
    if not khoi:
        return None
    cung = [k for k in khoi if (k["start"], k["len"]) == (khoi[0]["start"], khoi[0]["len"])]
    if "IPPO" in khoi[0]["results"]:                    # B0: chính sách -> giai đoạn
        res = _tb_ippo([k["results"] for k in cung])
    else:                                               # B2: hệ số -> chính sách -> giai đoạn
        res = {f: _tb_ippo([k["results"][f] for k in cung if f in k["results"]]) for f in khoi[0]["results"]}
    return {**khoi[0], "results": res, "n_lan": len(cung)}


def shock_results():
    """Kết quả kịch bản sốc cầu nhân tạo (B2) của bộ đang xem, IPPO trung bình các lần huấn luyện."""
    b2 = _gop_soc([r.get("B2_shock") for r in kq_cac_lan("soc")])
    return (bo_info()["kq"]["soc"], b2) if b2 else None


def soc_that():
    """Cú sốc có thật trong dữ liệu (B0, vd động đất Ecuador 16/04/2016), nếu bộ này có."""
    if not bo_info()["soc_that"]:
        return None
    return _gop_soc([r.get("B0_cu_soc_that") for r in kq_cac_lan("soc")])


def quy_mo():
    """Đáp ứng theo nhóm quy mô cầu; IPPO trung bình các lần huấn luyện có file. -> (dict, số lần) hoặc None."""
    ds = kq_cac_lan("quy_mo")
    if not ds:
        return None
    ip = {g: {**v, "fill": float(np.mean([d["IPPO"][g]["fill"] for d in ds]))} for g, v in ds[0]["IPPO"].items()}
    return {**ds[0], "IPPO": ip}, len(ds)


def cung_muc():
    """So sánh khi các cách khác phục vụ ngang IPPO, trung bình các lần huấn luyện. Một cách chỉ có
    chi phí nếu đạt được mức đáp ứng đó ở mọi lần."""
    ds = kq_cac_lan("cung_muc")
    if not ds:
        return None
    kq_ = {}
    for p in ds[0]["ket_qua"]:
        rs = [d["ket_qua"][p] for d in ds if p in d["ket_qua"]]
        du = all(r.get("cost") is not None for r in rs)
        kq_[p] = {"cost": float(np.mean([r["cost"] for r in rs])) if du else None,
                  "fill": float(np.mean([r["fill"] for r in rs])),
                  "dat": sum(r.get("cost") is not None for r in rs), "n": len(rs)}
    return {**ds[0], "ket_qua": kq_, "target_fill": float(np.mean([d["target_fill"] for d in ds])), "n_lan": len(ds)}


def soc_mac_dinh(meta) -> int:
    """Chỉ số (trong miền test) của ngày sốc mặc định của bộ đang xem."""
    return int(np.clip(bo_info()["soc"] - meta["val_day"], 0, meta["n_days_total"] - meta["val_day"] - 1))


# --------------------------------------------------------------------------- #
# Giao diện dùng chung
# --------------------------------------------------------------------------- #
# Token màu theo hướng thiết kế demo gợi ý sản phẩm; light-dark() đọc color-scheme mà
# Streamlit đặt trên .stApp theo theme đang chọn, nên mọi khối HTML tự đổi sáng/tối.
CSS = f"""
<style>
.stApp {{
  --bg: #F5F6FB; --surface: #FFFFFF; --surface-2: #EEF1F8;
  --ink: #11141F; --muted: #5C6378; --line: #E2E5EE;
  --accent: #3150F5; --accent-soft: #E7ECFF; --bar: #CCD2DF;
  --good: #0F9A4C; --good-soft: #DEF5E8;
  --warn: #B87300; --warn-soft: #FFF1D3;
  --bad: #E0434A; --bad-soft: #FFE5E5;
  --shadow: 0 1px 2px rgba(17,20,31,.04), 0 8px 24px -12px rgba(17,20,31,.12);
}}
@supports (color: light-dark(#000, #fff)) {{
.stApp {{
  --bg: light-dark(#F5F6FB, #0C0F17); --surface: light-dark(#FFFFFF, #141927); --surface-2: light-dark(#EEF1F8, #1B2133);
  --ink: light-dark(#11141F, #EEF0F8); --muted: light-dark(#5C6378, #9BA3B9); --line: light-dark(#E2E5EE, #252C41);
  --accent: light-dark(#3150F5, #7D93FF); --accent-soft: light-dark(#E7ECFF, #1D264D); --bar: light-dark(#CCD2DF, #374059);
  --good: light-dark(#0F9A4C, #3FD07F); --good-soft: light-dark(#DEF5E8, #10301E);
  --warn: light-dark(#B87300, #F2B543); --warn-soft: light-dark(#FFF1D3, #34270B);
  --bad: light-dark(#E0434A, #FF6E73); --bad-soft: light-dark(#FFE5E5, #3B191B);
  --shadow: 0 1px 2px light-dark(rgba(17,20,31,.04), rgba(0,0,0,.3)), 0 8px 24px -12px light-dark(rgba(17,20,31,.12), rgba(0,0,0,.6));
}}
}}
.stApp, .stApp button, .stApp input {{ font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, sans-serif; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 5.5rem; max-width: 1240px; }}
/* thanh trên cùng: nền thẻ, đường kẻ dưới, mục đang mở gạch chân màu nhấn */
[data-testid="stHeader"] {{ background: var(--surface); border-bottom: 1px solid var(--line); }}
[data-testid="stTopNavLink"] {{ background: transparent !important; border-radius: 0; padding: 0 4px; margin: 0 8px;
  border-bottom: 2px solid transparent; }}
[data-testid="stTopNavLink"] p {{ color: var(--muted); font-weight: 600; font-size: 16px; }}
[data-testid="stTopNavLink"][aria-current="page"] {{ border-bottom-color: var(--accent); }}
[data-testid="stTopNavLink"][aria-current="page"] p, [data-testid="stTopNavLink"]:hover p {{ color: var(--accent); }}
/* tiêu đề trang */
.eyebrow {{ color: var(--accent); font-size: 14px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  margin-bottom: .1rem; }}
.stApp h1 {{ font-size: 46px; font-weight: 800; letter-spacing: -.02em; line-height: 1.12; padding: 0 0 .35rem; }}
.mota {{ font-size: 18px; color: var(--muted); max-width: 62ch; margin: 0 0 1.5rem; line-height: 1.55; }}
.stApp h2, .stApp h3 {{ font-size: 19px; font-weight: 700; letter-spacing: -.01em; }}
.stApp [data-testid="stCaptionContainer"] {{ color: var(--muted); }}
.stApp [data-testid="stCaptionContainer"] p {{ font-size: 14.5px; }}
.stApp [data-testid="stWidgetLabel"] p {{ font-size: 15px; font-weight: 600; }}
.stApp [data-baseweb="select"], .stApp input, .stApp [data-testid="stBaseButton-primary"] p,
.stApp [data-testid="stBaseButton-secondary"] p {{ font-size: 15.5px; }}
/* thẻ: mọi container có key bắt đầu bằng the_ */
[data-testid="stForm"], [class*="st-key-the_"] {{ background: var(--surface); border: 1px solid var(--line) !important; border-radius: 16px !important;
  box-shadow: var(--shadow); padding: 20px 22px !important; }}
/* thẻ trong cùng một hàng cột: kéo cao bằng nhau, chú thích cuối thẻ dồn xuống đáy */
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(> [class*="st-key-the_"]) {{ flex: 1 1 auto; }}
[data-testid="stLayoutWrapper"] > [class*="st-key-the_"] {{ height: 100%; justify-content: flex-start !important; }}
[class*="st-key-the_"] [data-testid="stElementContainer"]:has(.ghi),
[class*="st-key-the_"] [data-testid="stMarkdown"]:has(.ghi),
[class*="st-key-the_"] [data-testid="stMarkdown"]:has(.ghi) > div,
[class*="st-key-the_"] [data-testid="stMarkdownContainer"]:has(> .ghi) {{ flex: 1 1 auto; display: flex;
  flex-direction: column; }}
[data-testid="stHorizontalBlock"]:has(.kpi) {{ margin-bottom: .55rem; }}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{ gap: 1.1rem; }}
[data-testid="stAlert"] {{ background: var(--accent-soft); border: none; border-radius: 12px; }}
[data-testid="stAlert"] * {{ color: var(--ink); }}
[data-testid="stColumn"] > div, [data-testid="stColumn"] [data-testid="stElementContainer"]:has(.kpi),
[data-testid="stColumn"] [data-testid="stMarkdown"]:has(.kpi), [data-testid="stMarkdown"]:has(.kpi) > div,
[data-testid="stMarkdownContainer"]:has(> .kpi) {{ height: 100%; }}
.kpi {{ background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px; height: 100%;
  min-height: 132px; box-shadow: var(--shadow); display: flex; flex-direction: column; align-items: flex-start; }}
.kpi .note {{ margin-top: auto; }}
/* ô số nằm trong một thẻ: nền nhạt, không viền/bóng để không thành "hộp trong hộp" */
[class*="st-key-the_"] .kpi {{ background: var(--surface-2); border: none; box-shadow: none; min-height: 112px; }}
.kpi .lab {{ color: var(--muted); font-size: 15px; font-weight: 600; }}
.kpi .num {{ font-size: clamp(26px, 2.4vw, 38px); font-weight: 800; letter-spacing: -.02em; margin: 6px 0 8px; color: var(--ink);
  font-variant-numeric: tabular-nums; white-space: nowrap; }}
.kpi .note {{ font-size: 14px; color: var(--muted); }}
.kpi .warn, .kpi .good, .chip {{ display: inline-block; padding: 3px 11px; border-radius: 999px; font-weight: 700;
  font-size: 14px; }}
.kpi .warn, .chip.warn {{ background: var(--warn-soft); color: var(--warn); }}
.kpi .good, .chip.good {{ background: var(--good-soft); color: var(--good); }}
.chip {{ background: var(--surface-2); color: var(--muted); white-space: nowrap; }}
.chip.bad {{ background: var(--bad-soft); color: var(--bad); }}
.chip.me {{ background: var(--accent-soft); color: var(--accent); }}
.box {{ background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 14px 16px;
  text-align: center; box-shadow: var(--shadow); }}
/* đầu mục đánh số như demo gợi ý: vòng tròn số + tiêu đề + ghi chú bên phải */
.muc {{ display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin: .25rem 0 .9rem; }}
.muc .so {{ width: 30px; height: 30px; border-radius: 50%; background: var(--accent); color: #fff; font-weight: 700;
  font-size: 15px; display: inline-flex; align-items: center; justify-content: center; transform: translateY(4px); }}
.muc .t {{ font-size: 23px; font-weight: 800; letter-spacing: -.01em; }}
.muc .g {{ margin-left: auto; color: var(--muted); font-size: 15px; }}
/* thẻ hỏi–đáp với thanh ngang, như trang Kết quả đánh giá của demo gợi ý */
.hoi {{ font-size: 21px; font-weight: 800; letter-spacing: -.01em; margin-bottom: 4px; }}
.dap {{ color: var(--muted); font-size: 16.5px; line-height: 1.5; margin-bottom: 18px; min-height: 1.5em; }}
.dap b {{ color: var(--ink); }}
.thanh {{ display: grid; gap: 12px; }}
/* mỗi dòng hai tầng: tên · nhãn · số ở trên, thanh trải hết bề ngang ở dưới -> mọi thẻ thẳng hàng */
.thanh {{ gap: 11px; }}
.thanh .r {{ display: grid; grid-template-columns: minmax(0, 1fr) auto 112px; grid-template-areas: "n ch v" "tr tr tr";
  gap: 5px 10px; align-items: center; }}
.thanh .n {{ grid-area: n; font-size: 16px; font-weight: 600; line-height: 1.3; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }}
.thanh .ch {{ grid-area: ch; justify-self: end; }}
.thanh .ch .chip {{ font-size: 13.5px; padding: 2px 10px; }}
.thanh .tr {{ grid-area: tr; }}
.thanh .tr {{ position: relative; height: 8px; border-radius: 99px; background: var(--surface-2); }}
.thanh .tr i {{ position: absolute; inset: 0 auto 0 0; border-radius: 99px; background: var(--bar); }}
.thanh .tr u {{ position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--bad); }}
.thanh .r.me .n {{ color: var(--accent); font-weight: 800; }}
.thanh .r.me .tr i {{ background: var(--accent); }}
.thanh .v {{ grid-area: v; font-size: 17px; text-align: right; font-weight: 800; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.thanh .nhom {{ font-size: 14px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .05em;
  margin-top: 6px; }}
.thanh {{ margin-bottom: 16px; }}
.ghi {{ color: var(--muted); font-size: 14px; line-height: 1.5; padding-top: 12px; margin-top: auto; border-top: 1px dashed var(--line); }}
/* chọn bộ dữ liệu: hàng trên cùng của mọi trang */
.st-key-chon_bo {{ display: flex; flex-direction: row; align-items: center; gap: 12px; }}
.st-key-chon_bo .nhan-bo {{ color: var(--muted); font-size: 14.5px; font-weight: 600; white-space: nowrap; }}
.st-key-chon_bo [data-testid="stElementContainer"] {{ width: auto !important; }}
.stk-ds {{ display: grid; gap: 12px; }}
.stk-r {{ display: grid; grid-template-columns: 200px minmax(0, 1fr) 104px; gap: 14px; align-items: center; }}
.stk-r .n {{ font-size: 16px; font-weight: 600; }}
.stk-r.me .n {{ color: var(--accent); font-weight: 800; }}
.stk-r .v {{ font-size: 17px; text-align: right; font-weight: 800; font-variant-numeric: tabular-nums; }}
.stk {{ display: flex; height: 16px; border-radius: 6px; overflow: hidden; }}
.stk span {{ height: 100%; }}
.chu-mau {{ display: flex; gap: 16px; flex-wrap: wrap; color: var(--muted); font-size: 14.5px; margin-bottom: 14px; }}
.chu-mau i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }}
table.bang {{ width: 100%; border-collapse: collapse; font-size: 16px; font-variant-numeric: tabular-nums; }}
table.bang th, table.bang td {{ padding: 11px 8px; border-bottom: 1px solid var(--line); text-align: right; }}
table.bang thead th {{ color: var(--muted); font-size: 14px; font-weight: 600; }}
table.bang th:first-child {{ text-align: left; }}
table.bang tbody th {{ font-weight: 700; }}
table.bang tr.tong th, table.bang tr.tong td {{ font-weight: 800; border-top: 2px solid var(--line); }}
.chu-giai {{ display: flex; gap: 16px; flex-wrap: wrap; color: var(--muted); font-size: 14.5px; margin-bottom: 12px; }}
.chu-giai span::before {{ content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  margin-right: 6px; background: var(--bar); vertical-align: -1px; }}
.chu-giai span.me::before {{ background: var(--accent); }}
.chu-giai span.tg::before {{ width: 2px; border-radius: 0; height: 12px; background: var(--bad); }}
/* Logo huy hiệu Double L nhiều chi tiết: cho cao hơn cỡ mặc định 32px của st.logo */
[data-testid="stHeaderLogo"], [data-testid="stSidebarLogo"], img[data-testid="stLogo"] {{ height: 3.4rem; max-height: 3.4rem; }}
</style>
"""


def kpi(label: str, value: str, note: str = "", tone: str = "") -> str:
    return (f'<div class="kpi"><div class="lab">{label}</div><div class="num">{value}</div>'
            f'<div class="note {tone}">{note}</div></div>')


def tieu_de(nhan: str, tieu_de: str, mo_ta: str = None):
    """Nhãn nhỏ (eyebrow) + tiêu đề trang + mô tả một dòng."""
    st.markdown(f'<div class="eyebrow">{nhan}</div>', unsafe_allow_html=True)
    st.title(tieu_de)
    if mo_ta:
        st.markdown(f'<div class="mota">{mo_ta}</div>', unsafe_allow_html=True)


def muc(so, tieu_de: str, ghi_chu: str = ""):
    """Đầu mục trong thẻ: vòng tròn số + tiêu đề, ghi chú mờ bên phải (như demo gợi ý sản phẩm)."""
    st.markdown(f'<div class="muc"><span class="so">{so}</span><span class="t">{tieu_de}</span>'
                f'<span class="g">{ghi_chu}</span></div>', unsafe_allow_html=True)


TEN_CS = {"IPPO": "mô hình của đề tài", "EOQ": "đặt một lượng cố định", "(s,S)": "đặt bù khi tồn kho thấp",
          "Newsvendor": "đặt theo nhu cầu dự kiến",
          "(s,S) biết sức chứa": "như (s,S), nhưng tự cắt bớt đơn khi kho sắp đầy",
          "Newsvendor dự báo": "đặt theo nhu cầu dự báo trước",
          "Newsvendor dự báo biết sức chứa": "đặt theo nhu cầu dự báo, tự cắt bớt đơn khi kho sắp đầy"}


TEN_MO_HINH = "PS‑IPPO"     # tên hiển thị (gạch U+2011 không ngắt dòng); khóa trong dữ liệu vẫn là "IPPO"


def hien(p: str) -> str:
    """Tên hiển thị của chính sách có khóa `p`."""
    return TEN_MO_HINH if p == "IPPO" else p


def ten_cs(p: str) -> tuple:
    """Tên hiển thị + một dòng mô tả bằng lời thường (cho nhãn biểu đồ)."""
    goc = p.replace(" theo nhóm", "")
    return hien(p), TEN_CS.get(goc, "") + (", chỉnh riêng theo nhóm hàng" if p.endswith("theo nhóm") else "")


def thanh(dong: list, lo: float = 0.0, hi: float = None, moc: float = None) -> str:
    """Thanh ngang kiểu demo gợi ý. dong: dict(ten, phu, v, nhan, me, chip) hoặc dict(nhom=...) làm dòng tiêu đề nhóm.
    Mỗi dòng một hàng: tên | thanh | số | nhãn (chip); phu (lời thường) hiện khi rê chuột vào tên.
    Cột cố định nên thanh ở các thẻ cạnh nhau bắt đầu và kết thúc cùng một chỗ.
    Thanh tính từ lo đến hi; moc: vạch đỏ (vd mục tiêu mức phục vụ)."""
    vs = [d["v"] for d in dong if "v" in d]
    hi = max(vs) if hi is None else hi
    x = lambda v: max(0.0, min(100.0, (v - lo) / (hi - lo) * 100))  # noqa: E731
    out = []
    for d in dong:
        if "nhom" in d:
            out.append(f'<div class="nhom">{d["nhom"]}</div>')
            continue
        vach = f'<u style="left:{x(moc):.1f}%"></u>' if moc is not None else ""
        tip = f' title="{d["phu"]}"' if d.get("phu") else ""
        out.append(f'<div class="r{" me" if d.get("me") else ""}"><div class="n"{tip}>{d["ten"]}</div>'
                   f'<div class="tr"><i style="width:{x(d["v"]):.1f}%"></i>{vach}</div>'
                   f'<div class="v">{d["nhan"]}</div><div class="ch">{d.get("chip", "")}</div></div>')
    return '<div class="thanh">' + "".join(out) + "</div>"


def the_hoi(key: str, hoi: str, dap: str, than: str, ghi: str = ""):
    """Một thẻ hỏi–đáp: câu hỏi, câu trả lời ngắn từ số liệu, phần thân (thường là thanh())."""
    with st.container(key=f"the_{key}"):
        st.markdown(f'<div class="hoi">{hoi}</div><div class="dap">{dap}</div>{than}'
                    + (f'<div class="ghi">{ghi}</div>' if ghi else ""), unsafe_allow_html=True)


def luoi(the: list, cot: int = 2):
    """Xếp các thẻ (hàm không đối số, mỗi hàm vẽ một thẻ; None bị bỏ) thành lưới `cot` cột.
    Thẻ cùng hàng cao bằng nhau (CSS ở trên); thẻ lẻ cuối cùng trải hết bề ngang để không hở ô."""
    the = [t for t in the if t]
    for i in range(0, len(the), cot):
        hang = the[i:i + cot]
        if len(hang) == 1:
            hang[0]()
            continue
        for col, ve in zip(st.columns(cot, gap="medium"), hang):
            with col:
                ve()


def chon_bo():
    """Hàng chọn bộ dữ liệu ở đầu mọi trang. Đổi bộ thì xóa lựa chọn riêng của trang cũ."""
    if "bo" not in st.session_state:                     # mở thẳng một bộ: ...?bo=fav
        st.session_state["bo"] = st.query_params.get("bo") if st.query_params.get("bo") in BO else "m5"
    with st.container(key="chon_bo"):
        st.markdown('<span class="nhan-bo">Bộ dữ liệu</span>', unsafe_allow_html=True)
        st.segmented_control("Bộ dữ liệu", list(BO), format_func=lambda b: BO[b]["ten"], key="bo",
                             required=True, label_visibility="collapsed")
    if st.session_state.get("_bo_truoc") not in (None, bo()):
        for k in [k for k in st.session_state if k not in ("bo", "_bo_truoc")]:
            del st.session_state[k]
    st.session_state["_bo_truoc"] = bo()


def bang(df: pd.DataFrame, dinh_dang: dict, dam: str = None) -> str:
    """DataFrame -> bảng HTML kiểu .bang, số kiểu Việt Nam. dinh_dang: cột -> hàm định dạng;
    dam: nhãn dòng in đậm (vd dòng tổng)."""
    dau = "".join(f"<th>{c}</th>" for c in [df.index.name or ""] + list(df.columns))
    than = "".join(
        f'<tr{" class=tong" if i == dam else ""}><th>{i}</th>'
        + "".join(f"<td>{dinh_dang.get(c, str)(v)}</td>" for c, v in r.items()) + "</tr>"
        for i, r in df.iterrows())
    return f'<table class="bang"><thead><tr>{dau}</tr></thead><tbody>{than}</tbody></table>'


def chip(text: str, tone: str = "") -> str:
    return f'<span class="chip {tone}">{text}</span>'


def nguon(*parts):
    """Một dòng nguồn số liệu ở cuối trang."""
    st.caption("Nguồn số liệu: " + " · ".join(parts))


def num(x, d: int = 0) -> str:
    """Định dạng số kiểu Việt Nam: 1.234.567,8"""
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x, d: int = 1) -> str:
    return num(100 * x, d) + "%"


def style_fig(fig, height: int = 380):
    fig.update_layout(height=height, margin=dict(l=70, r=20, t=50, b=50), separators=",.",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=15),
                      hoverlabel=dict(font_family="Plus Jakarta Sans, Segoe UI, sans-serif"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(showgrid=False, zerolinecolor=SHADE, automargin=True)
    fig.update_yaxes(gridcolor=SHADE, zerolinecolor=SHADE, automargin=True)
    return fig


def chart(fig, height: int = 380):
    # theme="streamlit": chữ, trục, hover theo theme sáng/tối đang chọn; màu nét giữ như đã đặt
    st.plotly_chart(style_fig(fig, height), theme="streamlit", config={"displayModeBar": False})


def no_data(what: str):
    st.info(f"Chưa có dữ liệu: {what}")

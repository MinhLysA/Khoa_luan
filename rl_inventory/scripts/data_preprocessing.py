"""
scripts/data_preprocessing.py
==============================
Tien xu ly du lieu nhu cau (Demand Data).

- calendar_features (n_days, 20): [0-2] SNAP, [3-7] event one-hot, [8-19] thang.
- Loai SKU co cau < --min_mean_demand o da so cua hang (gan nhu khong ban).
- Gia ban: trung binh chi tren mien train -> price_per_pair.npy (n_warehouses,
  n_skus); gia theo ngay -> price_series.npy.
- Metadata (env_config.json) luu ten SKU, ten kho, cau trung binh cho app.
- --favorita: bo du lieu doi chung Corporacion Favorita (Ecuador), cung quy tac chon
  cua hang / SKU va cung bo cuc mang, ghi vao data/processed_favorita.
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_data(n_days=365, n_warehouses=4, n_skus=40, seed=42):
    """Sinh du lieu nhu cau gia lap (Poisson + mua vu theo ngay trong tuan)."""
    rng = np.random.default_rng(seed)
    base_rates = rng.uniform(2.0, 25.0, size=(n_warehouses, n_skus))
    demand = np.zeros((n_days, n_warehouses, n_skus), dtype=np.float32)
    for day in range(n_days):
        seasonality = 1.3 if (day % 7) in (5, 6) else 0.9
        demand[day] = rng.poisson(lam=base_rates * seasonality)
    return demand


def generate_calendar_features(raw_dir: str, n_days: int = 1941) -> np.ndarray:
    """Vector dac trung lich (n_days, 20) - bo cuc DUNG:

        [0]     snap_CA
        [1]     snap_TX
        [2]     snap_WI
        [3]     no_event
        [4]     Sporting
        [5]     Cultural
        [6]     National
        [7]     Religious
        [8-19]  thang 1..12 (one-hot)
    """
    cal = pd.read_csv(Path(raw_dir) / "calendar.csv").iloc[:n_days].reset_index(drop=True)
    EVENT_TYPES = ["Sporting", "Cultural", "National", "Religious"]
    features = np.zeros((n_days, 20), dtype=np.float32)

    for i, row in cal.iterrows():
        features[i, 0] = float(row["snap_CA"])
        features[i, 1] = float(row["snap_TX"])
        features[i, 2] = float(row["snap_WI"])

        et = row["event_type_1"] if pd.notna(row["event_type_1"]) else None
        if et is None and pd.notna(row.get("event_type_2")):
            et = row["event_type_2"]
        if et is not None and et in EVENT_TYPES:
            features[i, 4 + EVENT_TYPES.index(et)] = 1.0   # cot 4..7
        else:
            features[i, 3] = 1.0                           # cot 3 = no_event

        features[i, 8 + (int(row["month"]) - 1)] = 1.0     # cot 8..19

    print(f"  Calendar features shape: {features.shape}")
    print(f"  SNAP CA/TX/WI: {int(features[:,0].sum())}/{int(features[:,1].sum())}"
          f"/{int(features[:,2].sum())}")
    print(f"  Ngay khong su kien: {int(features[:,3].sum())} | co su kien: "
          f"{int(features[:,4:8].sum())}")
    print(f"  Tong one-hot thang: {int(features[:,8:20].sum())} (phai = {n_days})")
    return features


def chon_phan_tang(item_total, nhom_cua, n_skus):
    """Chia deu n_skus cho cac nhom hang; trong moi nhom lay trai deu (linspace) tren danh
    sach SKU sap giam dan theo tong cau, de co ca hang ban chay lan hang ban cham."""
    nhom = nhom_cua.reindex(item_total.index)
    cac_nhom = sorted(nhom.unique())
    top, moi_nhom = [], max(1, n_skus // len(cac_nhom))
    for ci, g in enumerate(cac_nhom):
        c = item_total[nhom == g]
        c = c[c > 0].sort_values(ascending=False)
        if len(c) == 0:
            continue
        k = min(moi_nhom if ci < len(cac_nhom) - 1 else n_skus - len(top), len(c))
        top += c.index[np.linspace(0, len(c) - 1, k).round().astype(int)].tolist()
    return top[:n_skus]


def preprocess_m5_data(raw_dir, n_warehouses=10, n_skus=30,
                       sku_selection="stratified", min_mean_demand=0.2,
                       split_day=1450):
    """Doc M5 Kaggle -> mang (T, n_warehouses, n_skus)."""
    raw_dir = Path(raw_dir)
    sales_path = raw_dir / "sales_train_evaluation.csv"
    print(f"Dang doc {sales_path} ({sales_path.stat().st_size / 1e6:.1f} MB)...")

    df = pd.read_csv(sales_path)
    day_cols = [c for c in df.columns if c.startswith("d_")]
    print(f"  -> {len(df)} items x {len(day_cols)} ngay")

    store_sales = df.groupby("store_id")[day_cols].sum().sum(axis=1)
    top_stores = store_sales.nlargest(n_warehouses).index.tolist()
    print(f"  Chon {n_warehouses} cua hang: {top_stores}")
    df_f = df[df["store_id"].isin(top_stores)].copy()

    # Chi giu SKU co cau du lon o da so cua hang (tren mien huan luyen)
    train_cols = day_cols[:split_day]
    per_store_mean = (df_f.groupby(["item_id", "store_id"])[train_cols]
                      .sum().mean(axis=1).unstack())
    du_dieu_kien = (per_store_mean >= min_mean_demand).sum(axis=1)
    hop_le = du_dieu_kien[du_dieu_kien >= int(np.ceil(0.8 * n_warehouses))].index
    print(f"  SKU dat nguong cau >= {min_mean_demand} dv/ngay o >=80% cua hang: "
          f"{len(hop_le)}/{df_f['item_id'].nunique()}")

    item_total = df_f[df_f["item_id"].isin(hop_le)].groupby("item_id")[train_cols].sum().sum(axis=1)

    if sku_selection == "stratified":
        cat_of = df_f.drop_duplicates("item_id").set_index("item_id")["cat_id"]
        top_items = chon_phan_tang(item_total, cat_of, n_skus)
        print(f"  Chon {len(top_items)} SKU phan tang tren {cat_of.nunique()} nhom nganh hang")
    else:
        top_items = item_total.nlargest(n_skus).index.tolist()
        print(f"  Chon {len(top_items)} SKU ban chay nhat (che do 'top')")

    df_f = df_f[df_f["item_id"].isin(top_items)].copy()

    T = len(day_cols)
    demand = np.zeros((T, n_warehouses, n_skus), dtype=np.float32)
    for w_idx, store in enumerate(top_stores):
        sdf = df_f[df_f["store_id"] == store].set_index("item_id").reindex(top_items)
        demand[:, w_idx, :] = sdf[day_cols].values.astype(np.float32).T

    demand = np.nan_to_num(demand, nan=0.0)

    flat = demand[:split_day].reshape(split_day, -1)
    md = flat.mean(axis=0)
    print(f"  Demand array shape: {demand.shape}")
    print(f"  Cau TB/cap: {md.mean():.2f}  trung vi: {np.median(md):.2f}  "
          f"min: {md.min():.2f}  max: {md.max():.1f}")
    print(f"  Ty le ngay bang 0: {(demand == 0).mean():.1%}")
    print(f"  So cap co cau < 0.1 dv/ngay: {(md < 0.1).sum()} (cang it cang tot)")
    return demand, top_stores, top_items


def load_price_data(raw_dir, top_stores, top_items, day_cols, split_day):
    """Doc sell_prices.csv MOT LAN, tra ve 2 mang:

      price_avg_train (n_warehouses, n_skus): gia TB CHI tren mien train
          (giong cach uoc luong mean_demand, khong ro ri) - dung lam don gia
          cho chi phi thieu hang.
      price_series (n_days, n_warehouses, n_skus): gia THEO TUNG NGAY, khong
          gioi han mien - dung lam tin hieu quan sat "dang giam gia"
          (day la du lieu ty gia da cong bo tai thoi diem do, khong phai
          "nhin truoc tuong lai", giong cach dung calendar_features).

    sell_prices.csv chi co gia theo TUAN (wm_yr_wk); dung calendar.csv de doi
    tuan -> ngay. Tuan/cap thieu gia duoc dien bang ffill/bfill roi toi gia
    trung binh toan cuc, tranh NaN lan vao chi phi/quan sat.
    """
    raw_dir = Path(raw_dir)
    n_days = len(day_cols)
    cal = pd.read_csv(raw_dir / "calendar.csv").iloc[:n_days].reset_index(drop=True)
    train_weeks = set(cal.loc[:split_day - 1, "wm_yr_wk"])

    prices = pd.read_csv(raw_dir / "sell_prices.csv",
                         usecols=["store_id", "item_id", "wm_yr_wk", "sell_price"])
    prices = prices[prices["store_id"].isin(top_stores) & prices["item_id"].isin(top_items)]
    train_prices = prices[prices["wm_yr_wk"].isin(train_weeks)]
    fallback = float(train_prices["sell_price"].mean()) if len(train_prices) else 1.0

    n_wh, n_sku = len(top_stores), len(top_items)
    price_avg_train = np.full((n_wh, n_sku), fallback, dtype=np.float32)
    price_series = np.full((n_days, n_wh, n_sku), fallback, dtype=np.float32)

    for w_idx, store in enumerate(top_stores):
        by_store = prices[prices["store_id"] == store]
        for i_idx, item in enumerate(top_items):
            by_week = by_store.loc[by_store["item_id"] == item].set_index("wm_yr_wk")["sell_price"]
            if by_week.empty:
                continue
            train_vals = by_week[by_week.index.isin(train_weeks)]
            if len(train_vals):
                price_avg_train[w_idx, i_idx] = train_vals.mean()
            day_series = cal["wm_yr_wk"].map(by_week).ffill().bfill()
            price_series[:, w_idx, i_idx] = day_series.fillna(fallback).values

    print(f"  Gia ban TB (mien train): {price_avg_train.mean():.2f}  "
          f"min: {price_avg_train.min():.2f}  max: {price_avg_train.max():.2f}")
    ty_le_giam = (price_series < 0.95 * price_avg_train[None]).mean()
    print(f"  Chuoi gia theo ngay: shape={price_series.shape}  "
          f"ty le (ngay,cap) dang giam gia >=5%: {ty_le_giam:.1%}")
    return price_avg_train, price_series


# ---------------------------------------------------------------------------
# Favorita (Ecuador, 2013-01-01 -> 2017-08-15): bo du lieu doi chung
# ---------------------------------------------------------------------------
FAV_GOC = np.datetime64("2013-01-01", "D")
# train [2013-01-01, 2015-04-01), val [2015-04-01, 2016-04-01) dai 366 ngay >= 1 tap 365 ngay,
# test [2016-04-01, 2017-08-15]: chua dong dat Manabi 16/04/2016 (cu soc that, khong biet truoc).
FAV_SPLIT, FAV_VAL = np.datetime64("2015-04-01", "D"), np.datetime64("2016-04-01", "D")
# Le quoc gia -> 4 loai su kien cua M5 (cot 4 Sporting, 5 Cultural, 6 National, 7 Religious);
# khong khop tu khoa nao thi la le quoc gia.
LOAI_LE = (("futbol", 4), ("Madre", 5), ("Black Friday", 5), ("Cyber Monday", 5), ("Carnaval", 5),
           ("Navidad", 7), ("Viernes Santo", 7), ("Difuntos", 7))


def _doc_favorita(path):
    """Doc train.csv (5 GB, 125 trieu dong) theo khoi -> (ngay, cua hang, ma hang, so luong, khuyen mai)."""
    import pyarrow as pa
    import pyarrow.csv as pv
    kieu = {"date": pa.date32(), "store_nbr": pa.int16(), "item_nbr": pa.int32(),
            "unit_sales": pa.float32(), "onpromotion": pa.bool_()}
    doc = pv.open_csv(path, read_options=pv.ReadOptions(block_size=1 << 26),
                      convert_options=pv.ConvertOptions(column_types=kieu, include_columns=list(kieu)))
    for b in doc:
        c = {k: b.column(k) for k in kieu}
        yield ((c["date"].to_numpy(zero_copy_only=False) - FAV_GOC).astype(np.int64),
               c["store_nbr"].to_numpy().astype(np.int64), c["item_nbr"].to_numpy(),
               c["unit_sales"].to_numpy(), c["onpromotion"].fill_null(False).to_numpy(zero_copy_only=False))


def lich_favorita(raw_dir, T):
    """calendar_features (T, 20) cung bo cuc M5: [0] ngay linh luong (15 va cuoi thang, thay
    SNAP; cot 1-2 = 0), [3] khong le, [4-7] le quoc gia theo LOAI_LE, [8-19] thang.
    Bo 'Terremoto Manabi': cu soc khong biet truoc, mo hinh phai tu gap no tren mien test."""
    ngay = pd.DatetimeIndex(FAV_GOC + np.arange(T))
    f = np.zeros((T, 20), dtype=np.float32)
    f[:, 0] = (ngay.day == 15) | ngay.is_month_end
    h = pd.read_csv(Path(raw_dir) / "holidays_events.csv", parse_dates=["date"])
    h = h[(h["locale"] == "National") & ~h["transferred"] & (h["type"] != "Work Day")
          & ~h["description"].str.startswith("Terremoto")]
    for i, mo_ta in zip((h["date"] - pd.Timestamp(FAV_GOC)).dt.days, h["description"]):
        if 0 <= i < T and not f[i, 4:8].any():
            f[i, next((c for k, c in LOAI_LE if k in mo_ta), 6)] = 1.0
    f[:, 3] = f[:, 4:8].sum(axis=1) == 0
    f[np.arange(T), 7 + ngay.month] = 1.0
    print(f"  Ngay linh luong: {int(f[:, 0].sum())} | co le: {int(f[:, 4:8].sum())} "
          f"(Sporting/Cultural/National/Religious = {f[:, 4:8].sum(axis=0).astype(int).tolist()})")
    return f


def preprocess_favorita_data(raw_dir, n_warehouses=10, n_skus=30, min_mean_demand=0.2):
    """Favorita -> (demand (T, W, S), cua hang, SKU, khuyen mai (T, W, S)). Cung quy tac M5:
    W cua hang ban nhieu nhat tren mien train (chi xet cua hang mo suot ky du lieu), SKU co cau
    TB >= min_mean_demand o >= 80% cua hang, chon phan tang theo nhom hang tuoi song / khong.
    Bo hang ban theo can (so luong le); ngay khong co dong = 0; tra hang (so am) = 0."""
    raw = Path(raw_dir)
    path = str(raw / "train.csv")
    split = int((FAV_SPLIT - FAV_GOC).astype(int))
    items = pd.read_csv(raw / "items.csv").sort_values("item_nbr").reset_index(drop=True)
    ma = items["item_nbr"].to_numpy()
    N, T_MAX, CH = len(ma), 2000, 64                     # store_nbr 1..54

    # Luot 1: doanh so theo (cua hang, ngay), tong cau mien train theo (cua hang, SKU), so dong le
    ban_ngay, tong_train, le = np.zeros(CH * T_MAX), np.zeros(CH * N), np.zeros(N)
    print(f"Luot 1/2: doc {path} ...", flush=True)
    for d, st, it, sl, _ in _doc_favorita(path):
        j = np.searchsorted(ma, it)
        ban_ngay += np.bincount(st * T_MAX + d, sl, CH * T_MAX)
        tr = d < split
        tong_train += np.bincount(st[tr] * N + j[tr], sl[tr], CH * N)
        le += np.bincount(j, sl != np.round(sl), N)
    ban_ngay, tong_train = ban_ngay.reshape(CH, T_MAX), tong_train.reshape(CH, N)
    T = int(np.nonzero(ban_ngay.any(axis=0))[0].max()) + 1
    ngay_dong = (ban_ngay[:, :T] <= 0).sum(axis=1)
    mo_suot = np.nonzero(ngay_dong <= 0.01 * T)[0]       # chi dong vai ngay le (25/12, 1/1)
    tong_ch = ban_ngay[mo_suot, :split].sum(axis=1)
    stores = mo_suot[np.argsort(-tong_ch)[:n_warehouses]].tolist()
    print(f"  {T} ngay; {len(mo_suot)}/54 cua hang mo suot ky; chon {stores}")

    tb = tong_train[stores] / split                      # (W, N) cau TB mien train
    du_cau = (tb >= min_mean_demand).sum(axis=0) >= int(np.ceil(0.8 * n_warehouses))
    hop_le = du_cau & (le == 0)
    print(f"  SKU dat nguong cau >= {min_mean_demand} dv/ngay o >=80% cua hang: {du_cau.sum()}, "
          f"bo {int((du_cau & (le > 0)).sum())} hang ban theo can -> con {hop_le.sum()}")
    tong = pd.Series(tong_train[stores].sum(axis=0)[hop_le], index=np.nonzero(hop_le)[0])
    chon = chon_phan_tang(tong, items["perishable"], n_skus)
    print(f"  Chon {len(chon)} SKU phan tang theo hang tuoi song / khong")

    # Luot 2: chuoi ngay cua cac cap da chon
    W, S = len(stores), len(chon)
    w_of, s_of = np.full(CH, -1), np.full(N, -1)
    w_of[stores], s_of[chon] = np.arange(W), np.arange(S)
    dem, km = np.zeros(T * W * S), np.zeros(T * W * S)
    print("Luot 2/2: lay chuoi nhu cau ...", flush=True)
    for d, st, it, sl, pr in _doc_favorita(path):
        w, s = w_of[st], s_of[np.searchsorted(ma, it)]
        m = (w >= 0) & (s >= 0)
        k = (d[m] * W + w[m]) * S + s[m]
        dem += np.bincount(k, np.maximum(sl[m], 0.0), T * W * S)
        km += np.bincount(k, pr[m], T * W * S)
    demand = dem.reshape(T, W, S).astype(np.float32)
    ten_kho = [f"EC_{s}" for s in stores]
    ten_sku = [f"{items.at[j, 'family']}_{items.at[j, 'item_nbr']}" for j in chon]
    md = demand[:split].reshape(split, -1).mean(axis=0)
    print(f"  Cau TB/cap: {md.mean():.2f}  trung vi: {np.median(md):.2f}  min: {md.min():.2f}  "
          f"max: {md.max():.1f}; ty le ngay bang 0: {(demand == 0).mean():.1%}; "
          f"khuyen mai: {(km > 0).mean():.1%}")
    return demand, ten_kho, ten_sku, (km > 0).reshape(T, W, S)


def main():
    p = argparse.ArgumentParser(description="Tien xu ly du lieu nhu cau ton kho.")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--m5", action="store_true")
    p.add_argument("--favorita", action="store_true",
                   help="Bo du lieu doi chung: --raw_dir data/raw_favorita --output_dir data/processed_favorita")
    p.add_argument("--n_days", type=int, default=365)
    p.add_argument("--n_warehouses", type=int, default=10)
    p.add_argument("--n_skus", type=int, default=30)
    p.add_argument("--raw_dir", type=str, default="data/raw")
    p.add_argument("--output_dir", type=str, default="data/processed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_day", type=int, default=1050)
    p.add_argument("--min_mean_demand", type=float, default=0.2)
    p.add_argument("--sku_selection", type=str, default="stratified",
                   choices=["stratified", "top"])
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = Path(args.output_dir) / "demand_data.npy"

    if args.m5:
        print("=== CHE DO: M5 Walmart Dataset ===")
        demand, stores, items = preprocess_m5_data(
            args.raw_dir, args.n_warehouses, args.n_skus,
            args.sku_selection, args.min_mean_demand, args.split_day)
        print("Dang tao calendar features...")
        cal_feat = generate_calendar_features(args.raw_dir, n_days=demand.shape[0])
        np.save(Path(args.output_dir) / "calendar_features.npy", cal_feat)
        sd = min(args.split_day, demand.shape[0])
        md = demand[:sd].reshape(sd, -1).mean(axis=0)

        print("Dang doc gia ban that (sell_prices.csv)...")
        day_cols_all = [f"d_{i+1}" for i in range(demand.shape[0])]
        price_avg_train, price_series = load_price_data(
            args.raw_dir, stores, items, day_cols_all, args.split_day)
        np.save(Path(args.output_dir) / "price_per_pair.npy", price_avg_train)
        np.save(Path(args.output_dir) / "price_series.npy", price_series)
        price_wh_sku = price_avg_train

        meta = {"mode": "m5", "n_days": int(demand.shape[0]),
                "n_warehouses": args.n_warehouses, "n_skus": args.n_skus,
                "stores": stores, "top_items": items,
                "calendar_features_dim": 20,
                "split_day": args.split_day,
                "min_mean_demand": args.min_mean_demand,
                "sku_selection": args.sku_selection,
                # cho app Streamlit
                "mean_demand_pairs": [round(float(x), 4) for x in md],
                "mean_demand_per_warehouse": [round(float(x), 2) for x in
                                              md.reshape(args.n_warehouses, args.n_skus).sum(1)],
                # gia ban trung binh (mien train), USD/don vi hang
                "price_per_pair": [round(float(x), 4) for x in price_wh_sku.reshape(-1)]}
    elif args.favorita:
        print("=== CHE DO: Favorita (Ecuador) ===")
        demand, stores, items, km = preprocess_favorita_data(
            args.raw_dir, args.n_warehouses, args.n_skus, args.min_mean_demand)
        T, sd = demand.shape[0], int((FAV_SPLIT - FAV_GOC).astype(int))
        np.save(Path(args.output_dir) / "calendar_features.npy", lich_favorita(args.raw_dir, T))
        # Favorita khong co gia ban: gia = 1, ngay khuyen mai = 0, nen kenh "dang giam gia" cua quan
        # sat (1 - gia / gia TB) va dac trung gia cua du bao chinh la co khuyen mai.
        np.save(Path(args.output_dir) / "price_per_pair.npy", np.ones(demand.shape[1:], np.float32))
        np.save(Path(args.output_dir) / "price_series.npy", 1.0 - km.astype(np.float32))
        md = demand[:sd].reshape(sd, -1).mean(axis=0)
        meta = {"mode": "favorita", "n_days": int(T), "start_date": str(FAV_GOC),
                "n_warehouses": args.n_warehouses, "n_skus": args.n_skus,
                "stores": stores, "top_items": items, "calendar_features_dim": 20,
                "split_day": sd, "val_day": int((FAV_VAL - FAV_GOC).astype(int)),
                "min_mean_demand": args.min_mean_demand, "sku_selection": "stratified_perishable",
                "mean_demand_pairs": [round(float(x), 4) for x in md],
                "mean_demand_per_warehouse": [round(float(x), 2) for x in
                                              md.reshape(args.n_warehouses, args.n_skus).sum(1)]}
    elif args.synthetic:
        print("=== CHE DO: Synthetic Data ===")
        demand = generate_synthetic_data(args.n_days, args.n_warehouses,
                                         args.n_skus, args.seed)
        cal_feat = np.zeros((demand.shape[0], 0), dtype=np.float32)
        np.save(Path(args.output_dir) / "calendar_features.npy", cal_feat)
        md = demand.reshape(demand.shape[0], -1).mean(axis=0)
        meta = {"mode": "synthetic", "n_days": int(demand.shape[0]),
                "n_warehouses": args.n_warehouses, "n_skus": args.n_skus,
                "stores": [f"WH_{i+1}" for i in range(args.n_warehouses)],
                "top_items": [f"SKU_{j+1}" for j in range(args.n_skus)],
                "calendar_features_dim": 0,
                "split_day": min(args.split_day, int(demand.shape[0] * 0.75)),
                "mean_demand_pairs": [round(float(x), 4) for x in md],
                "mean_demand_per_warehouse": [round(float(x), 2) for x in
                                              md.reshape(args.n_warehouses, args.n_skus).sum(1)]}
    else:
        print("Vui long them --synthetic, --m5 hoac --favorita")
        return

    np.save(out_path, demand)
    print(f"Da luu: {out_path}  shape={demand.shape}")
    with open(Path(args.output_dir) / "env_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)
    print(f"Da luu metadata: {Path(args.output_dir) / 'env_config.json'}")


if __name__ == "__main__":
    main()

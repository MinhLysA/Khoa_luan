"""Trang 2 - Phiếu mua sắm: mỗi kho mỗi ngày một phiếu, duyệt cả phiếu hoặc bỏ từng dòng."""
import streamlit as st

import core

meta, arr = core.load_demo()
dates = core.test_dates(meta)
P = core.pairs(meta)
store_of = dict(zip(P["Kho"], P["Cửa hàng"]))
NGANH = core.nganh(meta)
co_gia = core.bo_info()["gia"]

LINE_COLS = ["SKU", "Tồn kho", "Hàng đang về", "Nhu cầu TB 7 ngày", "Số lượng đề nghị",
             "Ngày cần hàng"] + (["Đơn giá ($)", "Thành tiền ($)"] if co_gia else []) + ["Trạng thái"]
FMT = {"Tồn kho": "%.1f", "Hàng đang về": "%.1f", "Nhu cầu TB 7 ngày": "%.1f",
       "Số lượng đề nghị": "%d", "Đơn giá ($)": "%.2f", "Thành tiền ($)": "%.2f",
       "Số dòng": "%d", "Tổng số lượng": "%d"}
NHAN = {"Hàng đang về": "Đang về", "Nhu cầu TB 7 ngày": "Cầu TB 7 ngày", "Số lượng đề nghị": "Đề nghị",
        "Đơn giá ($)": "Đơn giá", "Thành tiền ($)": "Thành tiền ($)"}     # tên cột hiển thị gọn
COLCFG = {c: st.column_config.NumberColumn(NHAN.get(c, c), format=f) for c, f in FMT.items()}
COLCFG["Ngày cần hàng"] = st.column_config.TextColumn("Ngày cần")
COLCFG["Bỏ dòng"] = st.column_config.CheckboxColumn("Bỏ", width="small", help="Đánh dấu để bỏ dòng khỏi phiếu")

core.tieu_de(f"Phiếu mua sắm · {core.bo_info()['ten']} · {len(store_of)} cửa hàng × {len(meta['skus'])} mặt hàng",
             "Phiếu đề nghị đặt hàng",
             f"Chọn một ngày từ {dates[0]:%d/%m/%Y} đến {dates[-1]:%d/%m/%Y}: mỗi kho nhận một phiếu đề nghị."
             + ("" if co_gia else " Bộ này không có giá bán."))

with st.form("loc"):
    c1, c2, c3, c4 = st.columns([1.1, 2.2, 2, 1.2])
    ngay = c1.date_input("Ngày lập", value=dates[-1], min_value=dates[0], max_value=dates[-1],
                         format="DD/MM/YYYY")
    kho = c2.multiselect("Cửa hàng", list(store_of), placeholder="Tất cả cửa hàng",
                         format_func=lambda k: f"{k} · {store_of[k]}") or list(store_of)
    nganh = c3.multiselect("Ngành hàng", NGANH, placeholder="Tất cả ngành hàng") or NGANH
    cs = c4.selectbox("Chính sách", meta["policies"], format_func=core.hien)
    sinh = st.form_submit_button("Lập phiếu", type="primary")

if sinh or "phieu" not in st.session_state:    # mở trang lần đầu: lập ngay với bộ lọc mặc định
    dong = core.dong_de_nghi(cs, (ngay - dates[0]).days)
    dong = dong[dong["Kho"].isin(kho) & dong["Ngành"].isin(nganh)]
    st.session_state.phieu = {"ngay": ngay, "cs": cs, "df": core.lap_phieu(dong, ngay)}
    st.session_state.ver = st.session_state.get("ver", 0) + 1

phieu = st.session_state.phieu

df = phieu["df"]
if df.empty:
    st.info("Chính sách không đề nghị đặt hàng cho kho và ngành hàng đã chọn trong ngày này.")
    st.stop()

with st.container(key="the_ds_phieu"):
    core.muc(1, "Danh sách phiếu", f"{core.hien(phieu['cs'])} · lập ngày {phieu['ngay']:%d/%m/%Y}")
    st.dataframe(core.tom_tat_phieu(df), hide_index=True, column_config=COLCFG)

if thong_bao := st.session_state.pop("thong_bao", None):
    st.toast(thong_bao)
with st.container(key="the_chi_tiet_phieu"):
    h1, h2 = st.columns([2, 1], vertical_alignment="bottom")
    ma = h2.selectbox("Mở phiếu", list(df["Mã phiếu"].unique()))
    mo = df[df["Mã phiếu"] == ma]
    with h1:
        core.muc(2, "Chi tiết phiếu", core.tom_tat_phieu(mo)["Trạng thái"].iloc[0])
    view = mo[LINE_COLS].copy()
    view.insert(0, "Bỏ dòng", mo["Trạng thái"] == "Đã bỏ")
    ed = st.data_editor(view, hide_index=True, column_config=COLCFG,
                        disabled=[c for c in view.columns if c != "Bỏ dòng"],
                        key=f"ed_{ma}_{st.session_state.get('ver', 0)}")

with st.container(horizontal=True, gap="small"):
    duyet_bam = st.button("Duyệt phiếu", type="primary")
    tu_choi_bam = st.button("Từ chối phiếu")
if duyet_bam:
    bo = ed["Bỏ dòng"].to_numpy()
    df.loc[mo.index[bo], "Trạng thái"] = "Đã bỏ"
    df.loc[mo.index[~bo], "Trạng thái"] = "Đã duyệt"
    st.session_state.thong_bao = f"Đã duyệt {ma}: {int((~bo).sum())} dòng gửi phòng mua hàng, bỏ {int(bo.sum())} dòng."
if tu_choi_bam:
    # Tu choi ca phieu: khong dong nao duoc gui, bo qua cac o "Bo dong"
    df.loc[mo.index, "Trạng thái"] = "Từ chối"
    st.session_state.thong_bao = f"Đã từ chối {ma}: không dòng nào được gửi phòng mua hàng."
if duyet_bam or tu_choi_bam:
    st.session_state.ver += 1
    st.rerun()

st.caption("Phiếu dừng ở bước gửi phòng mua hàng.")
duyet = df[df["Trạng thái"] == "Đã duyệt"].assign(**{"Ngày lập": f"{phieu['ngay']:%Y-%m-%d}",
                                                     "Chính sách": core.hien(phieu["cs"])})
st.download_button("Tải các dòng đã duyệt (CSV)", disabled=duyet.empty,
                   data=duyet[["Mã phiếu", "Ngày lập", "Kho", "Chính sách"] + LINE_COLS]
                   .to_csv(index=False).encode("utf-8-sig"),
                   file_name=f"phieu_da_duyet_{phieu['ngay']:%Y%m%d}.csv", mime="text/csv")

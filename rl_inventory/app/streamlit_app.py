"""
app/streamlit_app.py
====================
Demo "Mô phỏng chính sách đặt hàng lại đa kho bằng PS-IPPO" - CHỈ INFERENCE:
nạp app/demo_data/best_model.pth, chạy deterministic trên miền test, không có
đường code nào gọi huấn luyện.

Tệp này chỉ làm điều hướng. Mỗi trang một tệp trong app/pages_/; phần nạp mô
hình và mô phỏng nằm trong app/core.py.

    python run.py demo_data      # một lần: đóng gói app/demo_data/
    python run.py app
"""
import streamlit as st

import core

st.set_page_config(page_title="Mô phỏng chính sách đặt hàng", page_icon=str(core.APP / "logo_icon.png"),
                   layout="wide")
st.markdown(core.CSS, unsafe_allow_html=True)
st.logo(str(core.APP / "logo.png"), size="large", icon_image=str(core.APP / "logo_icon.png"))

pg = st.navigation([
    st.Page("pages_/tong_quan.py", title="Kết quả", default=True),
    st.Page("pages_/don_dat_hang.py", title="Đơn đặt hàng"),
    st.Page("pages_/chi_tiet_cap.py", title="Chi tiết một mặt hàng"),
    st.Page("pages_/so_sanh.py", title="So sánh chi tiết"),
    st.Page("pages_/soc_cau.py", title="Kịch bản tăng cầu"),
], position="top")

core.chon_bo()
if not (core.bo_info()["dir"] / "meta.json").exists():
    st.error("Chưa có gói dữ liệu của bộ này. Chạy `python run.py demo_data` một lần rồi mở lại.")
    st.stop()
pg.run()

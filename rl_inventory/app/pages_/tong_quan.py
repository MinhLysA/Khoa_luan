"""Trang 1 - Kết quả: các câu hỏi chính của đề tài cho bộ dữ liệu đang chọn, mỗi câu một thẻ thanh ngang.
Số liệu đọc từ results/ (đánh giá mô hình đã huấn luyện), câu trả lời sinh từ số liệu, không hardcode.
Thẻ nào bộ dữ liệu chưa có số liệu thì không hiện; các thẻ xếp lưới hai cột, cùng hàng cao bằng nhau."""
import numpy as np
import streamlit as st

import core

meta, _ = core.load_demo()
muc_dv = float(meta["env"]["muc_dv"])
dates = core.test_dates(meta)
ten_bo = core.bo_info()["ten"]
sm = core.summary()
ms = core.kq("multiseed")
qm = core.quy_mo()
rq3 = core.kq("phan_thuong")
fs = core.kq("du_bao")
soc = core.shock_results()
that = core.soc_that()

# Nhãn lời thường cho nhóm quy mô cầu và biến thể phần thưởng (chỉ là tên, số vẫn đọc từ file)
NHOM = {"Rất thấp (<0,5)": ("Bán rất chậm", "dưới 0,5 sản phẩm/ngày"), "Thấp (0,5-2)": ("Bán chậm", "0,5–2 sản phẩm/ngày"),
        "Trung bình (2-10)": ("Bán vừa", "2–10 sản phẩm/ngày"), "Cao (>=10)": ("Bán chạy", "từ 10 sản phẩm/ngày")}
RQ3 = {"abl_ref": ("Cách của đề tài", "thưởng riêng từng mặt hàng"),
       "abl_global": ("Thưởng chung", "cả mạng chung một điểm thưởng"),
       "abl_q3": ("Bỏ chuẩn hóa thưởng", "không cân theo quy mô mặt hàng")}



def chip_dap_ung(f):
    return core.chip(f"đáp ứng {core.pct(f)}", "" if f >= muc_dv else "warn")


if sm is None:
    core.tieu_de(f"Kết quả · {ten_bo}", "Kết quả đề tài")
    core.no_data("kết quả đánh giá mô hình chính")
    st.stop()

df, stat, raw = sm
per = stat.get("per_baseline", {})
ip = df.loc["IPPO"]
cao_nhat = ip.fill_rate_mean >= df["fill_rate_mean"].max()
n_ht = stat.get("n_lan", 1)
core.tieu_de(f"Kết quả · {ten_bo} · {len(meta['stores'])} cửa hàng × {len(meta['skus'])} mặt hàng",
             "Kết quả đề tài",
             f"{len(dates)} ngày bán hàng mô hình chưa từng thấy khi học"
             + (f". Số của PS‑IPPO là trung bình {n_ht} lần huấn luyện." if n_ht > 1 else "."))

# --------------------------------------------------------------------------- #
# Bốn số chính: trung bình các lần huấn luyện độc lập (như báo cáo); thiếu thì một lần
# --------------------------------------------------------------------------- #
fill_tb, cost_tb = ip.fill_rate_mean, ip.total_cost_mean
k = st.columns(4, gap="medium")
k[0].markdown(core.kpi("Đáp ứng nhu cầu khách", core.pct(fill_tb),
                       f"Mục tiêu {core.pct(muc_dv, 0)}" + (", cao nhất" if cao_nhat else ""),
                       "good" if fill_tb >= muc_dv else "warn"), unsafe_allow_html=True)
k[1].markdown(core.kpi("Tổng chi phí", core.num(cost_tb),
                       f"trung bình {n_ht} lần huấn luyện" if n_ht > 1 else "đơn vị chi phí trong mô phỏng"),
              unsafe_allow_html=True)
for col, b in zip(k[2:], ["(s,S)", "EOQ"]):
    if ms and b in ms["gap_vs_baseline"]:
        gv = ms["gap_vs_baseline"][b]
        g, ghi = gv["mean"], f"rẻ hơn ở {gv['n_seeds_re_hon']}/{gv['n_seeds']} lần huấn luyện"
    elif b in per:
        g, ghi = per[b]["gap_percent"], f"rẻ hơn ở {per[b]['n_ippo_cheaper']}/{per[b]['n']} lượt chạy"
    else:
        continue
    col.markdown(core.kpi(f"So với {b}", f"{'rẻ hơn' if g < 0 else 'đắt hơn'} {core.num(abs(g), 1)}%",
                          ghi, "good" if g < 0 else "warn"), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Các thẻ hỏi–đáp (mỗi hàm vẽ một thẻ; thiếu số liệu thì không đưa vào lưới)
# --------------------------------------------------------------------------- #
def the_chi_phi():
    re_, dat_, ngang, dong = [], [], [], []
    for p in df.sort_values("total_cost_mean").index:
        t, phu = core.ten_cs(p)
        chip = core.chip("mô hình đề tài", "me") if p == "IPPO" else ""
        if p != "IPPO" and p in per:
            g, ro = per[p]["gap_percent"], per[p]["ro"]
            if not ro:
                chip = core.chip("ngang PS‑IPPO")
                ngang.append(p)
            elif g < 0:
                chip = core.chip(f"PS‑IPPO rẻ hơn {core.num(-g, 1)}%", "good")
                re_.append(p)
            else:
                chip = core.chip(f"PS‑IPPO đắt hơn {core.num(g, 1)}%", "warn")
                dat_.append(p)
        dong.append(dict(ten=t, phu=phu, chip=chip, v=df.loc[p, "total_cost_mean"],
                         nhan=core.num(df.loc[p, "total_cost_mean"]), me=p == "IPPO"))
    dap = [f"{t} <b>{len(x)}</b> cách" for t, x in (("Rẻ hơn rõ", re_), ("ngang", ngang), ("đắt hơn", dat_)) if x]
    core.the_hoi("q1", "PS‑IPPO có đặt hàng rẻ hơn không?", ", ".join(dap) + ".", core.thanh(dong),
                 f"Tổng chi phí, trung bình {raw['meta']['n_episodes']} lượt chạy. Thanh ngắn hơn là rẻ hơn.")


def the_dap_ung():
    lo = 0.6
    dong = [dict(ten=core.hien(p), phu=core.ten_cs(p)[1], v=df.loc[p, "fill_rate_mean"], nhan=core.pct(df.loc[p, "fill_rate_mean"]),
                 me=p == "IPPO", chip="" if df.loc[p, "fill_rate_mean"] >= muc_dv else core.chip("dưới mục tiêu", "warn"))
            for p in df.sort_values("fill_rate_mean", ascending=False).index]
    core.the_hoi("q2", "PS‑IPPO có phục vụ khách tốt hơn không?",
                 f"Đáp ứng <b>{core.pct(ip.fill_rate_mean)}</b> nhu cầu" + (", <b>cao nhất</b>." if cao_nhat else "."),
                 core.thanh(dong, lo=lo, hi=1.0, moc=muc_dv),
                 f"Vạch đỏ: mục tiêu {core.pct(muc_dv, 0)}. Thanh tính từ {core.pct(lo, 0)}.")


def the_soc(key, hoi, b, mo_dau, ghi):
    """Thẻ kịch bản sốc (nhân tạo hoặc có thật): mức đáp ứng trong sốc, nhãn chi phí mỗi ngày."""
    kq = {p: v for p, v in b.items() if "cùng mức" not in p}
    trong = {p: v["Trong sốc"]["fill_rate"] for p, v in kq.items()}
    cpd = {p: v["Trong sốc"]["cost_per_day"] for p, v in kq.items()}
    re_nhat = min(cpd, key=cpd.get)
    dong = [dict(ten=core.hien(p), phu=core.ten_cs(p)[1], v=trong[p], nhan=core.pct(trong[p]), me=p == "IPPO",
                 chip=core.chip(f"{core.num(cpd[p])}/ngày" + (" · rẻ nhất" if p == re_nhat else ""),
                                "good" if p == re_nhat else "") if p in ("IPPO", re_nhat) else "")
            for p in sorted(kq, key=lambda p: -trong[p])]
    hang = sorted(trong.values(), reverse=True).index(trong["IPPO"]) + 1
    hang_cp = sorted(cpd.values()).index(cpd["IPPO"]) + 1
    dap = (f"{mo_dau}: đáp ứng <b>{core.pct(trong['IPPO'])}</b> (thứ {hang}/{len(trong)}), "
           + ("<b>chi phí thấp nhất</b>." if hang_cp == 1 else f"chi phí thứ {hang_cp}/{len(cpd)}."))
    core.the_hoi(key, hoi, dap, core.thanh(dong, lo=0.6, hi=1.0, moc=muc_dv),
                 ghi + f" Số bên phải: mức đáp ứng; nhãn: chi phí mỗi ngày; vạch đỏ: mục tiêu {core.pct(muc_dv, 0)}.")


def the_soc_nhan_tao():
    _, b2 = soc
    f = next(iter(b2["results"]))
    the_soc("q4", "Khi nhu cầu tăng đột ngột thì sao?", b2["results"][f],
            f"Nhu cầu ×{core.num(float(f), 1)} trong {b2['len']} ngày",
            "Không cách nào được báo trước.")


def the_soc_that():
    ngay = dates[that["start"] - meta["val_day"]]
    the_soc("q9", f"Khi {core.bo_info()['soc_that']} thật xảy ra thì sao?", that["results"],
            f"{that['len']} ngày từ {ngay:%d/%m/%Y}",
            "Cú sốc có thật trong dữ liệu.")


def the_quy_mo():
    qm_ = qm[0]
    so = next(p for p in qm_ if p != "IPPO")
    dong, tot, kem = [], [], []
    for gr, v in qm_["IPPO"].items():
        ten, phu = NHOM.get(gr, (gr, ""))
        a, b = v["fill"], qm_[so][gr]["fill"]
        (tot if a > b else kem).append(ten.lower().removeprefix("bán "))
        dong += [dict(nhom=f"{ten} · {phu} · {v['n_pairs']} cặp"),
                 dict(ten=core.hien("IPPO"), v=a, nhan=core.pct(a), me=True,
                      chip=core.chip(f"{'+' if a > b else '−'}{core.num(abs(a - b) * 100, 1)} điểm", "good" if a > b else "warn")),
                 dict(ten=so, v=b, nhan=core.pct(b))]
    dap = []
    if tot:
        dap.append(f"<b>Tốt hơn</b> {so} ở hàng bán {' và '.join(tot)}")
    if kem:
        dap.append(f"<b>kém hơn</b> ở hàng bán {' và '.join(kem)}")
    core.the_hoi("q3", "Hàng bán chậm và bán chạy khác nhau thế nào?", ", ".join(dap) + ".",
                 core.thanh(dong, lo=0.6, hi=1.0, moc=muc_dv),
                 f"Mức đáp ứng theo tốc độ bán. Vạch đỏ: mục tiêu {core.pct(muc_dv, 0)}.")


def the_on_dinh():
    cs = [(s, v["cost"], v["fill"]) for s, v in ms["seeds"].items()]
    dong = [dict(ten=f"Lần huấn luyện {i}", v=c, nhan=core.num(c), me=True, chip=chip_dap_ung(f))
            for i, (_, c, f) in enumerate(cs, 1)]
    c = [x[1] for x in cs]
    core.the_hoi("q5", "Huấn luyện lại thì kết quả có giữ được không?",
                 f"Chi phí {len(c)} lần chỉ chênh nhau <b>{core.num((max(c) - min(c)) / np.mean(c) * 100, 1)}%</b>.",
                 core.thanh(dong, lo=0, hi=max(c) * 1.05),
                 "Mỗi lần khởi tạo ngẫu nhiên khác nhau.")


def the_phan_thuong():
    tb = {t: np.mean([r["cost"] for r in v["seeds"].values()]) for t, v in rq3.items()}
    goc = tb.get("abl_ref")
    dong = [dict(ten=RQ3.get(t, (t, ""))[0], phu=RQ3.get(t, (t, ""))[1], v=c, nhan=core.num(c), me=t == "abl_ref",
                 chip=core.chip("mô hình đề tài", "me") if t == "abl_ref" else
                 core.chip(f"gấp {core.num(c / goc, 1)} lần", "warn") if goc else "")
            for t, c in tb.items()]
    xau = [(RQ3.get(t, (t, ""))[0].lower(), c / goc) for t, c in tb.items() if goc and t != "abl_ref"]
    core.the_hoi("q6", "Cách tính điểm thưởng có quan trọng không?",
                 "Có: đổi cách tính làm chi phí <b>gấp " + " đến ".join(core.num(r, 1) for _, r in sorted(xau, key=lambda x: x[1]))
                 + " lần</b>.",
                 core.thanh(dong),
                 "Các biến thể học cùng số lượt.")


def the_du_bao():
    c_fs = fs["ippo_cost_mean"]
    dong = [dict(ten="PS‑IPPO kết hợp dự báo", phu=f"trung bình {len(fs['seeds'])} lần huấn luyện", v=c_fs,
                 nhan=core.num(c_fs), me=True, chip=chip_dap_ung(fs["ippo_fill_mean"])),
            dict(ten=core.hien("IPPO"), phu="mô hình chính, không có dự báo", v=cost_tb, nhan=core.num(cost_tb),
                 chip=chip_dap_ung(fill_tb))]
    dong += [dict(ten=p, phu=core.ten_cs(p)[1], v=df.loc[p, "total_cost_mean"], nhan=core.num(df.loc[p, "total_cost_mean"]),
                  chip=chip_dap_ung(df.loc[p, "fill_rate_mean"]))
             for p in df.sort_values("total_cost_mean").index if p != "IPPO"]
    gv = fs["gap_vs_baseline"]
    co_dien = [b for b in gv if "dự báo" not in b]
    re_ca = [b for b in co_dien if gv[b]["n_seeds_re_hon"] == gv[b]["n_seeds"]]
    dap = f"Chi phí {'giảm' if c_fs < cost_tb else 'tăng'} <b>{core.num(abs(c_fs - cost_tb) / cost_tb * 100, 1)}%</b>"
    if co_dien and len(re_ca) == len(co_dien):
        dap += ", rẻ hơn <b>mọi cách truyền thống</b>"
    if "Newsvendor dự báo" in gv:
        g = gv["Newsvendor dự báo"]
        dap += (f", {'ngang' if g['n_seeds_significant'] < g['n_seeds'] else ('rẻ hơn' if g['mean'] < 0 else 'đắt hơn')}"
                " Newsvendor dùng cùng dự báo")
    core.the_hoi("q7", "Kết hợp dự báo nhu cầu giúp được gì?", dap + ".", core.thanh(dong, lo=0),
                 "Tác tử chọn mức an toàn trên nền dự báo ba ngày tới.")


core.luoi([the_chi_phi, the_dap_ung,
           the_soc_nhan_tao if soc else None, the_soc_that if that else None,
           the_quy_mo if qm else None, the_on_dinh if ms else None,
           the_phan_thuong if rq3 else None])
if fs:                                     # thẻ dài nhất: luôn trải hết bề ngang ở cuối
    the_du_bao()

# --------------------------------------------------------------------------- #
# Báo cáo tổng hợp theo cửa hàng / ngành hàng (chỉ đọc kết quả mô phỏng, không điều khiển tác tử)
# --------------------------------------------------------------------------- #
with st.container(key="the_tong_hop"):
    core.muc("Σ", "Tổng hợp theo cửa hàng hoặc ngành hàng", f"{len(dates)} ngày mô phỏng")
    P = core.pairs(meta)
    t1, t2, _ = st.columns([1.3, 1.3, 2.4])
    cs = t1.selectbox("Cách đặt hàng", meta["policies"], key="th_cs", format_func=core.hien)
    theo = t2.selectbox("Gom theo", ["Cửa hàng", "Ngành hàng"], key="th_theo")
    ro = core.rollout(cs)
    dem = core.load_demo()[1]["demand"].reshape(len(dates), -1)
    d = P.assign(nhu_cau=dem.sum(0), thieu=ro["stockout"].sum(0), dat=ro["order"].sum(0),
                 ngay_dat=(ro["order"] > 0).sum(0), ton=ro["inv"].mean(0))
    g = d.groupby("Cửa hàng" if theo == "Cửa hàng" else "Ngành")
    tb = g.agg(nhu_cau=("nhu_cau", "sum"), thieu=("thieu", "sum"), dat=("dat", "sum"),
               ngay_dat=("ngay_dat", "sum"), ton=("ton", "sum"), cap=("pair", "count"))
    tb["Đáp ứng nhu cầu"] = 1 - tb.thieu / tb.nhu_cau
    tb = tb.rename(columns={"cap": "Số cặp", "ton": "Tồn kho TB (đv)", "dat": "Tổng lượng đặt",
                            "ngay_dat": "Số lần đặt", "thieu": "Thiếu hàng (đv)"})
    if theo == "Cửa hàng":
        tb = tb.reindex(meta["stores"])                     # đúng thứ tự cửa hàng của dữ liệu
    tb.index.name = theo
    tb.loc["Toàn mạng"] = [tb["nhu_cau"].sum(), tb["Thiếu hàng (đv)"].sum(), tb["Tổng lượng đặt"].sum(),
                           tb["Số lần đặt"].sum(), tb["Tồn kho TB (đv)"].sum(), tb["Số cặp"].sum(),
                           1 - tb["Thiếu hàng (đv)"].sum() / tb["nhu_cau"].sum()]
    tb = tb[["Số cặp", "Đáp ứng nhu cầu", "Thiếu hàng (đv)", "Tồn kho TB (đv)", "Tổng lượng đặt", "Số lần đặt"]]
    st.markdown(core.bang(tb, {"Đáp ứng nhu cầu": core.pct, **{c: core.num for c in tb.columns if c != "Đáp ứng nhu cầu"}},
                          dam="Toàn mạng"), unsafe_allow_html=True)

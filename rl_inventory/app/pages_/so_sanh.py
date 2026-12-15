"""Trang 4 - So sánh chi tiết: cơ cấu chi phí và chênh lệch PS-IPPO so với từng chính sách truyền thống.
Số liệu đọc từ results/ (không hardcode)."""
import streamlit as st

import core

meta, _ = core.load_demo()
muc_dv = float(meta["env"]["muc_dv"])
sm = core.summary(meta)
iso = core.cung_muc()
MAU = ["var(--bar)", "#EF8A3C", "#4361F5", "#9B7BE0"]          # lưu kho, thiếu hàng, đặt hàng, tràn kho

core.tieu_de(f"So sánh · {core.bo_info()['ten']} · số liệu chi tiết", "So sánh chi tiết",
             "Chi phí gồm những gì và PS‑IPPO chênh bao nhiêu so với từng cách."
             + (f" Số của PS‑IPPO là trung bình {sm[1]['n_lan']} lần huấn luyện." if sm and sm[1].get("n_lan", 1) > 1 else ""))
if sm is None:
    core.no_data("kết quả đánh giá mô hình chính")
    st.stop()
df, stat, raw = sm
per = stat.get("per_baseline", {})
n_ht = stat.get("n_lan", 1)

che_do = st.segmented_control("So sánh", ["Mỗi cách dùng thông số tốt nhất", "Cùng mức phục vụ với PS‑IPPO"],
                              default="Mỗi cách dùng thông số tốt nhất", required=True, label_visibility="collapsed")

if che_do.startswith("Mỗi cách"):
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        thu_tu = df.sort_values("total_cost_mean").index
        cao = df["total_cost_mean"].max()
        dong = ""
        for p in thu_tu:
            r = df.loc[p]
            doan = "".join(f'<span title="{ten}: {core.num(r[f"{k}_mean"])}" style="width:{r[f"{k}_mean"] / r.total_cost_mean * 100:.2f}%;'
                           f'background:{m}"></span>' for (k, ten), m in zip(core.COST_PARTS, MAU))
            dong += (f'<div class="stk-r{" me" if p == "IPPO" else ""}"><div class="n">{core.hien(p)}</div>'
                     f'<div class="stk" style="width:{r.total_cost_mean / cao * 100:.1f}%">{doan}</div>'
                     f'<div class="v">{core.num(r.total_cost_mean)}</div></div>')
        chu = "".join(f'<span><i style="background:{m}"></i>{ten}</span>' for (_, ten), m in zip(core.COST_PARTS, MAU))
        ip = df.loc["IPPO"]
        core.the_hoi("co_cau", "Chi phí gồm những gì?",
                     f"PS‑IPPO giữ nhiều hàng hơn để ít thiếu hàng: lưu kho <b>{core.pct(ip.holding_cost_mean / ip.total_cost_mean, 0)}</b>, "
                     f"thiếu hàng <b>{core.pct(ip.stockout_cost_mean / ip.total_cost_mean, 0)}</b> chi phí.",
                     f'<div class="chu-mau">{chu}</div><div class="stk-ds">{dong}</div>',
                     f"Trung bình {raw['meta']['n_episodes']} lượt chạy. Rê chuột vào thanh để xem số.")
    with c2:
        hang = ""
        for p, t in sorted(per.items(), key=lambda x: x[1]["gap_percent"]):
            g, ro = t["gap_percent"], t["ro"]
            kl = (core.chip("rẻ hơn rõ", "good") if ro and g < 0 else
                  core.chip("đắt hơn rõ", "warn") if ro else core.chip("ngang nhau"))
            hang += (f"<tr><th>{p}</th><td>{'+' if g > 0 else '−'}{core.num(abs(g), 1)}%</td>"
                     f"<td>{t['n_ippo_cheaper']}/{t['n']}</td><td>{kl}</td></tr>")
        core.the_hoi("bang", "PS‑IPPO chênh bao nhiêu so với từng cách?",
                     "Âm là PS‑IPPO rẻ hơn. “Rõ”: lặp lại ở mọi lần huấn luyện, không do may rủi.",
                     '<table class="bang"><thead><tr><th>Cách đặt hàng</th><th>Chênh</th>'
                     f'<th>Lượt rẻ hơn</th><th>Kết luận</th></tr></thead><tbody>{hang}</tbody></table>',
                     f"{raw['meta']['n_episodes']} lượt chạy" + (f" × {n_ht} lần huấn luyện." if n_ht > 1 else "."))
elif iso is None:
    core.no_data("so sánh khi các cách khác phục vụ ngang PS‑IPPO")
else:
    ip = iso["ket_qua"]["IPPO"]
    dong = [dict(ten=core.hien("IPPO"), phu=f"đáp ứng {core.pct(ip['fill'])}", v=ip["cost"], nhan=core.num(ip["cost"]), me=True)]
    for p, r in iso["ket_qua"].items():
        if p == "IPPO":
            continue
        if r.get("cost") is None:
            dong.append(dict(ten=p, phu=core.ten_cs(p)[1], v=0, nhan="—",
                             chip=core.chip("không đạt mức này" if not r["dat"] else
                                            f"chỉ đạt {r['dat']}/{r['n']} lần", "warn")))
            continue
        g = (ip["cost"] / r["cost"] - 1) * 100
        dong.append(dict(ten=p, phu=core.ten_cs(p)[1], v=r["cost"], nhan=core.num(r["cost"]),
                         chip=core.chip(f"PS‑IPPO {'rẻ hơn' if g < 0 else 'đắt hơn'} {core.num(abs(g), 1)}%",
                                        "good" if g < 0 else "warn")))
    core.the_hoi("iso", "Nếu các cách khác cũng phục vụ khách tốt như PS‑IPPO thì sao?",
                 f"Các cách khác được chỉnh để cũng đáp ứng <b>{core.pct(iso['target_fill'])}</b> nhu cầu, rồi so chi phí.",
                 core.thanh(dong),
                 "Khi không có thông số đạt đúng mức này, chi phí được nội suy.")

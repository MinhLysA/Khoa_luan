"""
configs/make_configs.py
=======================
Sinh cac config ablation tu config.yaml: moi file CHI KHAC config chinh dung
MOT thay doi (nguyen tac ablation). Chay lai moi khi sua config.yaml:

    python configs/make_configs.py
"""
import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = [3, 8, 9, 10, 23, 25]          # 6 SKU trai deu thu hang quy mo cau
TRAIN_SKUS = [i for i in range(30) if i not in HOLDOUT]

ABLATIONS = {
    # ten file              : (mo ta, ham sua config)
    "ablation_global_reward": ("RQ3: phan thuong toan cuc (team reward) thay vi cuc bo",
                               lambda c: c["env"].update(reward_mode="global")),
    "ablation_q3_no_reward_norm": ("RQ3: tat chuan hoa phan thuong theo cap",
                                   lambda c: c["env"].update(normalize_reward_per_pair=False)),
    "ablation_reward_demand_scaled": ("Phat SLA kieu cu (ty le mean_demand)",
                                      lambda c: c["env"].update(service_penalty_mode="demand")),
    # Tat ca value norm: loi v1 la gradient value loss CHUA chuan hoa lan at
    # policy loss tren than chung; con value norm thi loi do bi che mat.
    "ablation_shared_trunk": ("Actor/Critic dung chung than mang, khong chuan hoa value (tai hien v1)",
                              lambda c: c["ppo"].update(shared_trunk=True, use_value_norm=False)),
    "ablation_drop_calendar": ("Tat 27 chieu dac trung lich",
                               lambda c: c["env"].update(obs_drop=["calendar"])),
    "ablation_drop_warehouse": ("Tat 2 tin hieu cap kho (muc day, ty trong)",
                                lambda c: c["env"].update(obs_drop=["warehouse"])),
    "ablation_event_lookahead": ("Them 2 dac trung su kien sap toi",
                                 lambda c: c["env"].update(include_event_lookahead=True)),
    "ablation_warm_start": ("Khoi tao lich su cau bang du lieu that",
                            lambda c: c["env"].update(warm_start_history=True)),
    "holdout_train": ("Hold-out: huan luyen tren 24 SKU",
                      lambda c: c["env"].update(sku_indices=TRAIN_SKUS)),
    "holdout_eval": ("Hold-out: danh gia tren 6 SKU chua gap khi huan luyen",
                     lambda c: c["env"].update(sku_indices=HOLDOUT)),
}

# Duong bien chi phi - muc phuc vu: chi doi phi_dv
PHI = {"05": 0.5, "10": 1.0, "20": 2.0, "60": 6.0, "100": 10.0}
for _k, _v in PHI.items():
    ABLATIONS[f"service_penalty_{_k}"] = (f"He so phat muc phuc vu phi_dv = {_v}",
                              lambda c, v=_v: c["env"].update(phi_dv=v))

# Cau 4 (he so an toan tren nen du bao): co dinh z thi trung Newsvendor du bao, nen RL chi phai hoc phan dieu
# chinh theo trang thai. z_levels, entropy va phi_dv chon tren mien val: luoi hep va entropy thap
# de tac tu khong chon z gan ngau nhien khi tin hieu loi the nho
def du_bao(c):
    c["env"].update(include_forecast=True, phi_dv=1.0)
    c["ppo"].update(action_mode="base_stock", ent_coef=0.005, ent_coef_end=0.0005,
                    base_stock=dict(z_levels=[0.0, 0.2, 0.4, 0.6, 0.8, 1.2], lead_time=3.0, du_bao=True))


ABLATIONS["forecast_safety_factor"] = ("Tac tu chon he so an toan tren nen du bao", du_bao)


# Dat bu theo lich su cau (12/2026): nhu du_bao nhung KHONG dung du bao - muc tieu = cau TB 7 ngay x L
# + z * do lech 7 ngay x sqrt(L). Che do direct dat luong co dinh theo cau TB doan train, khong biet ton kho
# va suc chua -> tran kho o suc chua 4 ngay va ton thua khi cau giam. lead_time 4 lay tu Newsvendor da tinh
# chinh (cr 0,6, L = 4). Ban 2 (chon tren mien val, z co dinh): phi_dv = 3 nhu mo hinh chinh (ban 1 dung 1,0:
# fill 87%, chi 30% cap dat 85%); z toi 1,6 vi mat hang ban cham can z ~ 0,8-1,6 moi dat 85% (z = -0,25 bi
# z = 0 troi hon ca chi phi lan fill nen bo); kappa 1,2 cat don theo cho trong cua kho: z = 1,2 tu 1,90 trieu,
# tran kho 10,5% xuong 1,71 trieu, tran 1,1% (kappa 1,0 cat qua tay, fill khong qua 86%).
def dat_bu_lich_su(c):
    c["ppo"].update(action_mode="base_stock", ent_coef=0.005, ent_coef_end=0.0005,
                    base_stock=dict(z_levels=[0.0, 0.25, 0.5, 0.8, 1.2, 1.6], lead_time=4.0, du_bao=False,
                                    kappa=1.2))


ABLATIONS["base_stock_history"] = ("Tac tu chon he so an toan, dat bu theo lich su cau (khong du bao)",
                                   dat_bu_lich_su)


def dieu_kien(ten, mo_ta, ket_hop_du_bao=False, thu_muc=None, dat_bu=False, **env):
    """Moi truong khac moi truong goc, ket qua (va tham so baseline tinh chinh lai) o thu muc rieng.
    ket_hop_du_bao: dung cau hinh PS-IPPO ket hop du bao; dat_bu: dat bu theo lich su cau;
    thu_muc: dung chung thu muc ket qua voi dieu kien cung moi truong (cung tham so baseline).
    supply_hide_obs: giu 44 chieu cua mo hinh chinh de danh gia zero-shot, tran nguon cung van ap dung."""
    def cap_nhat(c):
        if ket_hop_du_bao:
            du_bao(c)
        if dat_bu:
            dat_bu_lich_su(c)
        c["env"].update(env)
        c["paths"].update(results_dir=f"results/{thu_muc or ten}")
    ABLATIONS[ten] = (mo_ta, cap_nhat)


# Muc nguon cung do bang chinh sach co san: 2 lan cau TB lam fill giam khoang 4 diem, duoi 1,5 lan
# thi khong chinh sach nao giu duoc 85% vi don dat theo lo hay vuot tran ngay
dieu_kien("shared_supply_tight", "Nguon cung chung cang", supply_cover=2.0, supply_hide_obs=True)
dieu_kien("shared_supply_mild", "Nguon cung chung vua", supply_cover=3.0, supply_hide_obs=True)

# ---- Dot cai tien (12/2026) ----
# T1: PS-IPPO ket hop du bao duoi nguon cung chung, zero-shot, dung chung thu muc (va baseline) voi mo hinh chinh
for _ten, _rho in (("tight", 2.0), ("mild", 3.0)):
    dieu_kien(f"shared_supply_{_ten}_fs", f"PS-IPPO ket hop du bao, nguon cung chung {_ten}",
              ket_hop_du_bao=True, thu_muc=f"shared_supply_{_ten}", supply_cover=_rho, supply_hide_obs=True)
# T3: HUAN LUYEN lai o suc chua 4 va 8 ngay cau (goc 5); mo hinh chinh va ket hop du bao dung chung thu muc
for _d in (4, 8):
    dieu_kien(f"capacity_{_d}", f"Suc chua {_d} ngay cau, huan luyen lai", capacity_cover_days=float(_d))
    dieu_kien(f"capacity_{_d}_fs", f"Suc chua {_d} ngay cau, PS-IPPO ket hop du bao, huan luyen lai",
              ket_hop_du_bao=True, thu_muc=f"capacity_{_d}", capacity_cover_days=float(_d))
dieu_kien("capacity_4_bs", "Suc chua 4 ngay cau, dat bu theo lich su cau, huan luyen lai",
          dat_bu=True, thu_muc="capacity_4", capacity_cover_days=4.0)
# H1: phat Lagrange theo tung cap (lambda_i cap nhat bang PID theo fill cua so 30 ngay). KI nho vi lambda
# giu qua cac tap va cap nhat 12 lan moi tap: phai cham hon toc do chinh sach thay doi.
ABLATIONS["lagrange_per_pair"] = ("Phat muc phuc vu Lagrange theo tung cap, PID (1,0; 0,05; 0)",
                                  lambda c: c["env"].update(lagrange_per_pair=True, lagrange=dict(
                                      kp=1.0, ki=0.05, kd=0.0, lambda_max=20.0)))
# H3: Critic thay ngu canh cac SKU cung kho (huan luyen tap trung theo kho, thuc thi van phan tan)
ABLATIONS["critic_warehouse"] = ("Critic co ngu canh theo kho",
                                 lambda c: c["ppo"].update(critic_context="warehouse", batch_mode="warehouse",
                                                           warehouse_skus=c["env"]["n_skus"]))

# Bo du lieu doi chung Favorita (Ecuador): giu nguyen moi truong va sieu tham so, chi doi du lieu
# (scripts/data_preprocessing.py --favorita). Du bao rieng o results/favorita.
def favorita(c, ket_hop_du_bao=False):
    meta = json.loads((ROOT / "data/processed_favorita/env_config.json").read_text(encoding="utf-8"))
    if ket_hop_du_bao:
        du_bao(c)
    c["paths"].update(data_dir="data/processed_favorita", results_dir="results/favorita")
    c["env"].update(warehouse_stores=meta["stores"], split_day=meta["split_day"], val_day=meta["val_day"],
                    forecast_dir="results/favorita")


# Tac tu theo nganh hang (10 kho x 3 nganh = 30 tac tu) / phong ban (10 x 7 = 70), thi nghiem tham do 12/2026
ABLATIONS["ablation_agent_unit_category"] = ("Tac tu = kho x nganh hang (30 tac tu)",
                                             lambda c: c["env"].update(agent_unit="category"))
ABLATIONS["ablation_agent_unit_department"] = ("Tac tu = kho x phong ban (70 tac tu)",
                                               lambda c: c["env"].update(agent_unit="department"))
# Tac tu nganh hang chon z chung, moi mat hang dat bu theo ton kho cua no (thay vi cung mot luong dat)
ABLATIONS["ablation_agent_unit_category_bs"] = (
    "Tac tu = kho x nganh hang, dat bu theo lich su cau",
    lambda c: (c["env"].update(agent_unit="category"), dat_bu_lich_su(c)))
ABLATIONS["ablation_agent_unit_department_bs"] = (
    "Tac tu = kho x phong ban, dat bu theo lich su cau",
    lambda c: (c["env"].update(agent_unit="department"), dat_bu_lich_su(c)))

ABLATIONS["favorita"] = ("Bo du lieu doi chung Favorita (Ecuador)", favorita)
ABLATIONS["favorita_fs"] = ("Favorita, PS-IPPO ket hop du bao", lambda c: favorita(c, True))


def main():
    base = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    for name, (desc, fn) in ABLATIONS.items():
        cfg = copy.deepcopy(base)
        fn(cfg)
        out = ROOT / "configs" / f"{name}.yaml"
        with open(out, "w", encoding="utf-8") as f:
            f.write(f"# SINH TU DONG boi configs/make_configs.py - KHONG sua tay.\n"
                    f"# {desc}. Moi thu khac giong het config.yaml.\n")
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        print(f"  {out.relative_to(ROOT)}  <- {desc}")


if __name__ == "__main__":
    main()

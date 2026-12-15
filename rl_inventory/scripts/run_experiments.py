"""
scripts/run_experiments.py
==========================
MOT noi dinh nghia TOAN BO dot thuc nghiem cuoi cung: moi lan huan luyen va pipeline
danh gia. Ten lan chay (tag) -> ten day du: xem TEN_DAY_DU trong scripts/build_results.py.

    python scripts/run_experiments.py status              # tien do tung lan chay
    python scripts/run_experiments.py train main_s42      # train 1 lan chay (tu resume)
    python scripts/run_experiments.py train ablations     # lan luot moi ablation
    python scripts/run_experiments.py train full          # toan bo lan chay, tuan tu
    python scripts/run_experiments.py train forecast_safety  # mot nhom mo rong, xem NHOM_LAN_CHAY_MO_RONG
    python scripts/run_experiments.py eval                # toan bo pipeline danh gia
    python scripts/run_experiments.py tonghop             # chi dung lai KET_QUA.txt

Train va eval deu CHAY NOI TIEP: bi ngat thi chay lai cung lenh. Train resume tu checkpoint
gan nhat; eval bo qua buoc da co ket qua moi hon dau vao (checkpoint, tham so baseline,
ket qua cung muc phuc vu). Muon chay lai mot buoc: xoa file ket qua cua buoc do.
Bien KLTN_THU=N: moi lan train chi N episode, dung de thu ca day chuyen.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PY = sys.executable

# Hat giong cho mo hinh chinh, cau hoi 3 (phan thuong) va cau hoi 4 (du bao). Seed dau = seed chinh,
# cac ablation khac chi chay seed nay.
SEEDS = (42, 1, 2)
MAIN_SEEDS = SEEDS

# So episode mo hinh chinh = ppo.total_episodes trong config.yaml (mot nguon duy nhat)
MAIN_EPISODES = int(yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
                    ["ppo"]["total_episodes"])

# ten lan chay -> (config, seed, so episode, mo ta)
MAIN = {f"main_s{s}": ("config.yaml", s, MAIN_EPISODES, f"Mo hinh chinh, seed {s}")
        for s in MAIN_SEEDS}
ABLATIONS = {
    "abl_ref":       ("config.yaml", 42, 1000, "Moc so sanh: cau hinh chinh, 1.000 episode"),
    "abl_global":    ("configs/ablation_global_reward.yaml", 42, 1000, "Cau 3: phan thuong toan mang luoi"),
    "abl_q3":        ("configs/ablation_q3_no_reward_norm.yaml", 42, 1000, "Cau 3: tat chuan hoa phan thuong theo cap"),
    "abl_reward_cu": ("configs/ablation_reward_demand_scaled.yaml", 42, 1000, "Phat muc phuc vu kieu cu"),
    "abl_trunk":     ("configs/ablation_shared_trunk.yaml", 42, 1000, "Actor/Critic chung than mang"),
    "abl_nocal":     ("configs/ablation_drop_calendar.yaml", 42, 1000, "Bo dac trung lich"),
    "abl_nowh":      ("configs/ablation_drop_warehouse.yaml", 42, 1000, "Bo tin hieu cap kho"),
    "abl_event":     ("configs/ablation_event_lookahead.yaml", 42, 1000, "Them dac trung su kien sap toi"),
    "abl_warm":      ("configs/ablation_warm_start.yaml", 42, 1000, "Khoi tao lich su cau bang du lieu that"),
    "abl_cat":       ("configs/ablation_agent_unit_category.yaml", 42, 1000, "Tac tu = kho x nganh hang (30)"),
    "abl_dept":      ("configs/ablation_agent_unit_department.yaml", 42, 1000, "Tac tu = kho x phong ban (70)"),
    "holdout":       ("configs/holdout_train.yaml", 42, 1000, "Mat hang chua gap: train 24 SKU"),
}
# Cau 3 lap lai tren moi hat giong: moc, phan thuong toan mang luoi, khong chuan hoa
RQ3_CFG = {"abl_ref": "config.yaml", "abl_global": "configs/ablation_global_reward.yaml",
           "abl_q3": "configs/ablation_q3_no_reward_norm.yaml"}
for _base, _cfg in RQ3_CFG.items():
    for _s in SEEDS[1:]:
        ABLATIONS[f"{_base}_s{_s}"] = (_cfg, _s, 1000, f"Cau 3 {_base}, seed {_s}")

# Lan chay mo rong (khong sua mo hinh chinh):
#  - penalty*_trial: 5 lan chay thu he so phat muc phuc vu phi_dv (1.000 episode) -> duong danh doi chi phi-fill
#  - forecast_safety_s*: Cau 4, tac tu chon he so an toan tren nen du bao LightGBM
PHI = ("05", "10", "20", "60", "100")
LAN_CHAY_MO_RONG = {f"penalty{p}_trial": (f"configs/service_penalty_{p}.yaml", 42, 1000,
                                          f"Chay thu he so phat phi_dv {p}") for p in PHI}
for _s in MAIN_SEEDS:
    LAN_CHAY_MO_RONG[f"forecast_safety_s{_s}"] = ("configs/forecast_safety_factor.yaml", _s, MAIN_EPISODES,
                                                  f"He so an toan tren nen du bao, seed {_s}")
NHOM_LAN_CHAY_MO_RONG = {"penalty_trial": [t for t in LAN_CHAY_MO_RONG if t.startswith("penalty")],
                         "forecast_safety": [t for t in LAN_CHAY_MO_RONG if t.startswith("forecast_safety_")]}
# Cau 5: dieu kien van hanh KHONG train lai, chi danh gia zero-shot mo hinh chinh (main_s42)
DIEU_KIEN_ZERO_SHOT = ("shared_supply_tight", "shared_supply_mild")

# ---- Dot cai tien (12/2026), thu tu = thu tu train (viec quyet dinh ket luan truoc) ----
#  T3 cap{4,8}[_fs]_s*: huan luyen lai o suc chua 4 / 8 ngay cau (goc 5), mo hinh chinh 5.000 tap,
#     (3 ngay: fill cao nhat tren luoi baseline chi 76-79% < 85%, muc tieu bat kha thi -> khong dung)
#     ket hop du bao 2.000 tap (mo hinh tot nhat cua Cau 4 nam o tap 25-50)
#  H4, H1, H3 abl_*: 3 seed x 1.000 tap, so voi abl_ref CUNG seed nhu Cau 3
#  T5 pen*_3k: duong bien chi phi - muc phuc vu cua IPPO, 5 gia tri phi_dv x 3.000 tap, train moi
SUC_CHUA = (4, 8)
LAP_3_SEED = {"abl_nowh": "configs/ablation_drop_warehouse.yaml",
              "abl_lagrange": "configs/lagrange_per_pair.yaml",
              "abl_critic_wh": "configs/critic_warehouse.yaml"}
CAI_TIEN = {}
# Bo du lieu doi chung Favorita (Ecuador), train truoc: cung moi truong, sieu tham so va ngan sach
# tap nhu T3 (5.000 / 2.000), chi doi du lieu. Danh gia o results/favorita.
FAVORITA = {}
for _s in MAIN_SEEDS:
    FAVORITA[f"fav_s{_s}"] = ("configs/favorita.yaml", _s, 5000, f"Favorita, seed {_s}")
for _s in MAIN_SEEDS:
    FAVORITA[f"fav_fs_s{_s}"] = ("configs/favorita_fs.yaml", _s, 2000, f"Favorita ket hop du bao, seed {_s}")
CAI_TIEN.update(FAVORITA)
for _d in SUC_CHUA:
    for _s in MAIN_SEEDS:
        CAI_TIEN[f"cap{_d}_fs_s{_s}"] = (f"configs/capacity_{_d}_fs.yaml", _s, 2000,
                                        f"Suc chua {_d} ngay, ket hop du bao, seed {_s}")
for _d in SUC_CHUA:
    for _s in MAIN_SEEDS:
        CAI_TIEN[f"cap{_d}_s{_s}"] = (f"configs/capacity_{_d}.yaml", _s, 5000, f"Suc chua {_d} ngay, seed {_s}")
for _base, _cfg in LAP_3_SEED.items():
    for _s in MAIN_SEEDS:
        _t = _base if _s == 42 else f"{_base}_s{_s}"
        if _t not in ABLATIONS:
            CAI_TIEN[_t] = (_cfg, _s, 1000, f"{_base}, seed {_s}")
for _p in PHI:
    CAI_TIEN[f"pen{_p}_3k"] = (f"configs/service_penalty_{_p}.yaml", 42, 3000, f"Duong bien IPPO, phi_dv {_p}")
NHOM_LAN_CHAY_MO_RONG["cai_tien"] = list(CAI_TIEN)
NHOM_LAN_CHAY_MO_RONG["favorita"] = list(FAVORITA)
# Dat bu theo lich su cau, khong du bao (12/2026): thay che do direct o mien goc, suc chua 4 ngay va tac tu
# nganh hang. Ngan sach 2.000 tap nhu ban ket hop du bao (cap*_fs); seed 42 truoc de doc ket qua som.
BS_CFG = "configs/base_stock_history.yaml"
DAT_BU = {"bs_s42": (BS_CFG, 42, 2000, "Dat bu theo lich su cau, seed 42"),
          "cap4_bs_s42": ("configs/capacity_4_bs.yaml", 42, 2000, "Suc chua 4 ngay, dat bu theo lich su cau, seed 42"),
          "abl_cat_bs": ("configs/ablation_agent_unit_category_bs.yaml", 42, 1000,
                         "Tac tu = kho x nganh hang, dat bu theo lich su cau"),
          "abl_dept_bs": ("configs/ablation_agent_unit_department_bs.yaml", 42, 1000,
                          "Tac tu = kho x phong ban, dat bu theo lich su cau")}
for _s in MAIN_SEEDS[1:]:
    DAT_BU[f"bs_s{_s}"] = (BS_CFG, _s, 2000, f"Dat bu theo lich su cau, seed {_s}")
for _s in MAIN_SEEDS[1:]:
    DAT_BU[f"cap4_bs_s{_s}"] = ("configs/capacity_4_bs.yaml", _s, 2000,
                                f"Suc chua 4 ngay, dat bu theo lich su cau, seed {_s}")
NHOM_LAN_CHAY_MO_RONG["dat_bu"] = list(DAT_BU)
# H3 du ngan sach: Critic theo kho giam chi phi 3/3 seed o 1.000 tap (abl_critic_wh*) -> train 5.000 tap,
#   so voi main_s* cung seed (summary_critic_wh_s*.json)
#   Ngan sach 5.000 tap (nua mo hinh chinh) cho vua thoi gian chay tren laptop.
CRITIC_EPISODES = 5000
CRITIC_KHO = {f"critic_wh_s{s}": ("configs/critic_warehouse.yaml", s, CRITIC_EPISODES,
                                  f"Critic theo kho, {CRITIC_EPISODES} tap, seed {s}") for s in MAIN_SEEDS}
NHOM_LAN_CHAY_MO_RONG["critic_kho"] = list(CRITIC_KHO)
# Phan 4 (soc cau, dich chuyen muc cau): tag -> tham so regime_analysis.py, nhu lan chay cua mo hinh chinh
PHAN_4 = (("soc_v2", ["--shock_factors", 0.5, 1.5, 2, 3, 4, "--shock_len", 28, "--quan_sat_sau", 56]),
          ("dich_chuyen", ["--shock_factors", 1.5, 0.7, "--shock_len", 120, "--quan_sat_sau", 56]),
          ("dich_chuyen_het", ["--shock_factors", 1.5, 0.7, "--den_het"]))
RUNS = {**MAIN, **ABLATIONS, **LAN_CHAY_MO_RONG, **CAI_TIEN, **DAT_BU, **CRITIC_KHO}
NV_DB_K = "Newsvendor dự báo biết sức chứa"
THU = int(os.environ.get("KLTN_THU", 0))
if THU:
    RUNS = {t: (c, s, THU, d) for t, (c, s, _, d) in RUNS.items()}


def sh(cmd, check=True):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    if check and r.returncode != 0:
        sys.exit(r.returncode)
    return r.returncode


# ---------------------------------------------------------------------------
# Huan luyen
# ---------------------------------------------------------------------------
def progress(tag):
    st = ROOT / "checkpoints" / f"train_state_{tag}.json"
    return json.loads(st.read_text(encoding="utf-8")).get("episode_count", 0) if st.exists() else 0


def latest_checkpoint(tag):
    """Checkpoint moi nhat de resume: checkpoint_latest (luu moi ~25 episode) hoac
    checkpoint_epNNN, lay file ghi sau cung."""
    cands = [p for p in (ROOT / "checkpoints").glob(f"checkpoint_*_{tag}.pth")
             if re.fullmatch(rf"checkpoint_(ep\d+|latest)_{re.escape(tag)}\.pth", p.name)]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def done(tag):
    return (ROOT / "checkpoints" / f"final_model_{tag}.pth").exists() and progress(tag) >= RUNS[tag][2]


def ghi_phien_ban(tag):
    """Commit code cua tung lan train; hau to -dirty = co thay doi chua commit."""
    r = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=str(ROOT),
                       capture_output=True, text=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "phien_ban_code.txt", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {tag}  {r.stdout.strip() or '?'}\n")


def train(tag):
    cfg, seed, eps, desc = RUNS[tag]
    if done(tag):
        print(f"[{tag}] da xong ({eps} episode) - bo qua.")
        return
    E = yaml.safe_load(open(ROOT / cfg, encoding="utf-8"))["env"]
    if E.get("include_forecast"):
        chuan_bi_du_bao(cfg, E.get("forecast_dir"))
    cmd = [PY, "scripts/train.py", "--config", cfg, "--seed", seed, "--episodes", eps, "--tag", tag]
    ck = latest_checkpoint(tag)
    if ck:
        cmd += ["--resume", ck.relative_to(ROOT).as_posix()]
        print(f"[{tag}] resume tu {ck.name} (da co {progress(tag)} episode)")
    print(f"[{tag}] {desc}")
    ghi_phien_ban(tag)
    sh(cmd)


def train_full():
    """Moi lan chay, viec quyet dinh ket luan truoc: mo hinh chinh, du bao, phi_dv, roi ablation."""
    for tag in [*MAIN, *LAN_CHAY_MO_RONG, *ABLATIONS, *CAI_TIEN, *DAT_BU]:
        train(tag)


def status():
    print(f"{'Lan chay':<22}{'Tien do':>14}  Mo ta")
    for tag, (_, _, eps, desc) in RUNS.items():
        print(f"{tag:<22}{'XONG' if done(tag) else f'{progress(tag)}/{eps}':>14}  {desc}")


# ---------------------------------------------------------------------------
# Danh gia
# ---------------------------------------------------------------------------
def duong_checkpoint(tag):
    p = ROOT / "checkpoints" / f"best_model_{tag}.pth"
    return p.relative_to(ROOT).as_posix() if p.exists() else None


def can_chay(ket_qua, *dau_vao):
    """True neu file ket qua chua co hoac cu hon mot file dau vao dang co (buoc can chay lai)."""
    ket_qua = Path(ket_qua)
    if not ket_qua.exists():
        return True
    moc = ket_qua.stat().st_mtime
    return any(Path(p).exists() and Path(p).stat().st_mtime > moc for p in dau_vao if p)


def buoc(ket_qua, dau_vao, cmd):
    ket_qua = ROOT / ket_qua          # chap nhan ca duong dan tuong doi ("results/...") lan tuyet doi
    if can_chay(ket_qua, *[ROOT / p for p in dau_vao if p]):
        sh(cmd)
    else:
        print(f"[bo qua] {ket_qua.relative_to(ROOT).as_posix()} da moi hon dau vao")


def chuan_bi_du_bao(cfg, forecast_dir=None):
    """Du bao LightGBM ma env se doc: M5 o results/ (config.yaml), bo du lieu khac o forecast_dir
    cua chinh config do (forecast_demand.py ghi vao results_dir = forecast_dir)."""
    if not (ROOT / (forecast_dir or "results") / "forecast_model.txt").exists():
        sh([PY, "scripts/forecast_demand.py", *(["--config", cfg] if forecast_dir else [])])


def chep_du_bao_sang(thu_muc):
    """Dieu kien van hanh dung chung du bao cua mien du lieu goc."""
    (ROOT / thu_muc).mkdir(parents=True, exist_ok=True)
    for m in ("train_oof", "val", "test", "sigma"):
        shutil.copy(RESULTS / f"forecast_{m}.npy", ROOT / thu_muc)


def tinh_chinh_bo_sung(cfg, thu_muc, tune_eps):
    """Newsvendor du bao biet suc chua (dot cai tien) -> <thu_muc>/baseline_params_bo_sung.json."""
    if (ROOT / thu_muc / "forecast_test.npy").exists() and not (ROOT / thu_muc / "baseline_params_bo_sung.json").exists():
        sh([PY, "scripts/tune_baselines.py", "--config", cfg, "--episodes", tune_eps, "--only", NV_DB_K])


def danh_gia_cai_tien(danh_gia, BO_SUNG, THAM_SO_BASELINE, n_eval, tune_eps, it):
    """8. Dot cai tien (12/2026). Cac buoc chi can danh gia (T1, T4, T6) chay duoc ngay tren checkpoint da co."""
    R = "results/"
    nho = ["--episodes", 2, "--ghi_episodes", 1] if THU else []

    # T1 + T4: soc cau va dut gay chuoi cung ung, mo hinh chinh va ket hop du bao, moi seed.
    #   Seed 42 chay them B1 (giai doan tu nhien) nhu truoc; cung muc phuc vu theo dung seed do.
    for goc, cfg in (("main", "config.yaml"), ("forecast_safety", "configs/forecast_safety_factor.yaml"),
                     ("bs", BS_CFG)):
        for s in MAIN_SEEDS:
            ck = duong_checkpoint(f"{goc}_s{s}")
            if not ck:
                continue
            tag = goc if s == 42 else f"{goc}_s{s}"
            iso = R + f"same_service_{goc}_s{s}.json"
            buoc(R + f"regime_analysis_{tag}.json", [ck, iso, *THAM_SO_BASELINE, BO_SUNG],
                 [PY, "scripts/regime_analysis.py", "--config", cfg, "--checkpoint", ck, "--tag", tag,
                  "--iso_tag", f"{goc}_s{s}", *([] if s == 42 else ["--bo_b1"]), *it])
    # Do ben (suc chua 4/6 ngay, lead time, cau +-20%): them Newsvendor du bao biet suc chua; ket hop du bao seed 42
    for goc, cfg in (("main", "config.yaml"), ("forecast_safety", "configs/forecast_safety_factor.yaml"),
                     ("bs", BS_CFG)):
        ck = duong_checkpoint(f"{goc}_s42")
        if ck:
            buoc(R + f"robustness_{goc}.json", [ck, *THAM_SO_BASELINE, BO_SUNG],
                 [PY, "scripts/robustness.py", "--config", cfg, "--checkpoint", ck, "--tag", goc, *it])
    # T6: he so an toan da hoc va tach gia tri (z chung -> z co dinh theo cap -> z theo trang thai)
    for s in MAIN_SEEDS:
        ck = duong_checkpoint(f"forecast_safety_s{s}")
        if ck:
            buoc(R + f"he_so_an_toan_forecast_safety_s{s}.json", [ck, BO_SUNG],
                 [PY, "scripts/phan_tich_he_so_an_toan.py", "--checkpoint", ck,
                  "--tag", f"forecast_safety_s{s}", *nho])

    def moi_truong_rieng(cfgs, thu_muc, goc, them_z=()):
        """Moi truong da train lai: baseline tinh chinh lai trong moi truong do (ca Newsvendor du bao biet
        suc chua), danh gia, cung muc phuc vu, he so an toan cua <goc>_fs_s* (moi seed, them_z: tham so
        them cho phan_tich_he_so_an_toan.py). Tra ve tham so baseline."""
        cfg = cfgs[f"{goc}_s42"]
        ts = [thu_muc + "baseline_params.json", thu_muc + "baseline_params_group.json"]
        if not all((ROOT / p).exists() for p in ts):
            sh([PY, "scripts/tune_baselines.py", "--config", cfg, "--episodes", tune_eps, "--per_group"])
        tinh_chinh_bo_sung(cfg, thu_muc, tune_eps)
        ts.append(thu_muc + "baseline_params_bo_sung.json")
        for tag, c in cfgs.items():
            danh_gia(tag, c, thu_muc=thu_muc, them=ts)
            ck = duong_checkpoint(tag)
            if ck:
                buoc(thu_muc + f"same_service_{tag}.json", [ck, *ts],
                     [PY, "scripts/compare_same_service.py", "--config", c, "--checkpoint", ck,
                      "--tune_episodes", 1 if THU else 2, "--eval_episodes", n_eval, "--tag", tag])
        for s in MAIN_SEEDS:
            t = f"{goc}_fs_s{s}"
            ck = duong_checkpoint(t)
            if ck:
                buoc(thu_muc + f"he_so_an_toan_{t}.json", [ck, *ts],
                     [PY, "scripts/phan_tich_he_so_an_toan.py", "--config", cfgs[t],
                      "--checkpoint", ck, "--tag", t, *them_z, *nho])
        return ts

    # Favorita: du bao rieng; cung muc phuc vu; soc nhan tao 200 ngay sau dau mien test (nhu M5) va
    #   cu soc that: dong dat Manabi 16/04/2016 (28 ngay). Giai thich hanh vi: he so an toan moi seed
    #   (ca z quanh dong dat), hanh vi dat hang va muc quan trong cua trang thai (mo hinh chinh seed 42)
    F = "results/favorita/"
    cfgs = {t: RUNS[t][0] for t in FAVORITA}
    if any(duong_checkpoint(t) for t in cfgs):
        chuan_bi_du_bao("configs/favorita.yaml", F)
        dong_dat = (date(2016, 4, 16) - date(2013, 1, 1)).days       # ngay 0 cua Favorita = 01/01/2013
        ts = moi_truong_rieng(cfgs, F, "fav", ["--cu_soc_that", dong_dat, 28])
        ck = duong_checkpoint("fav_s42")
        if ck:
            buoc(F + "policy_behavior_fav.json", [ck, F + "same_service_fav_s42.json", *ts],
                 [PY, "scripts/policy_behavior.py", "--config", cfgs["fav_s42"], "--checkpoint", ck,
                  "--tag", "fav", "--iso_tag", "fav_s42", *it])
        E = yaml.safe_load(open(ROOT / "configs/favorita.yaml", encoding="utf-8"))["env"]
        for goc in ("fav", "fav_fs"):
            for s in MAIN_SEEDS:
                tag, ck = f"{goc}_s{s}", duong_checkpoint(f"{goc}_s{s}")
                if ck:
                    buoc(F + f"regime_analysis_{tag}.json", [ck, F + f"same_service_{tag}.json", *ts],
                         [PY, "scripts/regime_analysis.py", "--config", cfgs[tag], "--checkpoint", ck,
                          "--tag", tag, "--iso_tag", tag, "--shock_start", E["val_day"] + 200,
                          "--cu_soc_that", dong_dat, 28, *([] if s == 42 else ["--bo_b1"]), *it])

    # T3: suc chua 4 / 8 ngay, cung du bao voi M5 goc
    for d in SUC_CHUA:
        ten, thu_muc = f"capacity_{d}", f"results/capacity_{d}/"
        cfgs = {f"cap{d}_s{s}": f"configs/{ten}.yaml" for s in MAIN_SEEDS}
        cfgs.update({f"cap{d}_fs_s{s}": f"configs/{ten}_fs.yaml" for s in MAIN_SEEDS})
        if d == 4:
            cfgs.update({f"cap4_bs_s{s}": "configs/capacity_4_bs.yaml" for s in MAIN_SEEDS})
        if any(duong_checkpoint(t) for t in cfgs):
            if not (ROOT / thu_muc / "forecast_test.npy").exists():
                chep_du_bao_sang(thu_muc)
            moi_truong_rieng(cfgs, thu_muc, f"cap{d}")

    # H1, H3, H4: 3 seed x 1.000 tap, so voi abl_ref cung seed (tong hop o ablation_3seed.json).
    #   Danh gia lai moc + abl_nowh cu de co chi so theo cap (ty_le_cap_dat, fill_cap_p10).
    for base in ("abl_ref", *LAP_3_SEED):
        for s in MAIN_SEEDS:
            tag = base if s == 42 else f"{base}_s{s}"
            if tag in RUNS:
                danh_gia(tag, RUNS[tag][0], them=["scripts/evaluate.py"])
    for s in MAIN_SEEDS:
        danh_gia(f"critic_wh_s{s}", RUNS[f"critic_wh_s{s}"][0], them=[BO_SUNG])
    # Tac tu nganh hang / phong ban dat bu theo lich su cau (so voi abl_cat, abl_dept va abl_ref seed 42)
    for tag in ("abl_cat_bs", "abl_dept_bs"):
        danh_gia(tag, RUNS[tag][0])
    # Phan 4 cho dat bu, cung lenh voi mo hinh chinh (docs/KET_QUA_QUY_MO_12-2026.md): soc 28 ngay + so ngay
    #   hoi phuc, dich chuyen muc cau 120 ngay va den het mien test -> results/soc_cau_kiem_chung_bs.md
    co_bs = False
    for s in MAIN_SEEDS:
        ck = duong_checkpoint(f"bs_s{s}")
        if not ck:
            continue
        co_bs = True
        for ten, them in PHAN_4:
            buoc(R + f"regime_analysis_{ten}_bs_s{s}.json", [ck, R + f"same_service_bs_s{s}.json", *THAM_SO_BASELINE, BO_SUNG],
                 [PY, "scripts/regime_analysis.py", "--config", BS_CFG, "--checkpoint", ck, "--iso_tag", f"bs_s{s}",
                  "--bo_b1", "--khong_gian_doan", *them, "--tag", f"{ten}_bs_s{s}", *it])
    if co_bs:
        sh([PY, "scripts/tong_hop_soc_cau.py", "--mo_hinh", "bs"])


def evaluate_all(n_eval=30):
    R = "results/"
    THAM_SO_BASELINE = (R + "baseline_params.json", R + "baseline_params_group.json")
    it = ["--episodes", 1] if THU else []
    tune_eps = 1 if THU else 3
    miss = [t for t in RUNS if not duong_checkpoint(t)]
    if miss:
        print(f"CANH BAO: chua co checkpoint cho {miss} - cac buoc lien quan se bo qua.")

    # 0. Du bao LightGBM dung chung cho Newsvendor du bao va Cau 4; tham so baseline tinh chinh tren VAL.
    #    Muon tinh chinh lai: xoa results/baseline_params*.json
    chuan_bi_du_bao("config.yaml")
    if not all((ROOT / p).exists() for p in THAM_SO_BASELINE):
        sh([PY, "scripts/tune_baselines.py", "--episodes", tune_eps, "--per_group"])
    # 0b. Dot cai tien: Newsvendor du bao biet suc chua tinh chinh rieng (giu nguyen tham so da co)
    BO_SUNG = R + "baseline_params_bo_sung.json"
    tinh_chinh_bo_sung("config.yaml", R, tune_eps)

    def danh_gia(tag, cfg="config.yaml", out_tag=None, thu_muc=R, them=()):
        ck = duong_checkpoint(tag)
        if ck:
            out_tag = out_tag or tag
            buoc(ROOT / thu_muc / f"summary_{out_tag}.json", [ck, *THAM_SO_BASELINE, *them],
                 [PY, "scripts/evaluate.py", "--config", cfg, "--checkpoint", ck,
                  "--episodes", n_eval, "--tag", out_tag])

    # 1. Cau 1: mo hinh chinh moi seed; Cau 4: he so an toan tren nen du bao moi seed
    for s in MAIN_SEEDS:
        danh_gia(f"main_s{s}", them=[BO_SUNG])
        danh_gia(f"forecast_safety_s{s}", "configs/forecast_safety_factor.yaml", them=[BO_SUNG])
        danh_gia(f"bs_s{s}", BS_CFG, them=[BO_SUNG])

    # 2. Cau 5: zero-shot duoi nguon cung chung (khong train lai, so sanh truc tiep). Dot cai tien: them
    #    seed 1, 2 cua mo hinh chinh va PS-IPPO ket hop du bao (T1), cung thu muc va baseline.
    for ten in DIEU_KIEN_ZERO_SHOT:
        if not any(duong_checkpoint(f"{g}_s{s}") for g in ("main", "forecast_safety") for s in MAIN_SEEDS):
            break
        cfg = f"configs/{ten}.yaml"
        thu_muc = yaml.safe_load(open(ROOT / cfg, encoding="utf-8"))["paths"]["results_dir"] + "/"
        if not (ROOT / thu_muc / "forecast_test.npy").exists():
            chep_du_bao_sang(thu_muc)
        if not (ROOT / thu_muc / "baseline_params_group.json").exists():
            sh([PY, "scripts/tune_baselines.py", "--config", cfg, "--episodes", tune_eps, "--per_group"])
        tinh_chinh_bo_sung(cfg, thu_muc, tune_eps)
        bs = [thu_muc + "baseline_params_bo_sung.json"]
        for s in MAIN_SEEDS:
            hau_to = "" if s == 42 else f"_s{s}"
            danh_gia(f"main_s{s}", cfg, f"zeroshot_{ten}{hau_to}", thu_muc, bs)
            danh_gia(f"forecast_safety_s{s}", f"configs/{ten}_fs.yaml", f"zeroshot_fs_{ten}_s{s}", thu_muc, bs)

    # 3. Cung muc phuc vu (luoi min). Duong bien baseline quet MOT lan, cache o baseline_frontier.json
    #    (lau nhat: vai gio), cac seed va Cau 4 dung chung.
    for tag, cfg in [*[(f"main_s{s}", "config.yaml") for s in MAIN_SEEDS],
                     *[(f"forecast_safety_s{s}", "configs/forecast_safety_factor.yaml") for s in MAIN_SEEDS],
                     *[(f"bs_s{s}", BS_CFG) for s in MAIN_SEEDS]]:
        ck = duong_checkpoint(tag)
        if ck:
            buoc(R + f"same_service_{tag}.json", [ck, BO_SUNG],
                 [PY, "scripts/compare_same_service.py", "--config", cfg, "--checkpoint", ck,
                  "--tune_episodes", 1 if THU else 2, "--eval_episodes", n_eval, "--tag", tag])

    # 4. Phan tich phu mo hinh chinh. "Cung muc PV" trong cac phan tich nay lay tu same_service_main_s42.json
    main = duong_checkpoint("main_s42")
    if main:
        cung_muc = R + "same_service_main_s42.json"
        for script, ket_qua, them in [("sensitivity.py", "sensitivity_main.json", it),
                                      ("analyze_scale_groups.py", "scale_group_v2_main.json", []),
                                      ("policy_behavior.py", "policy_behavior_main.json", it)]:
            buoc(R + ket_qua, [main, cung_muc, *THAM_SO_BASELINE],
                 [PY, f"scripts/{script}", "--checkpoint", main, "--tag", "main", *them])

    # 5. Ablation, Cau 3, phi_dv: danh gia tren mien test voi DUNG config da train
    for tag, (cfg, *_rest) in {**ABLATIONS, **{t: LAN_CHAY_MO_RONG[t] for t in NHOM_LAN_CHAY_MO_RONG["penalty_trial"]}}.items():
        if tag != "holdout":
            danh_gia(tag, cfg)
    for tag in ("abl_ref", "abl_reward_cu"):          # phat muc phuc vu moi vs cu: fill tung cap
        if duong_checkpoint(tag):
            buoc(R + f"policy_behavior_{tag}.json", [duong_checkpoint(tag)],
                 [PY, "scripts/policy_behavior.py", "--config", RUNS[tag][0],
                  "--checkpoint", duong_checkpoint(tag), "--tag", tag])

    # 6. Cau 2: mat hang chua gap (so voi mo hinh cung 1.000 episode va mo hinh chinh da thay ca 30 SKU)
    for tag, out in [("holdout", "holdout_unseen"), ("abl_ref", "holdout_seen_ref"),
                     ("main_s42", "holdout_seen_main")]:
        danh_gia(tag, "configs/holdout_eval.yaml", out)

    # 7. Moc biet truoc nhu cau; duong danh doi chi phi - muc phuc vu
    buoc(R + "perfect_demand.json", [R + "forecast_test.npy"],
         [PY, "scripts/perfect_demand_benchmark.py", "--episodes", n_eval])
    if (RESULTS / "baseline_frontier.json").exists():
        for p in PHI:                                  # T5: duong bien IPPO
            danh_gia(f"pen{p}_3k", RUNS[f"pen{p}_3k"][0])
        diem = [t for t in [*MAIN, *[f"forecast_safety_s{s}" for s in MAIN_SEEDS], "abl_ref",
                            *NHOM_LAN_CHAY_MO_RONG["penalty_trial"], *[f"pen{p}_3k" for p in PHI]]
                if (RESULTS / f"summary_{t}.json").exists()]
        sh([PY, "scripts/cost_service_frontier.py", "--tags", *diem])

    danh_gia_cai_tien(danh_gia, BO_SUNG, THAM_SO_BASELINE, n_eval, tune_eps, it)
    tong_hop()
    print("\nXONG. So lieu tong: results/KET_QUA.txt")


def tong_hop():
    tong_hop_nhieu_seed("main", "multiseed_main.json")
    tong_hop_nhieu_seed("forecast_safety", "multiseed_forecast_safety.json")
    tong_hop_nhieu_seed("bs", "multiseed_bs.json")
    tong_hop_nhieu_seed("cap4_bs", "multiseed_cap4_bs.json", RESULTS / "capacity_4")
    tong_hop_nhieu_seed("fav", "multiseed_fav.json", RESULTS / "favorita")
    tong_hop_nhieu_seed("fav_fs", "multiseed_fav_fs.json", RESULTS / "favorita")
    for d in SUC_CHUA:
        tong_hop_nhieu_seed(f"cap{d}", f"multiseed_cap{d}.json", RESULTS / f"capacity_{d}")
        tong_hop_nhieu_seed(f"cap{d}_fs", f"multiseed_cap{d}_fs.json", RESULTS / f"capacity_{d}")
    tong_hop_rq3()
    tong_hop_rq3(LAP_3_SEED, "ablation_3seed.json")
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_results import ghi_ket_qua
    print("Da luu", ghi_ket_qua(ROOT))


def tong_hop_rq3(cfgs=RQ3_CFG, ten_file="rq3_multiseed.json"):
    """Cau 3 tren moi hat giong: moi bien the (toan mang luoi, khong chuan hoa) so voi moc abl_ref
    CUNG hat giong. Hieu nang: kiem dinh theo cap tren 30 lan danh gia test. On dinh huan luyen:
    tu train_log (episode dau tien dat fill >= 85% tren val; chi phi, entropy, explained variance
    100 episode cuoi)."""
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT / "scripts"))
    from evaluate import paired_test

    def tag(base, s):
        return base if s == 42 else f"{base}_s{s}"

    def ippo_costs(t):
        p = RESULTS / f"all_episodes_{t}.csv"
        if not p.exists():
            return None
        d = pd.read_csv(p)
        return d[d.policy == "IPPO"].sort_values("episode")

    def on_dinh(t):
        p = RESULTS / f"train_log_{t}.csv"
        if not p.exists():
            return {}
        d = pd.read_csv(p)
        dat = d.dropna(subset=["eval_fill"])
        dat = dat[dat.eval_fill >= 0.85]
        cuoi = d.tail(100)
        return {"episode_dat_85_val": int(dat.episode.iloc[0]) if len(dat) else None,
                "cost_100_ep_cuoi": float(cuoi.cost_total.mean()),
                "entropy_cuoi": float(cuoi.entropy.dropna().mean()),
                "explained_var_cuoi": float(cuoi.explained_variance.dropna().mean())}

    out = {}
    for base in {"abl_ref": None, **cfgs}:
        out[base] = {"seeds": {}}
        for s in SEEDS:
            t = tag(base, s)
            e = ippo_costs(t)
            if e is None:
                continue
            row = {"cost": float(e.total_cost.mean()), "fill": float(e.fill_rate.mean()), **on_dinh(t)}
            for c in ("ty_le_cap_dat", "fill_cap_p10"):        # co tu dot cai tien
                if c in e:
                    row[c] = float(e[c].mean())
            ref = ippo_costs(tag("abl_ref", s))
            if base != "abl_ref" and ref is not None:
                row["so_voi_ref"] = paired_test(e.total_cost.values, ref.total_cost.values)
            out[base]["seeds"][s] = row
        g = [r["so_voi_ref"]["gap_percent"] for r in out[base]["seeds"].values() if "so_voi_ref" in r]
        if g:
            out[base]["gap_vs_ref_mean"] = float(np.mean(g))
            out[base]["n_seeds_ref_re_hon_co_y_nghia"] = int(sum(
                r["so_voi_ref"]["gap_percent"] > 0 and r["so_voi_ref"]["p_paired"] < 0.05
                for r in out[base]["seeds"].values() if "so_voi_ref" in r))
            out[base]["n_seeds"] = len(g)
    (RESULTS / ten_file).write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Da luu results/{ten_file}")


def tong_hop_nhieu_seed(goc, ten_file, thu_muc=RESULTS):
    """Tong hop cac hat giong DUNG CACH: kiem dinh theo cap tinh RIENG tung hat giong
    (evaluate.py), roi bao cao trung binh +- do lech chuan GIUA cac hat giong - khong gop moi
    lan danh gia cua cac seed nhu quan sat doc lap. goc: 'main' hoac 'forecast_safety'."""
    import numpy as np
    rows = {}
    for s in MAIN_SEEDS:
        p = thu_muc / f"summary_{goc}_s{s}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            ippo = next(r for r in d["summary"] if r["policy"] == "IPPO")
            rows[s] = {"cost": ippo["total_cost_mean"], "fill": ippo["fill_rate_mean"],
                       "per_baseline": d["stat"].get("per_baseline", {})}
    if not rows:
        return
    out = {"seeds": rows,
           "ippo_cost_mean": float(np.mean([r["cost"] for r in rows.values()])),
           "ippo_cost_sd": float(np.std([r["cost"] for r in rows.values()], ddof=1)) if len(rows) > 1 else 0.0,
           "ippo_fill_mean": float(np.mean([r["fill"] for r in rows.values()])),
           "gap_vs_baseline": {}}
    for ref in sorted(set().union(*[r["per_baseline"] for r in rows.values()])):
        g = [r["per_baseline"][ref]["gap_percent"] for r in rows.values() if ref in r["per_baseline"]]
        sig = [r["per_baseline"][ref]["p_paired"] < 0.05 for r in rows.values() if ref in r["per_baseline"]]
        out["gap_vs_baseline"][ref] = {"mean": float(np.mean(g)), "min": float(min(g)),
                                       "max": float(max(g)), "n_seeds_significant": int(sum(sig)),
                                       "n_seeds_re_hon": int(sum(s and x < 0 for s, x in zip(sig, g))),
                                       "n_seeds_dat_hon": int(sum(s and x > 0 for s, x in zip(sig, g))),
                                       "n_seeds": len(g)}
    (thu_muc / ten_file).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da luu {(thu_muc / ten_file).relative_to(ROOT).as_posix()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lenh", choices=["status", "train", "eval", "tonghop"])
    ap.add_argument("ten", nargs="?", help="ten lan chay, 'main', 'ablations', 'full' hoac nhom mo rong")
    ap.add_argument("--n_eval", type=int, default=30)
    a = ap.parse_args()
    if a.lenh == "status":
        status()
    elif a.lenh == "eval":
        evaluate_all(a.n_eval)
    elif a.lenh == "tonghop":
        tong_hop()
    elif a.ten == "full":
        train_full()
    else:
        nhom = {"main": list(MAIN), "ablations": list(ABLATIONS), **NHOM_LAN_CHAY_MO_RONG}
        tags = nhom.get(a.ten, [a.ten])
        bad = [t for t in tags if t not in RUNS]
        if bad:
            sys.exit(f"Khong co lan chay {bad}. Chon: {list(RUNS)} hoac main/ablations/full/"
                     f"{'/'.join(NHOM_LAN_CHAY_MO_RONG)}")
        for t in tags:
            train(t)


if __name__ == "__main__":
    main()

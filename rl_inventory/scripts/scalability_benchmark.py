"""
scripts/scalability_benchmark.py
================================
Do tai nguyen (thoi gian, RAM, VRAM) theo so tac tu: tra loi "bao nhieu tac tu, ton bao nhieu
bo nho va chi phi xu ly, toi da chay duoc bao nhieu" - tach rieng HUAN LUYEN va SUY LUAN.

- 10 kho co dinh, n_skus in {30, 100, 300, 1.000, 3.049} (300 ... 30.490 cap; 3.049 = toan bo M5).
  Du lieu: GHEP LAP 30 mat hang that bang np.tile theo truc SKU (demand, gia) - chi de do tai
  nguyen, KHONG dung de noi ve chat luong chinh sach.
- Them hai muc tac tu theo nhom tren du lieu that (env.agent_unit): 30 tac tu (kho x nganh hang),
  70 tac tu (kho x phong ban) - so tai nguyen voi ban theo cap (300).
- Moi muc chay trong MOT TIEN TRINH CON rieng (RAM dinh do duoc dung cho muc do; tran bo nho
  khong lam chet tien trinh chinh). Truoc moi muc uoc luong bo nho; vuot 70% RAM (hoac phan RAM
  con trong) / 85% VRAM thi khong chay va ghi "uoc luong vuot nguong".
- Moi phep do: 3 lan khoi dong + >= 5 lan do, bao trung vi va khoang tu phan vi; time.perf_counter,
  torch.cuda.synchronize() truoc/sau khi bam gio tren GPU.
- Vong huan luyen: cau hinh ppo hien tai (n_steps, ppo_epochs, mini_batch_size), ban sao trong
  bo nho dat target_kl = 1e9 de so lan cap nhat co dinh; tach 3 pha thu thap / compute_gae /
  agent.update. N khong du bo nho cho 1.024 buoc thi do them voi n_steps 256 va 128.

Ket qua: results/scalability.json, results/scalability.csv, results/scalability_time.png,
results/scalability_memory.png.

Cach dung:
    python scripts/scalability_benchmark.py                 # day du (~30-60 phut)
    python scripts/scalability_benchmark.py --nhanh         # thu nhanh: 2 muc nho, 5 lan do
"""
import argparse
import copy
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BYTE_BUFFER_RAM = 44 * 4 + 8 + 6 * 4          # states + actions(int64) + 6 mang float32 (rollout_buffer.reset)
BYTE_FLAT_CACHE = 44 * 4 + 8 + 4 * 4          # _flat_cache: states, actions, log_probs, adv, returns, values
GB = 2 ** 30


# --------------------------------------------------------------------------- #
# Tien trinh con: do mot muc
# --------------------------------------------------------------------------- #
def _peak_rss():
    import psutil
    mi = psutil.Process().memory_info()
    return int(getattr(mi, "peak_wset", 0) or mi.rss)


def _rss():
    import psutil
    return int(psutil.Process().memory_info().rss)


def _thong_ke(x):
    x = np.asarray(x, float)
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return {"trung_vi": float(med), "q1": float(q1), "q3": float(q3), "n": int(len(x))}


def _tao_moi_truong(cfg, n_skus, unit):
    from env.inventory_env import MultiWarehouseInventoryEnv
    from env.grouped_env import tao_moi_truong_tac_tu
    d = ROOT / cfg["paths"]["data_dir"]
    dem, cal = np.load(d / "demand_data.npy"), np.load(d / "calendar_features.npy")
    ppp, ps = np.load(d / "price_per_pair.npy"), np.load(d / "price_series.npy")
    S0 = dem.shape[2]
    if n_skus != S0:                                     # ghep lap 30 mat hang that theo truc SKU
        k = -(-n_skus // S0)
        dem = np.ascontiguousarray(np.tile(dem, (1, 1, k))[:, :, :n_skus])
        ps = np.ascontiguousarray(np.tile(ps, (1, 1, k))[:, :, :n_skus])
        ppp = np.ascontiguousarray(np.tile(ppp, (1, k))[:, :n_skus])
    e = copy.deepcopy(cfg["env"])
    e.update(n_skus=n_skus, agent_unit=unit)
    env = MultiWarehouseInventoryEnv(e, dem, cal, ppp, ps, mode="train")
    return tao_moi_truong_tac_tu(env, e, d)


def _bam_gio(fn, warmup, reps, cuda=False):
    import torch
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t)
    return out


def do_moi_truong_va_suy_luan(cfg, job):
    """(a) env.step, (b) suy luan Actor tat dinh CPU/GPU, (e) so tham so."""
    import torch
    from agents.ppo_agent import PPOAgent
    torch.manual_seed(0)
    env = _tao_moi_truong(cfg, job["n_skus"], job["unit"])
    N = env.n_pairs
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    B = job["khoi"]                                        # so buoc / lan goi moi lan do
    kq = {"N": N, "rss_sau_tao_moi_truong": _rss()}

    def buoc():
        for _ in range(B):
            o, _, te, tr, _ = env.step(rng.integers(0, env.n_action_levels, N))
            if te or tr:
                env.reset()
    t = _bam_gio(buoc, job["warmup"], job["reps"])
    kq["env_step_ms"] = _thong_ke(np.array(t) / B * 1e3)
    kq["env_step_us_moi_cap"] = _thong_ke(np.array(t) / B / N * 1e6)

    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        agent = PPOAgent(env.obs_per_pair, N, env.n_action_levels, cfg["ppo"], device=dev)
        actor = agent.network.actor.eval()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()

        def suy_luan():
            for _ in range(B):
                with torch.inference_mode():
                    a = actor(torch.from_numpy(obs).to(agent.device)).argmax(dim=-1)
                    a.cpu().numpy()
        t = _bam_gio(suy_luan, job["warmup"], job["reps"], cuda=dev == "cuda")
        kq[f"suy_luan_{dev}_ms"] = _thong_ke(np.array(t) / B * 1e3)
        if dev == "cuda":
            kq["vram_suy_luan_allocated"] = int(torch.cuda.max_memory_allocated())
            kq["vram_suy_luan_reserved"] = int(torch.cuda.max_memory_reserved())
        n = lambda m: sum(p.numel() for p in m.parameters())
        kq["tham_so"] = {"actor": n(agent.network.actor), "critic": n(agent.network.critic)}
        kq["tham_so"]["tong"] = sum(kq["tham_so"].values())
    kq["rss_dinh"] = _peak_rss()
    return kq


def do_huan_luyen(cfg, job):
    """(c) mot vong huan luyen day du, tach thu thap / compute_gae / update; (d) bo nho tung pha."""
    import torch
    from agents.ppo_agent import PPOAgent
    from agents.rollout_buffer import RolloutBuffer
    torch.manual_seed(0)
    np.random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cuda = dev == "cuda"
    env = _tao_moi_truong(cfg, job["n_skus"], job["unit"])
    N, n_steps = env.n_pairs, job["n_steps"]
    ppo = {**cfg["ppo"], "n_steps": n_steps, "target_kl": 1e9}
    agent = PPOAgent(env.obs_per_pair, N, env.n_action_levels, ppo, device=dev)
    buf = RolloutBuffer(n_steps, env.obs_per_pair, N, device=dev, group_size=env.n_skus,
                        normalize_per_pair=ppo.get("normalize_adv_per_pair", True))
    kq = {"N": N, "n_steps": n_steps, "rss_sau_tao_buffer": _rss(), "pha": {}}
    st = {"obs": env.reset(seed=0)[0]}

    def thu_thap():
        buf.reset()
        obs = st["obs"]
        for _ in range(n_steps):
            a, lp, v = agent.select_action(obs)
            nobs, _, te, tr, info = env.step(agent.env_action(a, env))
            nv = agent.select_action(nobs)[2] if (tr and not te) else None
            buf.add(obs, a, lp, info["local_scaled_rewards"], v, terminated=te,
                    episode_end=te or tr, next_value=nv)
            obs = env.reset()[0] if (te or tr) else nobs
        st["obs"] = obs

    def gae():
        buf.compute_gae(agent.select_action(st["obs"])[2], gamma=ppo["gamma"], gae_lambda=ppo["gae_lambda"])

    t = {"thu_thap": [], "compute_gae": [], "update": []}
    vram = {k: [0, 0] for k in t}
    rss = {k: 0 for k in t}
    for vong in range(job["warmup"] + job["reps"]):
        for ten, fn in [("thu_thap", thu_thap), ("compute_gae", gae), ("update", lambda: agent.update(buf))]:
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            fn()
            if cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if vong >= job["warmup"]:
                t[ten].append(dt)
            if cuda:
                vram[ten] = [max(vram[ten][0], torch.cuda.max_memory_allocated()),
                             max(vram[ten][1], torch.cuda.max_memory_reserved())]
            rss[ten] = max(rss[ten], _rss())
    tong = np.sum([t[k] for k in t], axis=0)
    for k in t:
        kq["pha"][k] = {"thoi_gian_s": _thong_ke(t[k]), "rss_sau_pha": rss[k],
                        "vram_allocated_dinh": int(vram[k][0]), "vram_reserved_dinh": int(vram[k][1])}
    kq["vong_huan_luyen_s"] = _thong_ke(tong)
    ppo_epochs, mb = int(ppo["ppo_epochs"]), int(ppo["mini_batch_size"])
    kq["so_lan_cap_nhat"] = ppo_epochs * -(-(n_steps * N) // mb)
    kq["buffer_ram_ly_thuyet"] = n_steps * N * BYTE_BUFFER_RAM
    kq["flat_cache_ly_thuyet"] = n_steps * N * BYTE_FLAT_CACHE
    kq["rss_dinh"] = _peak_rss()
    kq["vram_allocated_dinh"] = int(max(v[0] for v in vram.values()))
    kq["vram_reserved_dinh"] = int(max(v[1] for v in vram.values()))
    return kq


def tien_trinh_con(job_json, out_path):
    import yaml
    job = json.loads(job_json)
    cfg = yaml.safe_load(open(ROOT / job["config"], encoding="utf-8"))
    try:
        import torch
        oom = (MemoryError, torch.cuda.OutOfMemoryError)
    except Exception:
        oom = (MemoryError,)
    try:
        fn = do_huan_luyen if job["loai"] == "huan_luyen" else do_moi_truong_va_suy_luan
        kq = {"trang_thai": "ok", **fn(cfg, job)}
    except oom as e:
        kq = {"trang_thai": "het_bo_nho", "loi": f"{type(e).__name__}: {str(e)[:300]}",
              "rss_dinh": _peak_rss()}
    Path(out_path).write_text(json.dumps({**job, **kq}), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Tien trinh chinh
# --------------------------------------------------------------------------- #
def thong_tin_may():
    import psutil
    import torch
    vm = psutil.virtual_memory()
    info = {"cpu": platform.processor(), "so_luong_cpu": os.cpu_count(),
            "ram_tong_gb": round(vm.total / GB, 2), "ram_trong_luc_bat_dau_gb": round(vm.available / GB, 2),
            "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    try:
        name = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        info["cpu"] = name or info["cpu"]
    except Exception:
        pass
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info.update(gpu=torch.cuda.get_device_name(0), vram_tong_gb=round(total / GB, 2),
                    vram_trong_gb=round(free / GB, 2))
    return info


def commit_hien_tai():
    r = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=str(ROOT), capture_output=True, text=True)
    return r.stdout.strip() or "?"


def uoc_luong(job, T=1941, nen_gb=1.5):
    """Bo nho uoc luong (RAM, VRAM) byte. nen_gb: RSS nen cua tien trinh (Python + torch + CUDA),
    cap nhat theo so do cua muc truoc."""
    S, N = job["n_skus"], 10 * job["n_skus"]
    du_lieu = 2 * T * N * 4 * 2                         # cau + gia, x2 luc ghep lap
    ram = nen_gb * GB + du_lieu
    vram = 300 * 2 ** 20
    if job["loai"] == "huan_luyen":
        ram += job["n_steps"] * N * (BYTE_BUFFER_RAM + 16)   # + advantages, returns tam
        vram += job["n_steps"] * N * (BYTE_FLAT_CACHE + 16)  # + randperm int64, hieu tam
    return ram, vram


def chay_muc(job, het_gio=3600):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "kq.json"
        t0 = time.time()
        r = subprocess.run([sys.executable, __file__, "--_con", json.dumps(job), str(out)],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=het_gio)
        if out.exists():
            kq = json.loads(out.read_text(encoding="utf-8"))
        else:
            kq = {**job, "trang_thai": "loi_tien_trinh", "loi": (r.stderr or "")[-600:]}
        kq["thoi_gian_chay_s"] = round(time.time() - t0, 1)
        return kq


def khop_tuyen_tinh(N, y):
    N, y = np.asarray(N, float), np.asarray(y, float)
    if len(N) < 2:
        return None
    b, a = np.polyfit(N, y, 1)
    du = y - (a + b * N)
    r2 = 1 - (du ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-300)
    return {"a": float(a), "b": float(b), "r2": float(r2),
            "lech_tuong_doi_max": float(np.max(np.abs(du) / np.maximum(np.abs(y), 1e-300)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--levels", type=int, nargs="*", default=[30, 100, 300, 500, 1000, 2000, 3049],
                    help="So mat hang moi kho (10 kho); 500 va 2000 la muc giua")
    ap.add_argument("--n_steps_nho", type=int, nargs="*", default=[256, 128])
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--khoi", type=int, default=20, help="So buoc / lan goi trong moi lan do env va suy luan")
    ap.add_argument("--ram_frac", type=float, default=0.70)
    ap.add_argument("--vram_frac", type=float, default=0.85)
    ap.add_argument("--nhanh", action="store_true", help="Thu nhanh: 2 muc nho")
    ap.add_argument("--tag", default="")
    ap.add_argument("--_con", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._con:
        return tien_trinh_con(*a._con)

    import psutil
    import yaml
    cfg = yaml.safe_load(open(ROOT / a.config, encoding="utf-8"))
    n_steps = int(cfg["ppo"]["n_steps"])
    levels = [30, 100] if a.nhanh else a.levels
    may = thong_tin_may()
    vm = psutil.virtual_memory()
    # Nguong: 70% RAM tong, nhung khong vuot phan RAM dang trong (tru 0,5 GB du phong)
    ngan_sach_ram = min(a.ram_frac * vm.total, vm.available - 0.5 * GB)
    ngan_sach_vram = 0.0
    if may.get("cuda"):
        import torch
        free, total = torch.cuda.mem_get_info()
        ngan_sach_vram = min(a.vram_frac * total, free - 0.2 * GB)
    print(f"May: {may.get('cpu')} | RAM {may['ram_tong_gb']} GB (trong {may['ram_trong_luc_bat_dau_gb']}) | "
          f"{may.get('gpu', 'khong GPU')} {may.get('vram_tong_gb', '')} GB")
    print(f"Ngan sach: RAM {ngan_sach_ram / GB:.2f} GB, VRAM {ngan_sach_vram / GB:.2f} GB")

    base = dict(config=a.config, warmup=a.warmup, reps=a.reps, khoi=a.khoi)
    jobs = []
    for S in levels:
        jobs.append({**base, "loai": "moi_truong_suy_luan", "n_skus": S, "unit": "pair"})
        jobs.append({**base, "loai": "huan_luyen", "n_skus": S, "unit": "pair", "n_steps": n_steps})
    for S in levels:                                       # do them n_steps nho cho N lon
        if S >= 300:
            for ns in a.n_steps_nho:
                jobs.append({**base, "loai": "huan_luyen", "n_skus": S, "unit": "pair", "n_steps": ns})
    for unit in ("category", "department"):               # tac tu theo nhom, du lieu that 30 mat hang
        jobs.append({**base, "loai": "moi_truong_suy_luan", "n_skus": 30, "unit": unit})
        jobs.append({**base, "loai": "huan_luyen", "n_skus": 30, "unit": unit, "n_steps": n_steps})

    ket_qua, dung = [], set()
    nen_gb = 1.5
    for job in jobs:
        khoa = (job["loai"], job.get("n_steps"), job["unit"])
        ram, vram = uoc_luong(job, nen_gb=nen_gb)
        ten = f"{job['loai']:<20s} S={job['n_skus']:<5d} N={10 * job['n_skus']:<6d} " \
              f"unit={job['unit']:<10s} n_steps={job.get('n_steps', '-')}"
        if khoa in dung:
            ket_qua.append({**job, "trang_thai": "bo_qua_vi_muc_nho_hon_da_that_bai"})
            print(f"  {ten}  BO QUA (muc nho hon da that bai)")
            continue
        if ram > ngan_sach_ram or (job["loai"] == "huan_luyen" and vram > ngan_sach_vram):
            ket_qua.append({**job, "trang_thai": "uoc_luong_vuot_nguong",
                            "ram_uoc_luong": int(ram), "vram_uoc_luong": int(vram)})
            dung.add(khoa)
            print(f"  {ten}  KHONG CHAY: uoc luong RAM {ram / GB:.2f} GB, VRAM {vram / GB:.2f} GB vuot nguong")
            continue
        kq = chay_muc(job)
        kq.update(ram_uoc_luong=int(ram), vram_uoc_luong=int(vram))
        ket_qua.append(kq)
        if kq["trang_thai"] != "ok":
            dung.add(khoa)
            print(f"  {ten}  {kq['trang_thai']}: {kq.get('loi', '')[:200]}")
            continue
        if job["loai"] == "moi_truong_suy_luan" and job["n_skus"] == levels[0]:
            nen_gb = max(nen_gb, kq["rss_dinh"] / GB)
        if job["loai"] == "huan_luyen":
            print(f"  {ten}  vong={kq['vong_huan_luyen_s']['trung_vi']:.2f}s  RSS dinh={kq['rss_dinh'] / GB:.2f} GB"
                  f"  VRAM={kq['vram_allocated_dinh'] / GB:.2f} GB  ({kq['thoi_gian_chay_s']:.0f}s)")
        else:
            print(f"  {ten}  step={kq['env_step_ms']['trung_vi']:.3f}ms  "
                  f"GPU={kq.get('suy_luan_cuda_ms', {}).get('trung_vi', float('nan')):.3f}ms  "
                  f"CPU={kq['suy_luan_cpu_ms']['trung_vi']:.3f}ms  RSS dinh={kq['rss_dinh'] / GB:.2f} GB")

    tong_hop = tong_hop_ket_qua(ket_qua, n_steps, ngan_sach_ram, ngan_sach_vram)
    suffix = f"_{a.tag}" if a.tag else ""
    out_dir = ROOT / cfg["paths"]["results_dir"]
    out = {"mo_ta": "Do tai nguyen theo so tac tu (Phan 1)",
           "nguon_du_lieu": "ghep_lap_30_mat_hang",
           "ghi_chu_du_lieu": "n_skus != 30: cau va gia ghep lap 30 mat hang that bang np.tile theo truc SKU; "
                              "chi de do tai nguyen, khong dung de noi ve chat luong chinh sach. Muc 30/70 tac tu "
                              "(agent_unit category/department) dung du lieu that.",
           "lenh": " ".join([Path(sys.executable).name, *sys.argv]), "seed": 0, "commit": commit_hien_tai(),
           "thoi_diem": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "may": may,
           "cau_hinh_do": {"warmup": a.warmup, "reps": a.reps, "khoi_buoc": a.khoi, "n_steps": n_steps,
                           "ppo_epochs": cfg["ppo"]["ppo_epochs"], "mini_batch_size": cfg["ppo"]["mini_batch_size"],
                           "target_kl": "1e9 (ban sao trong bo nho, so lan cap nhat co dinh)",
                           "suy_luan": "Actor tat dinh: chep quan sat (N, 44) sang thiet bi, Actor, argmax, chep ve",
                           "ngan_sach_ram_gb": ngan_sach_ram / GB, "ngan_sach_vram_gb": ngan_sach_vram / GB,
                           "byte_buffer_ram_moi_buoc_cap": BYTE_BUFFER_RAM,
                           "byte_flat_cache_moi_buoc_cap": BYTE_FLAT_CACHE},
           **tong_hop, "chi_tiet": ket_qua}
    (out_dir / f"scalability{suffix}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    ghi_csv(ket_qua, out_dir / f"scalability{suffix}.csv")
    ve_hinh(ket_qua, n_steps, out_dir, suffix)
    in_bang(ket_qua, tong_hop)
    print(f"Da luu {out_dir / f'scalability{suffix}.json'}")


def tong_hop_ket_qua(kq, n_steps, ngan_sach_ram, ngan_sach_vram):
    ok = lambda r: r.get("trang_thai") == "ok" and r["unit"] == "pair"
    env = sorted([r for r in kq if ok(r) and r["loai"] == "moi_truong_suy_luan"], key=lambda r: r["N"])
    tr = lambda ns: sorted([r for r in kq if ok(r) and r["loai"] == "huan_luyen" and r["n_steps"] == ns],
                           key=lambda r: r["N"])
    nmax = lambda rs: max((r["N"] for r in rs), default=None)
    thu_toi_da = max(10 * r["n_skus"] for r in kq)
    ns_nho = sorted({r["n_steps"] for r in kq if r["loai"] == "huan_luyen" and r["n_steps"] != n_steps},
                    reverse=True)
    N_max = {"suy_luan": nmax(env), f"huan_luyen_n_steps_{n_steps}": nmax(tr(n_steps)),
             **{f"huan_luyen_n_steps_{ns}": nmax(tr(ns)) for ns in ns_nho},
             "muc_lon_nhat_da_thu": thu_toi_da,
             "ghi_chu": "N_max = muc lon nhat CHAY DUOC trong cac muc da thu; bang muc_lon_nhat_da_thu nghia la "
                        "gioi han that con cao hon (>=). (iii) _flat_cache o CPU khi agent o GPU can sua "
                        "RolloutBuffer.get_batches (chuyen tung lo sang thiet bi) - chi de xuat, khong sua."}
    tuyen_tinh = {}
    for ten, rs, f in [("env_step_ms", env, lambda r: r["env_step_ms"]["trung_vi"]),
                       ("suy_luan_cpu_ms", env, lambda r: r["suy_luan_cpu_ms"]["trung_vi"]),
                       ("suy_luan_cuda_ms", [r for r in env if "suy_luan_cuda_ms" in r],
                        lambda r: r["suy_luan_cuda_ms"]["trung_vi"]),
                       ("rss_dinh_suy_luan_byte", env, lambda r: r["rss_dinh"]),
                       *[(f"vong_huan_luyen_s_n_steps_{ns}", tr(ns), lambda r: r["vong_huan_luyen_s"]["trung_vi"])
                         for ns in [n_steps, *ns_nho]],
                       *[(f"rss_dinh_huan_luyen_byte_n_steps_{ns}", tr(ns), lambda r: r["rss_dinh"])
                         for ns in [n_steps, *ns_nho]],
                       *[(f"vram_dinh_huan_luyen_byte_n_steps_{ns}", tr(ns), lambda r: r["vram_allocated_dinh"])
                         for ns in [n_steps, *ns_nho]]]:
        fit = khop_tuyen_tinh([r["N"] for r in rs], [f(r) for r in rs])
        if fit:
            tuyen_tinh[ten] = fit
    # Uoc luong N toi da theo duong tuyen tinh bo nho (ngoai suy, ghi ro la uoc luong)
    ngoai_suy = {}
    for ns in [n_steps, *ns_nho]:
        fr, fv = tuyen_tinh.get(f"rss_dinh_huan_luyen_byte_n_steps_{ns}"), \
            tuyen_tinh.get(f"vram_dinh_huan_luyen_byte_n_steps_{ns}")
        if fr and fv and fr["b"] > 0 and fv["b"] > 0:
            ngoai_suy[f"n_steps_{ns}"] = int(min((ngan_sach_ram - fr["a"]) / fr["b"],
                                                 (ngan_sach_vram - fv["a"]) / fv["b"]))
    N_max["uoc_luong_ngoai_suy_tuyen_tinh"] = ngoai_suy
    so_tham_so = sorted({r["tham_so"]["tong"] for r in kq if r.get("trang_thai") == "ok" and "tham_so" in r})
    return {"N_max": N_max, "tuyen_tinh": tuyen_tinh, "so_tham_so_moi_muc": so_tham_so}


def ghi_csv(kq, path):
    rows = []
    for r in kq:
        g = dict(N=10 * r["n_skus"] if r["unit"] == "pair" else r.get("N", ""), n_skus=r["n_skus"], unit=r["unit"],
                 loai=r["loai"], n_steps=r.get("n_steps", ""), trang_thai=r.get("trang_thai"))
        if r.get("trang_thai") != "ok":
            rows.append({**g, "phep_do": "", "trung_vi": "", "q1": "", "q3": "", "don_vi": ""})
            continue
        g["N"] = r["N"]
        do = []
        if r["loai"] == "huan_luyen":
            do += [("vong_huan_luyen", r["vong_huan_luyen_s"], "s")]
            do += [(f"pha_{k}", v["thoi_gian_s"], "s") for k, v in r["pha"].items()]
            do += [("rss_dinh", r["rss_dinh"] / GB, "GB"), ("vram_allocated_dinh", r["vram_allocated_dinh"] / GB, "GB"),
                   ("vram_reserved_dinh", r["vram_reserved_dinh"] / GB, "GB"),
                   ("buffer_ram_ly_thuyet", r["buffer_ram_ly_thuyet"] / GB, "GB"),
                   ("flat_cache_ly_thuyet", r["flat_cache_ly_thuyet"] / GB, "GB"),
                   ("so_lan_cap_nhat", r["so_lan_cap_nhat"], "lan")]
        else:
            do += [("env_step", r["env_step_ms"], "ms"), ("env_step_moi_cap", r["env_step_us_moi_cap"], "us"),
                   ("suy_luan_cpu", r["suy_luan_cpu_ms"], "ms")]
            if "suy_luan_cuda_ms" in r:
                do += [("suy_luan_gpu", r["suy_luan_cuda_ms"], "ms")]
            do += [("rss_dinh", r["rss_dinh"] / GB, "GB"), ("tham_so_tong", r["tham_so"]["tong"], "")]
        for ten, v, dv in do:
            if isinstance(v, dict):
                rows.append({**g, "phep_do": ten, "trung_vi": v["trung_vi"], "q1": v["q1"], "q3": v["q3"], "don_vi": dv})
            else:
                rows.append({**g, "phep_do": ten, "trung_vi": v, "q1": "", "q3": "", "don_vi": dv})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _truc_x(ax, ok):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax.xaxis.set_major_locator(FixedLocator([n for n in (300, 1000, 3000, 10000, 30490)
                                             if n in {r["N"] for r in ok}]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.xaxis.set_minor_formatter(NullFormatter())


def ve_hinh(kq, n_steps, out_dir, suffix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.fontsize": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9})
    cm = 1 / 2.54
    ok = [r for r in kq if r.get("trang_thai") == "ok" and r["unit"] == "pair"]
    env = sorted([r for r in ok if r["loai"] == "moi_truong_suy_luan"], key=lambda r: r["N"])
    tr = lambda ns: sorted([r for r in ok if r["loai"] == "huan_luyen" and r["n_steps"] == ns], key=lambda r: r["N"])
    ns_nho = sorted({r["n_steps"] for r in ok if r["loai"] == "huan_luyen" and r["n_steps"] != n_steps}, reverse=True)

    fig, ax = plt.subplots(figsize=(15.5 * cm, 7.5 * cm))
    ve = [("Bước mô phỏng", env, lambda r: r["env_step_ms"]["trung_vi"] / 1e3, "-", "o", "#2a78d6"),
          ("Suy luận, GPU", [r for r in env if "suy_luan_cuda_ms" in r],
           lambda r: r["suy_luan_cuda_ms"]["trung_vi"] / 1e3, "--", "s", "#eb6834"),
          ("Suy luận, CPU", env, lambda r: r["suy_luan_cpu_ms"]["trung_vi"] / 1e3, ":", "^", "#eda100"),
          ("Huấn luyện, " + f"{n_steps:,}".replace(",", ".") + " bước", tr(n_steps),
           lambda r: r["vong_huan_luyen_s"]["trung_vi"], "-.", "D", "#1baf7a")]
    for ns in ns_nho[:1]:
        ve.append((f"Huấn luyện, {ns} bước", tr(ns), lambda r: r["vong_huan_luyen_s"]["trung_vi"],
                   (0, (5, 1, 1, 1)), "v", "#e87ba4"))
    for nhan, rs, f, ls, mk, mau in ve:
        if rs:
            ax.plot([r["N"] for r in rs], [f(r) for r in rs], ls=ls, marker=mk, color=mau, label=nhan, lw=1.4, ms=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Số tác tử (cặp kho - mặt hàng)")
    ax.set_ylabel("Thời gian (giây, thang log)")
    _truc_x(ax, ok)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.grid(alpha=0.3, which="both", lw=0.4)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.subplots_adjust(left=0.11, right=0.62, bottom=0.17, top=0.96)
    fig.savefig(out_dir / f"scalability_time{suffix}.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(15.5 * cm, 7.5 * cm))
    rs = tr(n_steps)
    ve = [("RAM, huấn luyện " + f"{n_steps:,}".replace(",", ".") + " bước", rs, lambda r: r["rss_dinh"] / GB,
           "-", "o", "#2a78d6"),
          ("Bộ đệm RAM, lý thuyết", rs, lambda r: r["buffer_ram_ly_thuyet"] / GB, ":", None, "#2a78d6"),
          ("VRAM, huấn luyện " + f"{n_steps:,}".replace(",", ".") + " bước", rs, lambda r: r["vram_allocated_dinh"] / GB, "--", "s", "#eb6834"),
          ("Bản phẳng VRAM, lý thuyết", rs, lambda r: r["flat_cache_ly_thuyet"] / GB, "-.", None,
           "#eb6834"),
          ("RAM, suy luận", env, lambda r: r["rss_dinh"] / GB, (0, (5, 1, 1, 1)), "^",
           "#1baf7a")]
    for ns in ns_nho[:1]:
        ve.append((f"RAM, huấn luyện {ns} bước", tr(ns), lambda r: r["rss_dinh"] / GB,
                   (0, (1, 1)), "v", "#e87ba4"))
    for nhan, rr, f, ls, mk, mau in ve:
        if rr:
            ax.plot([r["N"] for r in rr], [f(r) for r in rr], ls=ls, marker=mk, color=mau, label=nhan, lw=1.4, ms=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Số tác tử (cặp kho - mặt hàng)")
    ax.set_ylabel("Bộ nhớ đỉnh (GB, thang log)")
    _truc_x(ax, ok)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.grid(alpha=0.3, which="both", lw=0.4)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.subplots_adjust(left=0.11, right=0.58, bottom=0.17, top=0.96)
    fig.savefig(out_dir / f"scalability_memory{suffix}.png", dpi=300)
    plt.close(fig)


def in_bang(kq, th):
    print("\n" + "=" * 100)
    print(f"{'N':>7} {'unit':<10} {'loai':<20} {'n_steps':>7} {'step ms':>9} {'GPU ms':>8} {'CPU ms':>8} "
          f"{'vong s':>8} {'RSS GB':>7} {'VRAM GB':>8}  trang thai")
    for r in kq:
        ok = r.get("trang_thai") == "ok"
        f = lambda k: f"{r[k]['trung_vi']:.3f}" if ok and k in r else "-"
        print(f"{r.get('N', 10 * r['n_skus']):>7} {r['unit']:<10} {r['loai']:<20} {r.get('n_steps', '-'):>7} "
              f"{f('env_step_ms'):>9} {f('suy_luan_cuda_ms'):>8} {f('suy_luan_cpu_ms'):>8} {f('vong_huan_luyen_s'):>8} "
              f"{(r['rss_dinh'] / GB if ok else float('nan')):7.2f} "
              f"{(r.get('vram_allocated_dinh', 0) / GB if ok else float('nan')):8.2f}  {r.get('trang_thai')}")
    print("N_max:", json.dumps(th["N_max"], ensure_ascii=False))
    print("So tham so moi muc:", th["so_tham_so_moi_muc"])


if __name__ == "__main__":
    main()

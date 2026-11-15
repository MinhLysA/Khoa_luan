"""
scripts/cost_service_frontier.py
=====================
So cac diem IPPO (mo hinh chinh va cac gia tri phi_dv) voi duong bien chi phi -
fill cua tung baseline, doc chi phi baseline tai cac muc phuc vu 85, 88, 90, 92%. Doc results/baseline_frontier.json (compare_same_service.py) va results/summary_<tag>.json.

Cach dung:
    python scripts/cost_service_frontier.py --tags main_s42 phi20_s42 phi60_s42
"""
import argparse
import json

from common import ROOT, load_config

MUC = (0.85, 0.88, 0.90, 0.92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()

    from compare_same_service import duong_test, doc_tai

    res = ROOT / load_config(a.config)["paths"]["results_dir"]
    bien = json.loads((res / "baseline_frontier.json").read_text(encoding="utf-8"))
    ippo = {}
    for t in a.tags:
        p = res / f"summary_{t}.json"
        if p.exists():
            r = next(x for x in json.loads(p.read_text(encoding="utf-8"))["summary"] if x["policy"] == "IPPO")
            ippo[t] = (r["fill_rate_mean"], r["total_cost_mean"])
    if not ippo:
        raise SystemExit("Chua co summary cua cac tag da chon")

    bang = {}
    for ten, diem in bien.items():
        f, c = duong_test(diem)
        bang[ten] = {f"{m:.0%}": doc_tai(f, c, m) for m in MUC}

    # Chenh lech cua tung diem IPPO so voi baseline doc tai dung fill cua diem do
    so_sanh = {t: {ten: None if (x := doc_tai(*duong_test(d), v[0])) is None
                   else float(100 * (v[1] / x - 1)) for ten, d in bien.items()}
               for t, v in ippo.items()}
    (res / "cost_service_frontier.json").write_text(json.dumps(
        {"ippo": {t: {"fill": v[0], "cost": v[1]} for t, v in ippo.items()},
         "baseline_tai_muc": bang, "ippo_so_voi_baseline_percent": so_sanh},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print("Da luu results/cost_service_frontier.json")
    for t, v in so_sanh.items():
        print(t, {k: None if x is None else round(x, 1) for k, x in v.items()})


if __name__ == "__main__":
    main()

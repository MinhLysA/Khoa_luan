"""
tests/test_hoi_phuc.py
======================
Kiem thu so ngay hoi phuc sau soc cau (scripts/regime_analysis.py: so_ngay_hoi_phuc).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def test_so_ngay_hoi_phuc_dung_dinh_nghia():
    from regime_analysis import so_ngay_hoi_phuc
    x0, s0, L = 100, 128, 28                      # chuoi bat dau ngay 100, soc [128, 156)
    fill = np.full(28 + 28 + 40, 0.90)
    fill[28:56] = 0.60                            # trong soc
    fill[56:66] = 0.80                            # 10 ngay dau sau soc con thap
    cp = np.full_like(fill, 100.0)
    cp[56:60] = 150.0                             # 4 ngay dau sau soc chi phi cao
    r = so_ngay_hoi_phuc(fill, cp, x0, s0, L, fill_truoc=0.90, chi_phi_truoc=100.0)
    assert r["so_ngay_hoi_phuc_fill"] == 10       # cua so [10, 17) sau soc deu 0,90
    assert r["so_ngay_hoi_phuc_chi_phi"] == 4
    r = so_ngay_hoi_phuc(np.r_[fill[:56], np.full(40, 0.5)], cp, x0, s0, L, 0.90, 100.0)
    assert r["so_ngay_hoi_phuc_fill"] == "không hồi phục"
    r = so_ngay_hoi_phuc(fill[:56], cp[:56], x0, s0, L, 0.90, 100.0)      # soc keo den het du lieu
    assert r["so_ngay_hoi_phuc_fill"] == "không quan sát được"

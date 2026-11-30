"""Checks for select_case_studies scoring (no data or GPU needed): python test_case_studies.py"""
import numpy as np
from select_case_studies import scenario_metrics, scenario_score, pick

H = 64
def ev(*boxes):
    m = np.zeros((H, H), bool)
    for y0, y1, x0, x1 in boxes:
        m[y0:y1, x0:x1] = True
    return m
blank = np.zeros((H, H), bool)

# initiation: no lightning in context, new cell at +60
m = scenario_metrics(np.stack([blank] * 36), np.stack([blank] * 5 + [ev((10, 20, 10, 20))]), 6, 3.14)
assert m["init60"] == 100 and scenario_score(m, "initiation") == 100 and scenario_score(m, "decay") is None
# lightning just next to recent lightning is not initiation
m = scenario_metrics(np.stack([blank] * 35 + [ev((10, 20, 12, 18))]), np.stack([blank] * 5 + [ev((10, 20, 10, 20))]), 6, 3.14)
assert m["init60"] == 0 and scenario_score(m, "initiation") is None
# decay
m = scenario_metrics(np.stack([ev((0, 30, 0, 30))] * 36), np.stack([blank] * 5 + [ev((0, 5, 0, 5))]), 6, 3.14)
assert scenario_score(m, "decay") == 900 - 25
# propagation: same 20x20 cell moved 20 px (63 km)
m = scenario_metrics(np.stack([ev((5, 25, 5, 25))] * 36), np.stack([blank] * 5 + [ev((5, 25, 25, 45))]), 6, 3.14)
assert abs(m["disp_km"] - 62.8) < 0.1 and scenario_score(m, "propagation") > 60
# pick: one per region and day, best first
c = [{"region": "r1", "t0": "2026-01-01T12", "a0": 0, "a60": n, "init60": n, "disp_km": np.nan} for n in (50, 80)]
c.append({"region": "r2", "t0": "2026-01-01T12", "a0": 0, "a60": 40, "init60": 40, "disp_km": np.nan})
assert [x["init60"] for x in pick(c, "initiation", 3)] == [80, 40]
print("ok scores")

# event geolocation from a crop's world file (x_luc/y_luc = centre of the upper-left pixel)
import os, tempfile
from select_case_studies import wld_for, read_wld, lonlat_to_px
d = tempfile.mkdtemp()
ir = os.path.join(d, "00012_20260104T153000Z_20260104T153959Z_ir.png"); open(ir, "w").close()
with open(os.path.join(d, "00012_20260104T153000Z_20260104T153959Z.wld"), "w") as f:
    f.write("0.0285\n0\n0\n-0.0285\n27.975\n4.25666\n")
w = read_wld(wld_for(ir))
col, row = lonlat_to_px(w, 27.975 + 0.0285 * 100, 4.25666 - 0.0285 * 50)
assert abs(col - 100) < 1e-6 and abs(row - 50) < 1e-6
print("ok geo")

# forecast-time window: Kabale reported 13:30-15:00 UTC -> forecast hour must contain 14:15
from datetime import datetime
from select_case_studies import t0_window
lo, hi = t0_window(datetime(2026, 5, 3, 13, 30), datetime(2026, 5, 3, 15, 0), True, 10, 6)
assert (lo, hi) == (datetime(2026, 5, 3, 13, 15), datetime(2026, 5, 3, 14, 5))
lo, hi = t0_window(datetime(2026, 4, 13, 0, 0), datetime(2026, 4, 13, 23, 50), False, 10, 6)
assert (lo, hi) == (datetime(2026, 4, 12, 23, 50), datetime(2026, 4, 13, 22, 50))
print("ok window")

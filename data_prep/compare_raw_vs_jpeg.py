"""
compare_raw_vs_jpeg.py -- recover the brightness-temperature -> grey-level mapping of the Data
Tailor IR 10.5 um JPEGs by pairing each raw FCI L1c pixel (calibrated to brightness temperature with
satpy) with the JPEG pixel that contains it (located with the JPEG's own world file, the convention
used by projection_rutine_v2.py).

Run after download_raw_ir105_samples.py, from the same folder:

    pip install satpy                       # reader 'fci_l1c_nc'
    python compare_raw_vs_jpeg.py           # all samples in raw_ir_105/
    python compare_raw_vs_jpeg.py --selftest

Per sample it fits T = a * grey + b to the median brightness temperature of each unsaturated grey
level (1-254) and reports:
  T(0), T(255)      temperatures at the ends of the linear mapping (K)
  max_dev           largest deviation of a grey level's median from the line (K): small = linear
  bt_at_0 / bt_at_255  median BT of pixels stored as 0 / 255 (how far beyond the ends clipping reaches)
  frac_0, frac_255  share of compared pixels that are saturated
A FIXED mapping gives the same T(0) and T(255) for every sample (within about 1 K).
Writes raw_vs_jpeg_mapping.csv and raw_vs_jpeg_mapping.png next to raw_ir_105/.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from PIL import Image


def read_wld(path):
    v = [float(x) for x in open(path).read().split()]
    return {"x_size": v[0], "y_size": v[3], "x_luc": v[4], "y_luc": v[5]}


def pair_pixels(grey_img, wld, lons, lats, bt, lon_box=(-40, 40)):
    """(grey, BT) pairs: each finite FCI pixel inside lon_box -> the JPEG pixel containing it."""
    ok = np.isfinite(bt) & np.isfinite(lons) & np.isfinite(lats) & (lons >= lon_box[0]) & (lons <= lon_box[1])
    col = np.rint((lons[ok] - wld["x_luc"]) / wld["x_size"]).astype(int)
    row = np.rint((lats[ok] - wld["y_luc"]) / wld["y_size"]).astype(int)
    h, w = grey_img.shape
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    return grey_img[row[inside], col[inside]].astype(int), bt[ok][inside].astype(float)


def fit_mapping(grey, bt, min_count=50):
    """Linear fit of the median BT per unsaturated grey level; returns a dict of diagnostics."""
    levels, med, cnt = [], [], []
    for g in range(1, 255):
        sel = bt[grey == g]
        if sel.size >= min_count:
            levels.append(g); med.append(np.median(sel)); cnt.append(sel.size)
    levels, med = np.array(levels), np.array(med)
    a, b = np.polyfit(levels, med, 1, w=np.sqrt(cnt))
    dev = med - (a * levels + b)
    r = np.corrcoef(grey[(grey > 0) & (grey < 255)], bt[(grey > 0) & (grey < 255)])[0, 1]
    q = lambda x: float(np.median(x)) if x.size else np.nan
    return {"n_pairs": int(grey.size), "n_levels": int(levels.size), "r": float(r),
            "K_per_level": float(a), "T(0)": float(b), "T(255)": float(a * 255 + b),
            "max_dev": float(np.abs(dev).max()), "bt_at_0": q(bt[grey == 0]), "bt_at_255": q(bt[grey == 255]),
            "frac_0": float((grey == 0).mean()), "frac_255": float((grey == 255).mean()),
            "_levels": levels, "_med": med}


def load_bt(files):
    from satpy import Scene                                   # only needed for real data
    scn = Scene(reader="fci_l1c_nc", filenames=files)
    scn.load(["ir_105"], calibration="brightness_temperature")
    da = scn["ir_105"]
    lons, lats = da.attrs["area"].get_lonlats()
    return np.asarray(lons), np.asarray(lats), np.asarray(da.values)


def selftest():
    """Synthetic JPEG with a known clipped linear mapping (205-315 K) + JPEG-like noise."""
    rng = np.random.default_rng(0)
    bt = np.concatenate([rng.uniform(185, 300, 400_000), rng.uniform(300, 330, 50_000)])
    grey = np.clip(np.rint(255 * (bt - 205) / 110 + rng.normal(0, 1.5, bt.size)), 0, 255).astype(int)
    f = fit_mapping(grey, bt)
    assert abs(f["T(0)"] - 205) < 0.5 and abs(f["T(255)"] - 315) < 0.5, f
    assert f["bt_at_0"] < 205 and f["bt_at_255"] > 315 and f["r"] > 0.99
    # pixel location: a pixel centre maps back onto itself through the world file
    wld = {"x_size": 0.0284, "y_size": -0.0284, "x_luc": -80.0, "y_luc": 80.0}
    img = np.arange(100 * 100).reshape(100, 100) % 256
    lon, lat = np.array([-80.0 + 0.0284 * 7]), np.array([80.0 - 0.0284 * 3])
    g, _ = pair_pixels(img, wld, lon, lat, np.array([250.0]), lon_box=(-90, 90))
    assert g[0] == img[3, 7]
    print(f"selftest ok: T(0)={f['T(0)']:.2f} K, T(255)={f['T(255)']:.2f} K (true 205, 315)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--raw_root", default="raw_ir_105")
    p.add_argument("--lon_box", nargs=2, type=float, default=[-40, 40])
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        return selftest()

    rows = []
    for man_path in sorted(glob.glob(os.path.join(a.raw_root, "*", "manifest.json"))):
        man = json.load(open(man_path))
        folder = os.path.dirname(man_path)
        files = sorted(glob.glob(os.path.join(folder, "*.nc")))
        lons, lats, bt = load_bt(files)
        grey_img = np.asarray(Image.open(man["jpeg"]).convert("L"))
        grey, b = pair_pixels(grey_img, read_wld(man["wld"]), lons, lats, bt, tuple(a.lon_box))
        f = fit_mapping(grey, b)
        f["sample"] = os.path.basename(folder)
        f["lat_range"] = f"{np.nanmin(lats[np.isfinite(bt)]):.0f}..{np.nanmax(lats[np.isfinite(bt)]):.0f}"
        rows.append(f)
        print(f"{f['sample']}  lat {f['lat_range']}  n={f['n_pairs']}  r={f['r']:.4f}  "
              f"T(0)={f['T(0)']:.1f} K  T(255)={f['T(255)']:.1f} K  {f['K_per_level']:.3f} K/level  "
              f"max_dev={f['max_dev']:.2f} K  at0={f['bt_at_0']:.1f} K ({100*f['frac_0']:.3f}%)  "
              f"at255={f['bt_at_255']:.1f} K ({100*f['frac_255']:.3f}%)")
    if not rows:
        raise SystemExit(f"no samples with manifest.json in {a.raw_root}/ -- run download_raw_ir105_samples.py first")

    t0, t255 = np.array([r["T(0)"] for r in rows]), np.array([r["T(255)"] for r in rows])
    print(f"\nacross {len(rows)} samples: T(0) {t0.mean():.1f} +- {t0.std():.1f} K, "
          f"T(255) {t255.mean():.1f} +- {t255.std():.1f} K  (fixed mapping if both spreads ~1 K or less)")

    out = os.path.dirname(os.path.abspath(a.raw_root))
    keys = [k for k in rows[0] if not k.startswith("_")]
    with open(os.path.join(out, "raw_vs_jpeg_mapping.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader()
        wr.writerows({k: r[k] for k in keys} for r in rows)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        ax.plot(r["_levels"], r["_med"], lw=1, label=r["sample"][:13])
    ax.set_xlabel("JPEG grey level", fontweight="bold"); ax.set_ylabel("Median FCI 10.5 um BT (K)", fontweight="bold")
    ax.legend(fontsize=6, loc="lower right"); ax.grid(alpha=0.3)
    fig.savefig(os.path.join(out, "raw_vs_jpeg_mapping.png"), dpi=150, bbox_inches="tight")
    print(f"wrote {out}/raw_vs_jpeg_mapping.csv and .png")


if __name__ == "__main__":
    main()

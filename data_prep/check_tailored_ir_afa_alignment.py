"""
check_tailored_ir_afa_alignment.py -- is a Data Tailor IR 10.5 um NetCDF (native FCI grid, ROI cut)
pixel-aligned with the LI-2-AFA fixed grid?

The tailored file's x/y coordinates (metres) are scaled ~0.1% off the FCI 2-km grid
(1997.84 / 1998.02 m instead of 1999.99 m = 5.58871526e-05 rad x 35786400 m), so they cannot be
trusted to the pixel. Two independent checks:

  A. (optional, needs a raw L1c repeat cycle in --raw_dir) the tailored radiances must be an EXACT
     sub-array of the raw L1c ir_105 radiances -> proves no resampling and gives the exact offset.
  B. (needs the LI-2-AFA file of the same repeat cycle) lightning must sit on the coldest cloud tops:
     the mean radiance at AFA>0 pixels, for integer shifts of the AFA grid around the metadata
     estimate, must be lowest at shift (0, 0).

    python check_tailored_ir_afa_alignment.py --ir FCIL1FDHSI_..._FC.nc --afa W_XX-...AFA...nc \
        [--raw_dir raw_ir_105/20250715120007_20250715120934]
"""
import argparse
import glob

import netCDF4 as nc
import numpy as np

H = 35786400.0                                   # perspective_point_height of the tailored file
SX, OX = -5.58871526031607e-05, 0.155617776423501   # LI/FCI 2-km fixed grid: angle = s*index + o
SY, OY = 5.58871526031607e-05, -0.155617776423501


def read_ir(path):
    d = nc.Dataset(path); d.set_auto_mask(False)
    L = d["ir_105_effective_radiance"][:].astype(np.float64)
    L[L == 65535] = np.nan
    return L, d["x"][:], d["y"][:]


def read_afa(path):
    """10-min AFA per fixed-grid (col, row), 1-based, summed over the 30-s accumulations."""
    d = nc.Dataset(path); d.set_auto_mask(False)
    xv, yv = d["x"], d["y"]
    col = np.rint((xv[:] - OX) / SX).astype(int)    # netCDF4 applies scale_factor/add_offset -> angle -> index
    row = np.rint((yv[:] - OY) / SY).astype(int)
    afa = d["accumulated_flash_area"][:].astype(np.int64)
    grid = {}
    for c, r, a in zip(col, row, afa):
        grid[(c, r)] = grid.get((c, r), 0) + a
    return grid


def metadata_origin(x, y):
    """Fixed-grid (col, row) of tailored pixel (0, 0) from the file's coordinates (approximate).
    In the tailored file y[0] is the SOUTHERN edge (y increases with the row index) and x increases
    eastward, while the fixed-grid column increases westward."""
    return (x[0] / H - OX) / SX, (y[0] / H - OY) / SY


def check_raw(L, raw_dir, c0, r0):
    from satpy import Scene
    scn = Scene(reader="fci_l1c_nc", filenames=sorted(glob.glob(f"{raw_dir}/*.nc")))
    scn.load(["ir_105"], calibration="radiance")
    R = np.asarray(scn["ir_105"].values, dtype=np.float64)
    n = R.shape[0]
    ti, tj = L.shape[0] // 2, L.shape[1] // 2
    patch = L[ti - 50:ti + 50, tj - 50:tj + 50]
    best = None
    # satpy's array orientation is not assumed: try the four flips around the metadata estimate
    for flip_r in (False, True):
        for flip_c in (False, True):
            A = R[::-1] if flip_r else R
            A = A[:, ::-1] if flip_c else A
            # The tailored tile runs south->north (row) and west->east (col). In an array with that
            # orientation, fixed-grid row r sits at index r-1 and fixed-grid col c at n-c; only the
            # flip that gives satpy's array this orientation will match.
            rr = (r0 + ti) - 1
            cc = n - (c0 - tj)
            for dr in range(-12, 13):
                for dc in range(-12, 13):
                    i0, j0 = int(rr) + dr - 50, int(cc) + dc - 50
                    if i0 < 0 or j0 < 0 or i0 + 100 > n or j0 + 100 > n:
                        continue
                    sub = A[i0:i0 + 100, j0:j0 + 100]
                    ok = np.isfinite(sub) & np.isfinite(patch)
                    if ok.sum() < 5000:
                        continue
                    exact = np.mean(np.abs(sub[ok] - patch[ok]) < 1e-3)
                    if best is None or exact > best[0]:
                        best = (exact, flip_r, flip_c, dr, dc)
    print(f"A. raw L1c match: {100 * best[0]:.2f}% of pixels identical "
          f"(flips row/col {best[1]}/{best[2]}, offset {best[3]}, {best[4]})")
    print("   100% = tailored file is the native grid, not resampled" if best[0] > 0.999
          else "   < 100%: values differ -> resampled or misplaced; inspect before using")


def check_afa(L, grid, c0, r0, max_shift=4):
    """Mean radiance at lightning pixels for integer shifts of the tailored->fixed-grid origin."""
    ny, nx = L.shape
    C0, R0 = int(np.rint(c0)), int(np.rint(r0))
    cells = [(c, r, a) for (c, r), a in grid.items()]
    c = np.array([k[0] for k in cells]); r = np.array([k[1] for k in cells])
    res = np.full((2 * max_shift + 1, 2 * max_shift + 1), np.nan)
    n_light = 0
    for a, dr in enumerate(range(-max_shift, max_shift + 1)):
        for b, dc in enumerate(range(-max_shift, max_shift + 1)):
            j = (C0 + dc) - c          # tailored column grows eastward, fixed-grid column westward
            i = r - (R0 + dr)          # tailored row and fixed-grid row both grow northward (y[0] is south)
            ok = (i >= 0) & (i < ny) & (j >= 0) & (j < nx)
            v = L[i[ok], j[ok]]
            v = v[np.isfinite(v)]
            if dr == 0 and dc == 0:
                n_light = v.size
            res[a, b] = v.mean() if v.size else np.nan
    print(f"B. metadata origin: col {c0:.3f} -> {C0}, row {r0:.3f} -> {R0}; lightning pixels in tile: {n_light}")
    print("   mean radiance at lightning pixels (rows: row shift, cols: col shift):")
    print("        " + " ".join(f"{d:>6d}" for d in range(-max_shift, max_shift + 1)))
    for a, dr in enumerate(range(-max_shift, max_shift + 1)):
        print(f"   {dr:>4d} " + " ".join(f"{v:6.2f}" for v in res[a]))
    a, b = np.unravel_index(np.nanargmin(res), res.shape)
    print(f"   minimum at row shift {a - max_shift}, col shift {b - max_shift}, "
          f"background mean radiance {np.nanmean(L):.2f}")
    print("   aligned if the minimum is at (0, 0) and clearly lower than its neighbours" if n_light >= 200
          else "   too few lightning pixels in this tile to judge: pick a stormier repeat cycle")


def selftest():
    """Synthetic tile: cold spots at known lightning cells must give the minimum at (0, 0)."""
    rng = np.random.default_rng(0)
    L = rng.normal(80, 5, (120, 150))
    C0, R0 = 2000, 3000
    grid = {}
    for _ in range(400):
        i, j = rng.integers(5, 115), rng.integers(5, 145)
        L[i, j] = 10.0
        grid[(C0 - j, R0 + i)] = 1
    check_afa(L, grid, C0 + 0.2, R0 - 0.3)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--ir"); p.add_argument("--afa"); p.add_argument("--raw_dir")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    L, x, y = read_ir(a.ir)
    c0, r0 = metadata_origin(x, y)
    print(f"tailored tile {L.shape}, x step {np.diff(x).mean():.3f} m, y step {np.diff(y).mean():.3f} m "
          f"(FCI 2-km grid: {abs(SX) * H:.3f} m)")
    if a.raw_dir:
        check_raw(L, a.raw_dir, c0, r0)
    if a.afa:
        check_afa(L, read_afa(a.afa), c0, r0)


if __name__ == "__main__":
    main()

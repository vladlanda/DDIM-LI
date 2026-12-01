"""
download_raw_ir105_samples.py -- download a FEW raw FCI Level-1c files (FDHSI, EO:EUM:DAT:0662)
matching IR 10.5 um JPEGs you already have, to recover the brightness-temperature -> grey-level
mapping of the Data Tailor JPEG export (see compare_raw_vs_jpeg.py).

Run from the Meteosat data folder (the one that contains ir_105/), like download_data_api.py:

    export EUMDAC_KEY=...  EUMDAC_SECRET=...      # or: eumdac set-credentials KEY SECRET
    python download_raw_ir105_samples.py                     # 8 default samples
    python download_raw_ir105_samples.py --times 2025-04-08T00:10 2026-03-01T13:00
    python download_raw_ir105_samples.py --chunks all        # whole disc (much larger)

For each sample: raw_ir_105/<start>_<end>/ holds the chosen NetCDF chunks plus manifest.json
(JPEG path, product id, files). Existing files are skipped, so the script can be rerun.

Default samples: 00 and 12 UTC on four dates, before and after the 20 Feb 2026 grid change, so the
comparison covers night and day (hot desert) and both grids.

Chunks: an FDHSI repeat cycle is 40 BODY chunks (latitude bands) + 1 TRAIL. Only BODY chunks
19-33 (about 5 S to 35 N, assuming chunk 1 is the southernmost band) are downloaded by default:
equatorial cold cloud tops and the hot Sahara are both inside. compare_raw_vs_jpeg.py uses whatever
latitudes the downloaded chunks actually cover, so the assumption only affects which area is compared.
"""
import argparse
import glob
import json
import os
import re
import shutil
from datetime import datetime, timedelta

import eumdac

COLLECTION = "EO:EUM:DAT:0662"          # FCI L1c FDHSI, 0 degree (same as download_data_api.py)
STAMP_RE = re.compile(r"(\d{8})T(\d{6})Z_(\d{8})T(\d{6})Z")
DEFAULT_TIMES = [f"{d}T{h}" for d in ("2025-01-15", "2025-07-15", "2026-01-15", "2026-04-15")
                 for h in ("00:00", "12:00")]


def credentials():
    """EUMDAC_KEY/EUMDAC_SECRET, else the eumdac CLI file ~/.eumdac/credentials ("key,secret")."""
    if os.environ.get("EUMDAC_KEY") and os.environ.get("EUMDAC_SECRET"):
        return os.environ["EUMDAC_KEY"], os.environ["EUMDAC_SECRET"]
    path = os.path.expanduser("~/.eumdac/credentials")
    if os.path.isfile(path):
        key, secret = open(path).read().strip().split(",")
        return key, secret
    raise SystemExit("No credentials: set EUMDAC_KEY and EUMDAC_SECRET, or run `eumdac set-credentials`.")


def jpeg_start(path):
    m = STAMP_RE.search(os.path.basename(path))
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") if m else None


def nearest_jpeg(jpeg_root, target, tol=timedelta(minutes=15)):
    """The JPEG whose scan start is closest to target (same-day folder, YYYY_MM_DD)."""
    files = glob.glob(os.path.join(jpeg_root, target.strftime("%Y_%m_%d"), "*.jpg"))
    best = min(files, key=lambda f: abs(jpeg_start(f) - target), default=None)
    if best is None or abs(jpeg_start(best) - target) > tol:
        return None
    return best


def chunk_number(entry):
    m = re.search(r"_(\d{4})\.nc$", entry)
    return int(m.group(1)) if m else None


def wanted(entry, chunks):
    if not entry.endswith(".nc"):
        return False
    if "TRAIL" in entry:                    # small; kept so the reader has the full repeat-cycle metadata
        return True
    return chunks is None or chunk_number(entry) in chunks


def download_entry(product, entry, folder):
    path = os.path.join(folder, os.path.basename(entry))
    if os.path.isfile(path):
        return path
    with product.open(entry=entry) as src, open(path + ".part", "wb") as dst:
        shutil.copyfileobj(src, dst)
    os.replace(path + ".part", path)        # a broken download never looks complete
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--jpeg_root", default="ir_105")
    p.add_argument("--out_root", default="raw_ir_105")
    p.add_argument("--times", nargs="+", default=DEFAULT_TIMES, help="UTC, e.g. 2025-07-15T12:00")
    p.add_argument("--chunks", default="19-33", help="BODY chunk range 'a-b', or 'all'")
    a = p.parse_args()
    chunks = None if a.chunks == "all" else set(range(int(a.chunks.split("-")[0]),
                                                      int(a.chunks.split("-")[1]) + 1))

    collection = eumdac.DataStore(eumdac.AccessToken(credentials())).get_collection(COLLECTION)
    for t in a.times:
        target = datetime.strptime(t, "%Y-%m-%dT%H:%M")
        jpg = nearest_jpeg(a.jpeg_root, target)
        if jpg is None:
            print(f"{t}: no JPEG within 15 min in {a.jpeg_root}/{target:%Y_%m_%d} -- skipped")
            continue
        m = STAMP_RE.search(os.path.basename(jpg))
        stamp = f"{m.group(1)}{m.group(2)}_{m.group(3)}{m.group(4)}"      # as in the product id
        start = jpeg_start(jpg)
        products = [pr for pr in collection.search(dtstart=start - timedelta(minutes=1),
                                                   dtend=start + timedelta(minutes=10))
                    if stamp in str(pr)]
        if not products:
            print(f"{t}: no L1c product with {stamp} in {COLLECTION} -- skipped")
            continue
        product = products[0]
        folder = os.path.join(a.out_root, stamp)
        os.makedirs(folder, exist_ok=True)
        entries = [e for e in product.entries if wanted(e, chunks)]
        print(f"{t}: {product} -> {len(entries)} files")
        files = [download_entry(product, e, folder) for e in entries]
        json.dump({"target": t, "jpeg": os.path.abspath(jpg), "wld": os.path.abspath(jpg[:-4] + ".wld"),
                   "product": str(product), "chunks": a.chunks,
                   "files": [os.path.basename(f) for f in files]},
                  open(os.path.join(folder, "manifest.json"), "w"), indent=1)
        print(f"{t}: done ({sum(os.path.getsize(f) for f in files) / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()

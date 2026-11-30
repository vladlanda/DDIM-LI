"""
Scenario-based case studies for the manuscript.

Pass 1 (observations only, no inference): every test sequence is scored for four
scenarios, using the same event (AFA >= 1) and initiation rule (no lightning within
20 km in the last 30 min of context) as the evaluation:
  initiation   new lightning at +60 min away from any recent lightning
  growth       lightning area at +60 min >= 3x the area at the forecast time
  decay        lightning area at +60 min <= 0.25x the area at the forecast time
  propagation  similar area, lightning centroid displaced >= 40 km in 60 min
Pass 2: for the top --per_scenario candidates of each scenario (at most one per region
and day), the frozen CNN probability and the 50-member diffusion ensemble are computed
for every lead. Everything is saved to one npz with per-case AP/Brier, so the cases shown
in the paper (including an honest miss) are chosen after seeing the forecasts.

  python select_case_studies.py --config configs/evaluate.yaml --output manuscript/case_studies.npz

Event mode (--events CSV): cases anchored on reported events (e.g. lightning casualties in the
media). Each event's pixel is found from the frame's own world file (.wld); MTG-LI lightning
within --event_radius_km of it is counted for every 10-min frame of the reported window; the
forecast time t0 is chosen so that the forecast hour (+10..+60 min) contains the middle of the
reported time window and, among those t0, holds the most lightning near the event (whole day when no
time is reported). Any t0 in the test period is allowed (not only the non-overlapping evaluation
sequences), since every frame is test data. Events with no LI lightning nearby are reported and
skipped.

  python select_case_studies.py --config configs/evaluate.yaml \
      --events manuscript/case_events.csv --output manuscript/case_events.npz
"""
import argparse
import logging
import csv
import glob
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
from scipy.ndimage import center_of_mass, maximum_filter
from sklearn.metrics import average_precision_score

from config import load_yaml
from PIL import Image

from dataset import MultiRegionDataset, denormalize
from evaluate import _li_to_physical, generate_ensemble
from select_example_cases import load_model, load_model_and_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCENARIOS = ["initiation", "growth", "decay", "propagation"]
SAMPLER_DEFAULTS = {"cfg_scale": 1.0, "S_churn": 8.3, "S_noise": 1.003, "num_steps": 20}  # validation-tuned


def scenario_metrics(ctx_ev, tgt_ev, r_px, px_km):
    """ctx_ev (T_in,H,W), tgt_ev (T_out,H,W) boolean event masks -> dict of scores."""
    near = maximum_filter(ctx_ev[-3:].any(0), size=2 * r_px + 1)     # lightning within r in last 30 min
    a0, a60 = int(ctx_ev[-1].sum()), int(tgt_ev[-1].sum())
    init60 = int((tgt_ev[-1] & ~near).sum())
    disp = np.nan
    if a0 and a60:
        c0, c1 = np.array(center_of_mass(ctx_ev[-1])), np.array(center_of_mass(tgt_ev[-1]))
        disp = float(np.hypot(*(c1 - c0)) * px_km)
    return {"a0": a0, "a60": a60, "init60": init60, "disp_km": disp}


def scenario_score(m, s):
    """Score of metrics m for scenario s (higher = clearer example); None if not eligible."""
    a0, a60 = m["a0"], m["a60"]
    if s == "initiation" and m["init60"] >= 30 and m["init60"] >= 0.5 * a60:
        return m["init60"]
    if s == "growth" and a0 >= 30 and a60 >= 3 * a0 and a60 >= 300:
        return a60 / a0
    if s == "decay" and a0 >= 300 and a60 <= 0.25 * a0:
        return a0 - a60
    if s == "propagation" and a0 >= 200 and 0.5 <= a60 / a0 <= 2 and m["disp_km"] >= 40:
        return m["disp_km"]
    return None


def pick(cands, scenario, k):
    """Top-k eligible candidates, at most one per (region, day)."""
    ranked = sorted(((scenario_score(c, scenario), c) for c in cands), key=lambda x: -(x[0] or -1))
    out, seen = [], set()
    for sc, c in ranked:
        if sc is None or len(out) == k:
            break
        key = (c["region"], c["t0"][:10])
        if key not in seen:
            seen.add(key); out.append(c)
    return out


def seq_meta(dataset, idx, T_out):
    """(region name, forecast time t0 as ISO string) of global test index idx."""
    r = int(np.searchsorted(dataset.cumlen, idx, side="right") - 1)
    ds = dataset.datasets[r]
    times = ds.valid_sequences[idx - dataset.cumlen[r]]
    root = getattr(ds, "root", f"region_{r}")
    return os.path.basename(str(root).rstrip("/")), times[len(times) - 1 - T_out].isoformat()


def forecast(model, sample, a, stats, channels, ctx_chs, T_out, device):
    """CNN probability + diffusion ensemble for one sample -> (arrays for the npz, per-case scores)."""
    li_idx, ctx_li, ctx_ir, thr = channels.index("li"), ctx_chs.index("li"), ctx_chs.index("ir"), a.li_event_threshold
    ctx_t = sample["context"].unsqueeze(0).to(device)
    last = sample["last_ctx"].numpy()
    obs_li = _li_to_physical(sample["target"].numpy()[:, li_idx] + last[li_idx][None], stats)
    ens = generate_ensemble(model, ctx_t, torch.ones(1, len(channels), device=device), device,
                            n_members=a.n_members, cfg_scale=a.cfg_scale, S_churn=a.S_churn,
                            S_noise=a.S_noise, num_steps=a.num_steps)
    ens_li = _li_to_physical(ens.cpu().numpy()[0][:, :, li_idx] + last[li_idx][None, None], stats)
    p_ens = (ens_li >= thr).mean(0)
    p_cnn = np.zeros_like(p_ens)
    if model.cnn is not None:
        with torch.no_grad():
            for t in range(T_out):
                lead = torch.full((1,), t, device=device, dtype=torch.long)
                p_cnn[t] = torch.sigmoid(model.cnn(ctx_t, lead).float()).reshape(p_cnn.shape[1:]).cpu().numpy()
    ctx = sample["context"].numpy()
    ir = denormalize(ctx[:, ctx_ir], stats, "ir") if "ir" in stats else ctx[:, ctx_ir]
    ev = obs_li >= thr
    ap = lambda p, t: float(average_precision_score(ev[t].ravel(), p[t].ravel())) if ev[t].any() else np.nan
    scores = {**{f"ap_ens_{10 * (t + 1)}": ap(p_ens, t) for t in range(T_out)},
              **{f"ap_cnn_{10 * (t + 1)}": ap(p_cnn, t) for t in range(T_out)},
              "brier_ens_60": float(((p_ens[-1] - ev[-1]) ** 2).mean()),
              "brier_cnn_60": float(((p_cnn[-1] - ev[-1]) ** 2).mean())}
    f16 = lambda x: np.asarray(x, dtype=np.float16)
    arrays = {"ir": f16(ir[[-7, -4, -1]]),                                        # t0-60, t0-30, t0
              "li_t0": f16(_li_to_physical(ctx[-1, ctx_li], stats)),
              "obs": f16(obs_li), "p_ens": f16(p_ens), "p_cnn": f16(p_cnn), "members": f16(ens_li[:2])}
    return arrays, scores


def read_wld(path):
    keys = ["x_size", "rot_y", "rot_x", "y_size", "x_luc", "y_luc"]
    with open(path) as f:
        return dict(zip(keys, (float(v) for v in f.read().split())))


def wld_for(ir_path):
    """World file of a crop: same {id}_{start}_{end} stem as its *_ir.png."""
    stem = os.path.basename(str(ir_path)).rsplit("_", 1)[0]
    g = glob.glob(os.path.join(os.path.dirname(str(ir_path)), stem + "*.wld"))
    if not g:
        raise FileNotFoundError(f"no world file for {ir_path}")
    return g[0]


def lonlat_to_px(w, lon, lat):
    """(col, row) of lon/lat in a crop; x_luc/y_luc are the CENTRE of the upper-left pixel."""
    return (lon - w["x_luc"]) / w["x_size"], (lat - w["y_luc"]) / w["y_size"]


def parse_utc(date, hhmm):
    return datetime.strptime(f"{date} {hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)


def t0_window(start, end, timed, dt, T_out):
    """Allowed forecast times: forecast hour contains the middle of a reported window (timed),
    or lies inside the reported day (untimed)."""
    if timed:
        mid = start + (end - start) / 2
        return mid - timedelta(minutes=dt * T_out), mid - timedelta(minutes=dt)
    return start - timedelta(minutes=dt), end - timedelta(minutes=dt * T_out)


def run_events(a, device):
    model, ckpt_args, stats, channels = load_model(a, device)
    T_in, T_out, dt = ckpt_args["T_in"], ckpt_args["T_out"], ckpt_args["dt_min"]
    ctx_channels = ckpt_args.get("ctx_channels", None)
    ctx_chs = ctx_channels or channels
    ds = MultiRegionDataset(a.test_roots, channel_list=channels, T_in=T_in, T_out=T_out,
                            img_size=tuple(a.img_size), stats=stats, augment=False,
                            binary_li_ctx=ckpt_args.get("binary_li_ctx", False), ctx_channels=ctx_channels)
    naive = lambda t: t.replace(tzinfo=None)
    for root, rds in zip(a.test_roots, ds.datasets):      # what the test roots actually contain
        logger.info(f"{root}: {len(rds.sorted_times)} frames, "
                    f"{rds.sorted_times[0]:%Y-%m-%d} .. {rds.sorted_times[-1]:%Y-%m-%d}")
    out, rows = {}, []
    for ev in csv.DictReader(open(a.events)):
        lat, lon = float(ev["lat"]), float(ev["lon"])
        radius = float(ev.get("radius_km") or a.event_radius_km)       # larger where the place is uncertain
        start, end = parse_utc(ev["date"], ev["start_utc"] or "00:00"), parse_utc(ev["date"], ev["end_utc"] or "23:50")
        hit, why = None, []
        for r, rds in enumerate(ds.datasets):             # region whose crop contains the event
            region = os.path.basename(str(a.test_roots[r]).rstrip("/"))
            times = [t for t in rds.sorted_times
                     if naive(start) - timedelta(hours=1) <= naive(t) <= naive(end) + timedelta(hours=1)]
            if not times:
                why.append(f"{region}: no frames in the window")
                continue
            w = read_wld(wld_for(rds.index[times[0]]["ir"]))
            col, row = lonlat_to_px(w, lon, lat)
            if 0 <= col < a.img_size[1] and 0 <= row < a.img_size[0]:
                hit = (r, rds, times)
                break
            why.append(f"{region}: pixel ({col:.0f}, {row:.0f}) outside the crop "
                       f"(UL {w['x_luc']:.2f}E {w['y_luc']:.2f}N)")
        if hit is None:
            logger.warning(f"{ev['name']} ({lat}, {lon}, {ev['date']}) skipped -- " + "; ".join(why))
            continue
        r, rds, times = hit
        # lightning near the event in each frame (per-frame world file: grid-agnostic)
        yy, xx = np.mgrid[:a.img_size[0], :a.img_size[1]]
        near = {}
        for t in times:
            w = read_wld(wld_for(rds.index[t]["ir"]))
            col, row = lonlat_to_px(w, lon, lat)
            disk = np.hypot(xx - col, yy - row) * a.pixel_size_km <= radius
            li = np.asarray(Image.open(rds.index[t]["li"]).convert("L"))
            near[naive(t)] = int(((li >= 1) & disk).sum())           # AFA >= 1 = event
        # forecast times t0 with a full sequence; score = lightning near the event in (t0, t0+60]
        t0_seq = {naive(seq[T_in - 1]): k for k, seq in enumerate(rds.valid_sequences)}
        # reported time known: the forecast hour (t0+10 .. t0+60) must contain the middle of the
        # reported window; unknown time (whole day): any t0 whose forecast hour lies in the day
        lo, hi = t0_window(naive(start), naive(end), bool(ev["start_utc"] or ev["end_utc"]), dt, T_out)
        cands = []
        for t0, k in t0_seq.items():
            if not lo <= t0 <= hi:
                continue
            seq = rds.valid_sequences[k]                     # actual (jittered) frame times
            score = sum(near.get(naive(seq[T_in + j]), 0) for j in range(T_out))
            cands.append((score, t0, k))
        if not cands or max(cands)[0] == 0:
            logger.warning(f"{ev['name']}: no MTG-LI lightning within {radius:.0f} km in the "
                           f"reported window -- skipped (time/place uncertain, or a detection miss)")
            continue
        score, t0, k = max(cands)
        arrays, scores = forecast(model, rds[k], a, stats, channels, ctx_chs, T_out, device)
        w = read_wld(wld_for(rds.index[rds.valid_sequences[k][T_in - 1]]["ir"]))
        col, row = lonlat_to_px(w, lon, lat)
        name = f"event_{ev['name']}"
        region = os.path.basename(str(rds.root).rstrip("/"))
        rows.append({"name": name, "scenario": ev["name"], "region": region, "t0": t0.isoformat(),
                     "event_lat": lat, "event_lon": lon, "event_col": float(col), "event_row": float(row),
                     "lightning_near_px": score, "lightning_near_t0": near.get(t0, 0),
                     **{f"event_{k_}": v for k_, v in ev.items()}, **scores,
                     "a0": int((arrays["li_t0"].astype(float) >= a.li_event_threshold).sum()),
                     "a60": int((arrays["obs"][-1].astype(float) >= a.li_event_threshold).sum()),
                     "init60": -1, "disp_km": np.nan})
        out.update({f"{name}_{k_}": v for k_, v in arrays.items()})
        logger.info(f"{name}: {region} t0={t0:%Y-%m-%d %H:%M} UTC, lightning near event {score} px; "
                    f"AP(+60) ensemble {scores['ap_ens_60']:.3f}  CNN {scores['ap_cnn_60']:.3f}")
    out["meta"] = np.array(rows, dtype=object)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    np.savez_compressed(a.output, **out)
    logger.info(f"Saved {len(rows)} event cases -> {a.output}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--test_roots", nargs="+", default=None)
    p.add_argument("--output", default="manuscript/case_studies.npz")
    p.add_argument("--img_size", nargs=2, type=int, default=[256, 256])
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--per_scenario", type=int, default=3)
    p.add_argument("--n_members", type=int, default=None)
    p.add_argument("--cfg_scale", type=float, default=None)
    p.add_argument("--S_churn", type=float, default=None)
    p.add_argument("--S_noise", type=float, default=None)
    p.add_argument("--num_steps", type=int, default=None)
    p.add_argument("--li_event_threshold", type=float, default=0.5 / 255.0)
    p.add_argument("--pixel_size_km", type=float, default=None)
    p.add_argument("--init_radius_km", type=float, default=20.0)
    p.add_argument("--events", default=None, help="CSV of reported events -> event mode (see docstring)")
    p.add_argument("--event_radius_km", type=float, default=25.0)
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    if a.config:
        for k, v in load_yaml(a.config).items():
            if hasattr(a, k) and getattr(a, k) is None:
                setattr(a, k, v)
    for k, v in {**SAMPLER_DEFAULTS, "n_members": 50, "pixel_size_km": 3.14}.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if not a.test_roots or not a.checkpoint:
        p.error("--checkpoint and --test_roots are required (CLI or --config)")
    return a


def main():
    a = parse_args()
    device = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    if a.events:
        return run_events(a, device)
    model, loader, stats, channels, ctx_channels, T_out = load_model_and_data(a, device)
    ds = loader.dataset
    li_idx = channels.index("li")
    ctx_chs = ctx_channels or channels
    ctx_li = ctx_chs.index("li")
    thr, r_px = a.li_event_threshold, int(round(a.init_radius_km / a.pixel_size_km))
    logger.info(f"Sampler: cfg_scale={a.cfg_scale} S_churn={a.S_churn} steps={a.num_steps} members={a.n_members}")

    # ---- Pass 1: score every test sequence from observations ----
    cands, idx = [], 0
    for batch in loader:
        ctx, tgt, last = batch["context"].numpy(), batch["target"].numpy(), batch["last_ctx"].numpy()
        for b in range(ctx.shape[0]):
            ctx_ev = _li_to_physical(ctx[b, :, ctx_li], stats) >= thr
            tgt_ev = _li_to_physical(tgt[b, :, li_idx] + last[b, li_idx][None], stats) >= thr
            region, t0 = seq_meta(ds, idx, T_out)
            cands.append({"idx": idx, "region": region, "t0": t0,
                          **scenario_metrics(ctx_ev, tgt_ev, r_px, a.pixel_size_km)})
            idx += 1
        if idx % 400 < ctx.shape[0]:
            logger.info(f"  scanned {idx} sequences")
    chosen = {s: pick(cands, s, a.per_scenario) for s in SCENARIOS}
    for s, cs in chosen.items():
        logger.info(f"{s}: " + (", ".join(f"idx{c['idx']} {c['region']} {c['t0']}" for c in cs) or "none eligible"))

    # ---- Pass 2: CNN probability + diffusion ensemble for the chosen sequences ----
    out, rows = {}, []
    for s_, cs in chosen.items():
        for rank, c in enumerate(cs):
            arrays, scores = forecast(model, ds[c["idx"]], a, stats, channels, ctx_chs, T_out, device)
            name = f"{s_}_{rank}"
            rows.append({"name": name, "scenario": s_, **c, **scores})
            out.update({f"{name}_{k}": v for k, v in arrays.items()})
            logger.info(f"{name}: AP(+60) ensemble {scores['ap_ens_60']:.3f}  CNN {scores['ap_cnn_60']:.3f}")
    out["meta"] = np.array(rows, dtype=object)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    np.savez_compressed(a.output, **out)
    logger.info(f"Saved {len(rows)} cases -> {a.output}")


if __name__ == "__main__":
    main()

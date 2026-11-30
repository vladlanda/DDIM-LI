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

  python select_case_studies.py --config configs/evaluate.yaml \
      --test_roots /home/vladlanda/Workplace/LI-DATASETS/split_v2/test/central_africa_{1,2,3,4} \
      --output manuscript/case_studies.npz
"""
import argparse
import logging
import os

import numpy as np
import torch
from scipy.ndimage import center_of_mass, maximum_filter
from sklearn.metrics import average_precision_score

from config import load_yaml
from dataset import denormalize
from evaluate import _li_to_physical, generate_ensemble
from select_example_cases import load_model_and_data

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
    model, loader, stats, channels, ctx_channels, T_out = load_model_and_data(a, device)
    ds = loader.dataset
    li_idx = channels.index("li")
    ctx_chs = ctx_channels or channels
    ctx_li, ctx_ir = ctx_chs.index("li"), ctx_chs.index("ir")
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
    for s, cs in chosen.items():
        for rank, c in enumerate(cs):
            name = f"{s}_{rank}"
            sample = ds[c["idx"]]
            ctx_t = sample["context"].unsqueeze(0).to(device)
            last = sample["last_ctx"].numpy()
            tgt_abs = sample["target"].numpy() + last[None]
            ens = generate_ensemble(model, ctx_t, torch.ones(1, len(channels), device=device), device,
                                    n_members=a.n_members, cfg_scale=a.cfg_scale, S_churn=a.S_churn,
                                    S_noise=a.S_noise, num_steps=a.num_steps)
            ens_li = _li_to_physical(ens.cpu().numpy()[0][:, :, li_idx] + last[li_idx][None, None], stats)
            obs_li = _li_to_physical(tgt_abs[:, li_idx], stats)
            p_ens = (ens_li >= thr).mean(0)
            p_cnn = np.zeros_like(p_ens)
            if model.cnn is not None:
                with torch.no_grad():
                    for t in range(T_out):
                        lead = torch.full((1,), t, device=device, dtype=torch.long)
                        p_cnn[t] = torch.sigmoid(model.cnn(ctx_t, lead).float()).reshape(p_cnn.shape[1:]).cpu().numpy()
            ir = sample["context"].numpy()[:, ctx_ir]
            ir = denormalize(ir, stats, "ir") if "ir" in stats else ir
            ev = obs_li >= thr
            ap = lambda p, t: float(average_precision_score(ev[t].ravel(), p[t].ravel())) if ev[t].any() else np.nan
            row = {"name": name, "scenario": s, **c,
                   **{f"ap_ens_{10 * (t + 1)}": ap(p_ens, t) for t in range(T_out)},
                   **{f"ap_cnn_{10 * (t + 1)}": ap(p_cnn, t) for t in range(T_out)},
                   "brier_ens_60": float(((p_ens[-1] - ev[-1]) ** 2).mean()),
                   "brier_cnn_60": float(((p_cnn[-1] - ev[-1]) ** 2).mean())}
            rows.append(row)
            logger.info(f"{name}: AP(+60) ensemble {row['ap_ens_60']:.3f}  CNN {row['ap_cnn_60']:.3f}")
            f16 = lambda x: np.asarray(x, dtype=np.float16)
            out.update({f"{name}_ir": f16(ir[[-7, -4, -1]]),                     # t0-60, t0-30, t0
                        f"{name}_li_t0": f16(_li_to_physical(sample["context"].numpy()[-1, ctx_li], stats)),
                        f"{name}_obs": f16(obs_li), f"{name}_p_ens": f16(p_ens), f"{name}_p_cnn": f16(p_cnn),
                        f"{name}_members": f16(ens_li[:2])})
    out["meta"] = np.array(rows, dtype=object)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    np.savez_compressed(a.output, **out)
    logger.info(f"Saved {len(rows)} cases -> {a.output}")


if __name__ == "__main__":
    main()

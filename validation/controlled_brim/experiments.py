"""Monte-Carlo validation of the deformation descriptor on synthetic RGB-D data.

Run:  python3 experiments.py [--trials 400] [--out results]
Produces results/results.json and CSV tables; figures are made by plots.py.
"""
import argparse
import json
import os
from dataclasses import replace, asdict

import numpy as np

from simulator import Config, Truth, RANGES, sample_truth, simulate
from descriptor import deformation_descriptor, ring_moment_descriptor

COMPS = ("alpha", "beta", "theta", "kappa")
SCALE = {k: RANGES[k] / np.sqrt(3) for k in COMPS}   # std of the truth distribution


def run_sheet(cfg, n, seed, truth_fn=None, rigid="kabsch"):
    rng = np.random.default_rng(seed)
    est, tru, etot_est, etot_true = [], [], [], []
    for _ in range(n):
        t = truth_fn(rng) if truth_fn else sample_truth(rng)
        x_ref, x, w, p_l, p_r, xr_true, x_true = simulate(cfg, t, rng)
        d = deformation_descriptor(x_ref, x, w, p_l, p_r, rigid=rigid)
        # truth on the same visible points, without noise
        d_true = deformation_descriptor(xr_true, x_true, (w > 0).astype(float), p_l, p_r)
        est.append([d[k] for k in COMPS])
        tru.append([getattr(t, k) for k in COMPS])
        etot_est.append(d["e_tot"])
        etot_true.append(d_true["e_tot"])
    return dict(est=np.array(est), true=np.array(tru),
                etot_est=np.array(etot_est), etot_true=np.array(etot_true))


def run_ring(cfg, n, seed):
    """Hat brim: the same descriptor as the sheet (alpha = G11, ovalization from
    the singular values of I + G_sym), and the second-moment ellipse baseline."""
    rng = np.random.default_rng(seed)
    est, base, tru = [], [], []
    for _ in range(n):
        t = sample_truth(rng, "ring")
        x_ref, x, w, p_l, p_r, _, _ = simulate(cfg, t, rng)
        d = deformation_descriptor(x_ref, x, w, p_l, p_r)
        b = ring_moment_descriptor(x_ref, x, w, p_l, p_r)
        est.append([d["alpha"], d["ovalization"]])
        base.append([b["alpha_h"], np.nan])
        tru.append([t.alpha_h, t.ovalization()])
    return dict(est=np.array(est), base=np.array(base), true=np.array(tru))


def summarize(r):
    err = r["est"] - r["true"]
    out = {}
    for i, k in enumerate(COMPS):
        rmse = float(np.sqrt(np.mean(err[:, i] ** 2)))
        out[k] = dict(rmse=rmse, nrmse=rmse / SCALE[k],
                      bias=float(err[:, i].mean()),
                      r=float(np.corrcoef(r["est"][:, i], r["true"][:, i])[0, 1])
                      if r["true"][:, i].std() > 0 else float("nan"))
    e = r["etot_est"] - r["etot_true"]
    out["e_tot"] = dict(rmse_mm=float(1e3 * np.sqrt(np.mean(e ** 2))),
                        bias_mm=float(1e3 * e.mean()),
                        r=float(np.corrcoef(r["etot_est"], r["etot_true"])[0, 1]))
    return out


def summarize_ring(r):
    def stats(e, t):
        err = e - t
        return dict(rmse=float(np.sqrt(np.mean(err ** 2))), bias=float(err.mean()),
                    r=float(np.corrcoef(e, t)[0, 1]))
    out = dict(alpha=stats(r["est"][:, 0], r["true"][:, 0]),
               ovalization=stats(r["est"][:, 1], r["true"][:, 1]),
               alpha_moment_baseline=stats(r["base"][:, 0], r["true"][:, 0]))
    sd = 0.20 / np.sqrt(12)                      # std of U(-0.15, 0.05)
    for k in ("alpha", "alpha_moment_baseline"):
        out[k]["nrmse"] = out[k]["rmse"] / sd
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    n = args.trials
    os.makedirs(args.out, exist_ok=True)
    base = Config()
    res = {"config_default": asdict(base), "trials": n}

    # 1. default condition: raw samples kept for the scatter plot
    main_run = run_sheet(base, n, seed=1)
    res["default"] = summarize(main_run)
    np.savez(os.path.join(args.out, "default_samples.npz"), **main_run)
    ring_run = run_ring(replace(base, shape="ring"), n, seed=2)
    res["ring_default"] = summarize_ring(ring_run)
    np.savez(os.path.join(args.out, "ring_samples.npz"), **ring_run)

    # 2. noise-free floor (model error of the linearized descriptor)
    res["noise_free"] = summarize(run_sheet(replace(base, noise_free=True, occlusion=0.0), n, seed=3))

    # 3. one-factor sweeps around the default
    sweeps = {
        "depth_noise": [0.0, 0.001, 0.002, 0.004, 0.006, 0.008],
        "pixel_noise": [0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
        "occlusion": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        "n_points": [25, 50, 75, 100, 150, 200, 300],
    }
    res["sweeps"] = {}
    for key, values in sweeps.items():
        res["sweeps"][key] = []
        for v in values:
            s = summarize(run_sheet(replace(base, **{key: v}), n, seed=10))
            res["sweeps"][key].append(dict(value=v, **s))
        print("sweep", key, "done")

    # 4. crosstalk: excite one component at a time at the edge of its range
    res["crosstalk"] = {}
    for label, cfg in (("noise_free", replace(base, noise_free=True, occlusion=0.0)), ("default", base)):
        mat = np.zeros((4, 4))
        for j, kj in enumerate(COMPS):
            fn = lambda rng, kj=kj: Truth(**{kj: RANGES[kj]})
            r = run_sheet(cfg, n // 2, seed=20 + j, truth_fn=fn)
            for i, ki in enumerate(COMPS):
                mat[i, j] = r["est"][:, i].mean() / RANGES[ki]
        res["crosstalk"][label] = mat.tolist()

    # 5. detection limit: zero deformation, spread of the estimates
    res["detection"] = []
    for dn in (0.001, 0.002, 0.004):
        r = run_sheet(replace(base, depth_noise=dn), n, seed=30, truth_fn=lambda rng: Truth())
        res["detection"].append(dict(depth_noise=dn,
                                     **{k: float(2 * r["est"][:, i].std()) for i, k in enumerate(COMPS)},
                                     e_tot_mm=float(1e3 * r["etot_est"].mean())))

    # 6. ablations
    res["ablations"] = {
        "full": res["default"],
        "translation_only": summarize(run_sheet(base, n, seed=1, rigid="translation")),
        "no_depth": summarize(run_sheet(replace(base, use_depth=False), n, seed=1)),
        "no_visibility_weights": summarize(run_sheet(replace(base, use_weights=False), n, seed=1)),
    }

    # 7. robustness to object tilt and to the rigid motion between tau_0 and tau
    res["tilt"] = [dict(tilt_deg=t, **summarize(run_sheet(replace(base, tilt_deg=t), n, seed=40)))
                   for t in (0.0, 8.0, 15.0, 25.0)]
    res["motion"] = []
    for yaw in (0.0, 15.0, 30.0, 45.0):
        cfg = replace(base, motion_yaw_deg=yaw)
        res["motion"].append(dict(yaw_deg=yaw,
                                  full=summarize(run_sheet(cfg, n, seed=50)),
                                  translation_only=summarize(run_sheet(cfg, n, seed=50, rigid="translation"))))

    # 8. hat brim under occlusion
    res["ring_occlusion"] = [dict(occlusion=o, **summarize_ring(run_ring(replace(base, shape="ring", occlusion=o), n, seed=60)))
                             for o in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)]

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("saved", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()

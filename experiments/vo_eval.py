"""VO offline evaluation (team member C)

Runs stereonav/vo.py on the recorded dataset and compares with GT (GT is used only for the initial pose and scoring).
Results in outputs/vo/; finished stride × seed pairs are reused.

    python -m experiments.vo_eval --seeds 0-9 --strides 2,4,5,6,8,10
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.vo_dataset import (DEFAULT_DATASET, ROOT, config_from_meta, depth_file, load_depth,
                                    load_rgb, load_sequence, parse_seeds)
from stereonav.config import Config
from stereonav.vo import PlanarStereoVO, wrap_angle

CONFIGS = {
    "baseline": dict(ratio=0.75, threshold_m=0.04, min_inliers=12, min_inlier_ratio=0.35),
    # Robot speed limit (v_max 0.45 m/s, w_max 1.5 rad/s in config.py): reject impossible jumps
    "motion": dict(ratio=0.75, threshold_m=0.04, min_inliers=12, min_inlier_ratio=0.35,
                   max_speed_mps=0.50, max_yaw_rate_deg_s=90.0),
}


def gt_of(row):
    return np.array([float(row["gt_x"]), float(row["gt_y"]), float(row["gt_yaw_rad"])])


def evaluate_seed(dataset, seed, stride, stereo_mode, params):
    folder, meta, rows = load_sequence(dataset, seed)
    missing = [r["frame"] for r in rows if not depth_file(folder, stereo_mode, r["frame"]).exists()]
    if missing:
        raise FileNotFoundError(f"seed {seed}: depth_{stereo_mode} missing {len(missing)} frames "
                                f"→ python -m experiments.vo_dataset --seeds {seed} --stereo-mode {stereo_mode}")
    cfg = config_from_meta(meta)
    sel = rows[::stride]
    if sel[-1] is not rows[-1]:
        sel.append(rows[-1])
    # Travelled distance is measured along the full GT log, not the subsampled frames
    xy = np.array([gt_of(r)[:2] for r in rows])
    dist = dict(zip((int(r["frame"]) for r in rows),
                    np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]))

    first = sel[0]
    vo = PlanarStereoVO(cfg, gt_of(first), base_z=float(first["gt_z"]), **params)
    out, best_turn, ref_gt = [], None, None
    t0 = perf_counter()
    for r in sel:
        f = int(r["frame"])
        depth, valid = load_depth(folder, stereo_mode, f)
        (x, y, yaw), q = vo.update(load_rgb(folder, r["left"]), depth, valid, float(r["sim_time_s"]))
        g = gt_of(r)
        turn = abs(np.degrees(wrap_angle(g[2] - ref_gt[2]))) if ref_gt is not None else 0.0
        if q["ok"] and vo.last_match is not None and (best_turn is None or turn > best_turn[0]):
            best_turn = (turn, f, vo.last_match)              # GT only picks which example to draw
        if q["ok"] or q["status"] in ("initialized", "reinitialized"):
            ref_gt = g
        out.append(dict(frame=f, time_s=float(r["sim_time_s"]), distance_m=dist[f],
                        gt_x=g[0], gt_y=g[1], gt_yaw_rad=g[2], vo_x=x, vo_y=y, vo_yaw_rad=yaw,
                        xy_error_m=float(np.hypot(x - g[0], y - g[1])),
                        yaw_error_deg=abs(np.degrees(wrap_angle(yaw - g[2]))), **q))
    elapsed = perf_counter() - t0
    df = pd.DataFrame(out)
    d = df.iloc[1:]
    stats = dict(seed=seed, stride=stride, interval_s=float(meta["frame_dt_s"]) * stride, frames=len(df),
                 distance_m=df.distance_m.iloc[-1], tracking_rate=d.ok.mean(),
                 rmse_position_m=float(np.sqrt(np.mean(d.xy_error_m ** 2))),
                 final_position_error_m=df.xy_error_m.iloc[-1],
                 final_error_pct_of_distance=100 * df.xy_error_m.iloc[-1] / max(df.distance_m.iloc[-1], 1e-6),
                 max_position_error_m=df.xy_error_m.max(),
                 mean_yaw_error_deg=d.yaw_error_deg.mean(), final_yaw_error_deg=df.yaw_error_deg.iloc[-1],
                 reinitializations=int((df.status == "reinitialized").sum()),
                 ms_per_frame=1000 * elapsed / len(df))
    for s in ("few_matches", "few_depth_pairs", "ransac_failed", "low_inlier_ratio", "implausible_motion"):
        stats[f"n_{s}"] = int((df.status == s).sum())
    return df, stats, best_turn


def is_stale(result_csv, dataset, seed, stereo_mode):
    """True if the recording or depth cache is newer than the saved result (re-recorded / --refresh-depth)"""
    folder = Path(dataset) / f"seed_{seed:03d}"
    sources = [folder / "poses.csv", folder / f"depth_{stereo_mode}" / "info.json"]
    return any(p.exists() and p.stat().st_mtime > result_csv.stat().st_mtime for p in sources)


# ---------- Figures ----------
def plot_seed(df, seed, path):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].plot(df.gt_x, df.gt_y, label="GT"); ax[0, 0].plot(df.vo_x, df.vo_y, label="VO")
    ax[0, 0].set(xlabel="x [m]", ylabel="y [m]", xlim=(-0.2, 5.2), ylim=(-0.2, 5.2)); ax[0, 0].set_aspect("equal")
    ax[0, 0].legend()
    ax[0, 1].plot(df.distance_m, df.xy_error_m); ax[0, 1].set(xlabel="GT distance travelled [m]", ylabel="position error [m]")
    ax[1, 0].plot(df.distance_m, df.yaw_error_deg); ax[1, 0].set(xlabel="GT distance travelled [m]", ylabel="yaw error [deg]")
    for k, lab in [("matches", "SIFT matches"), ("usable_3d", "with depth in both"), ("inliers", "RANSAC inliers")]:
        ax[1, 1].plot(df.frame, df[k], label=lab)
    ax[1, 1].set(xlabel="frame", ylabel="count"); ax[1, 1].legend()
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.suptitle(f"seed {seed}: offline planar VO"); fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)


def save_match_image(sample, path, max_lines=40):
    """Reference | current side by side. Green = RANSAC inlier, red = outlier"""
    turn, frame, m = sample
    a, b = m["ref_gray"], m["cur_gray"]
    W = a.shape[1]
    img = cv2.cvtColor(np.hstack([a, b]), cv2.COLOR_GRAY2BGR)
    ids = np.linspace(0, len(m["inliers"]) - 1, min(max_lines, len(m["inliers"])), dtype=int)
    for i in ids:
        color = (0, 200, 0) if m["inliers"][i] else (0, 0, 255)
        p = tuple(np.int32(m["ref_uv"][i])); c = tuple(np.int32(m["cur_uv"][i] + [W, 0]))
        cv2.line(img, p, c, color, 1, cv2.LINE_AA)
        cv2.circle(img, p, 3, color, 1); cv2.circle(img, c, 3, color, 1)
    cv2.putText(img, f"frame {frame} | GT turn {turn:.1f} deg | inliers {int(m['inliers'].sum())}/{len(m['inliers'])}",
                (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


def plot_strides(summary, path):
    g = summary.groupby("interval_s").agg(rmse=("rmse_position_m", "mean"), rmse_std=("rmse_position_m", "std"),
                                      final_pct=("final_error_pct_of_distance", "mean"),
                                      yaw=("mean_yaw_error_deg", "mean"), track=("tracking_rate", "mean"))
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    ax[0].errorbar(g.index, g.rmse, yerr=g.rmse_std.fillna(0), marker="o", capsize=4); ax[0].set_ylabel("position RMSE [m]")
    ax[1].plot(g.index, g.final_pct, marker="o"); ax[1].set_ylabel("final error / distance [%]")
    ax[2].plot(g.index, g.yaw, marker="o"); ax[2].set_ylabel("mean yaw error [deg]")
    ax[3].plot(g.index, g.track, marker="o"); ax[3].set_ylabel("tracking rate")
    for a in ax:
        a.axvline(Config.perceive_dt, color="gray", ls="--", lw=1)   # driving loop interval
        a.set(xlabel="frame interval [s]", xticks=g.index); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return g


def main():
    ap = argparse.ArgumentParser(description="SIFT + RANSAC SE(2) visual odometry offline evaluation")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--strides", default="auto",
                    help="e.g. 5 or 2,5,10. auto = perceive_dt / recording interval (5 for 20 fps data)")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--stereo-mode", choices=["single", "pyramid"], default="pyramid", help="which depth cache to use")
    ap.add_argument("--config", choices=list(CONFIGS), default="baseline")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a VO parameter, e.g. --set threshold_m=0.03")
    ap.add_argument("--tag", default="", help="suffix for the output folder (use with --set)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "vo")
    ap.add_argument("--rerun", action="store_true", help="ignore earlier results in the output folder and recompute")
    a = ap.parse_args()

    params = dict(CONFIGS[a.config])
    for item in a.set:
        k, _, v = item.partition("=")
        params[k] = json.loads(v)
    name = f"{a.stereo_mode}_{a.config}" + (f"_{a.tag}" if a.tag else "")
    out = a.out_dir / name
    out.mkdir(parents=True, exist_ok=True)

    # Reuse earlier results only when the settings are identical
    setting = dict(params=params, dataset=str(a.dataset.resolve()), stereo_mode=a.stereo_mode)
    setting_path, summary_path = out / "params.json", out / "summary.csv"
    if setting_path.exists() and not a.rerun:
        saved = json.loads(setting_path.read_text(encoding="utf-8"))
        legacy = "stereo_mode" not in saved and saved.get("params") == params   # file written by the earlier version
        if saved != setting and not legacy:
            raise SystemExit(f"{out} holds results from different settings → use --tag <name> or --rerun")
    setting_path.write_text(json.dumps(setting, indent=2), encoding="utf-8")
    previous = {}
    if summary_path.exists() and not a.rerun:
        previous = {(int(r["stride"]), int(r["seed"])): r for r in pd.read_csv(summary_path).to_dict("records")}

    seeds = parse_seeds(a.seeds)
    if a.strides == "auto":
        frame_dt = float(load_sequence(a.dataset, seeds[0])[1]["frame_dt_s"])
        strides = [max(1, round(Config.perceive_dt / frame_dt))]
    else:
        strides = parse_seeds(a.strides)
    rows = dict(previous)                                     # keep earlier results for other strides/seeds too
    for stride in strides:
        sdir = out / f"stride_{stride}"
        sdir.mkdir(exist_ok=True)
        for seed in seeds:
            csv_path = sdir / f"seed_{seed:03d}_vo.csv"
            if (stride, seed) in previous and csv_path.exists() and not is_stale(csv_path, a.dataset, seed, a.stereo_mode):
                print(f"stride {stride} | seed {seed} | reused", flush=True)
                continue
            df, st, sample = evaluate_seed(a.dataset, seed, stride, a.stereo_mode, params)
            df.to_csv(csv_path, index=False)
            plot_seed(df, seed, sdir / f"seed_{seed:03d}_vo.png")
            if sample is not None:
                save_match_image(sample, sdir / f"seed_{seed:03d}_match.png")
            rows[(stride, seed)] = st
            print(f"stride {stride} ({st['interval_s']:.2f} s) | seed {seed} | {st['distance_m']:.1f} m | RMSE {st['rmse_position_m']:.3f} m | "
                  f"final {st['final_position_error_m']:.3f} m ({st['final_error_pct_of_distance']:.1f}%) | "
                  f"yaw {st['mean_yaw_error_deg']:.2f}° | tracking {st['tracking_rate']:.0%}", flush=True)
            pd.DataFrame([rows[k] for k in sorted(rows)]).to_csv(summary_path, index=False)   # save as we go

    summary = pd.DataFrame([rows[k] for k in sorted(rows)])
    summary.to_csv(summary_path, index=False)
    cols = ["rmse_position_m", "final_position_error_m", "final_error_pct_of_distance",
            "mean_yaw_error_deg", "tracking_rate", "reinitializations", "ms_per_frame"]
    print("\nMean by stride\n" + summary.groupby("stride")[cols].mean().round(3).to_string())
    if summary.stride.nunique() > 1:
        plot_strides(summary, out / "stride_comparison.png")
    print(f"\nResults: {out}")


if __name__ == "__main__":
    main()

"""Depth filter ablation: what does each filter in stereo.py buy us? (team member A, 12/1)

[Question]
stereo.py throws away pixels whose match looks unreliable, then smooths the result. Each check costs pixels (holes in
the map), so each one should earn its place by removing wrong depths (fake obstacles in the map). This script turns the
checks off one at a time and measures both sides.

[Variants] (pyramid mode, the default; set through Config values, stereo.py / config.py are not modified)
- all filters (current)  default settings
- no score threshold     ncc_min = −1     keep matches however weak the NCC score
- no left-right check    lr_tol = 10⁶     do not re-check the match from the right image
- no texture check       tex_min = −1     keep pixels without horizontal texture (aperture problem)
- no median filter       finish() without cv2.medianBlur (subclass, this script only)
- no gap filling         coarse_fill = 0  (not a filter: it gives failed coarse pixels a second chance)
                         if the default is already 0, this row tests the opposite (coarse_fill = 7)
- no filters at all      the four filters above off together
The "best match at the edge of the search range" check in depth_pyramid has no setting and is kept in all variants.

[Per-frame metrics] (pixels between z_min and max_range = what the map uses)
- wall coverage    share of wall pixels with a depth                       higher = fewer holes in the walls
- wrong depths     share of wall depths more than 10% off the ground truth lower = more trustworthy
- fake obstacle points per frame (all pixels, floor included): back-projected like mapping.py; a point is fake if it
  falls in the obstacle height band (8–45 cm) but its true point does not, or lands more than 10 cm (2 map cells)
  away from its true point
Conditions: textured walls (passive), plain walls (passive), plain walls + projector (bandpass)

[Driving] (textured walls, default: seeds 1 2) run_navigation.run() with each variant → reached, collisions, map IoU

[Outputs]
depth_filter_ablation.png / .csv            per-frame metrics per variant × condition
depth_filter_ablation_drive.csv             driving results per variant × seed

Run: python -m experiments.depth_filter_ablation --seeds 1 2 3 --views 60 --drive-seeds 1 2
"""
import argparse
import csv
import os
from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

import run_navigation
from experiments.depth_vs_distance import random_views
from stereonav import depth_source
from stereonav.config import Config
from stereonav.maze import cell_center, farthest_cell, make_maze, wall_segments
from stereonav.stereo import StereoMatcher
from stereonav.world import SimWorld

OFF_ALL = dict(ncc_min=-1.0, lr_tol=1e6, tex_min=-1.0, no_median=True)
VARIANTS = [  # (short name, plain-language label for the plot, settings)
    ("all", "All filters (current)", {}),
    ("no_score", "No score threshold\n(keeps weak matches)", dict(ncc_min=-1.0)),
    ("no_lr", "No left-right check\n(no re-check from the right image)", dict(lr_tol=1e6)),
    ("no_texture", "No texture check\n(keeps blank / horizontal-edge areas)", dict(tex_min=-1.0)),
    ("no_median", "No median filter\n(no smoothing of lone outliers)", dict(no_median=True)),
    # gap filling is tested against the default: off if the default fills, on (the old default 7) if it does not
    ("no_fill", "No gap filling\n(no 2nd chance for failed pixels)", dict(coarse_fill=0)) if Config.coarse_fill else
    ("fill", "With gap filling\n(coarse_fill = 7, old default)", dict(coarse_fill=7)),
    ("none", "No filters at all", OFF_ALL),
]
CONDITIONS = [  # (label, wall style, projector pattern or None)
    ("Textured wall, cameras only", "noise", None),
    ("Plain wall, cameras only", "plain", None),
    ("Plain wall + projector", "plain", "bandpass"),
]
COLORS = ["#257de0", "#f47230", "#00b894"]                 # categorical slots 1, 2, 3
SEED_COLORS = ["#6aabf1", "#1757ac"]                         # blue ramp steps 300 / 600 (driving on textured walls)
GRID_COLOR, TEXT2 = "#e6e6e6", "#666666"
WRONG = 0.10                                                 # relative error counted as a wrong depth
FAKE_DIST = 0.10                                             # [m] = 2 map cells
OBST_BAND = (0.08, 0.45)                                     # obstacle height band in mapping.py
SAMPLE = 2000                                                # relative errors kept per frame for the median


class NoMedianMatcher(StereoMatcher):
    """Same as StereoMatcher but finish() skips the median filter"""
    def finish(self, disp, valid):
        cfg = self.cfg
        disp = np.where(valid, disp, 0).astype(np.float32)
        valid = valid & (disp > 1.0)
        depth = np.where(valid, cfg.focal * cfg.baseline / np.maximum(disp, 1e-3), 0.0)
        return depth, valid


def variant_cfg(base, settings):
    s = dict(settings)
    no_median = s.pop("no_median", False)
    return replace(base, **s), (NoMedianMatcher if no_median else StereoMatcher)


def back_project(depth, mask, cam, cfg):
    """Same formula as OccupancyMap.depth_to_points, for a given pixel mask (keeps pixel order)"""
    origin, fwd, left, up = cam
    v, u = np.nonzero(mask)
    z = depth[v, u]
    x_right = (u - cfg.cx) * z / cfg.focal
    y_down = (v - cfg.cy) * z / cfg.focal
    return origin + np.outer(z, fwd) - np.outer(x_right, left) - np.outer(y_down, up)


def frame_metrics(est, valid, gt, cam, wall, cfg):
    """coverage / wrong on wall pixels; fake points on every pixel the map would receive (floor included)"""
    in_range = (gt > cfg.z_min) & (gt < cfg.max_range)
    surf = wall & in_range
    m = valid & surf
    rel = np.abs(est[m] - gt[m]) / gt[m]
    pm = valid & in_range & (est < cfg.max_range)             # points the map would receive
    pe, pg = back_project(est, pm, cam, cfg), back_project(gt, pm, cam, cfg)
    in_band = lambda q: (q[:, 2] > OBST_BAND[0]) & (q[:, 2] < OBST_BAND[1])
    moved = np.linalg.norm(pe[:, :2] - pg[:, :2], axis=1) > FAKE_DIST
    fake = in_band(pe) & (~in_band(pg) | moved)
    return dict(surf=int(surf.sum()), valid=int(m.sum()), wrong=int((rel > WRONG).sum()), fake=int(fake.sum()),
                rel=rel)


def collect(cfg, seeds, n_views):
    matchers = []
    for name, _, s in VARIANTS:
        vc, cls = variant_cfg(cfg, s)
        matchers.append((name, vc, cls(vc)))
    acc = {(c[0], v[0]): dict(surf=0, valid=0, wrong=0, fake=0, frames=0, rel=[]) for c in CONDITIONS for v in VARIANTS}
    rng_s = np.random.default_rng(0)
    for seed in seeds:
        cfg.seed = seed
        maze = make_maze(cfg.maze_w, cfg.maze_h, seed)
        world = SimWorld(cfg, wall_segments(maze, cfg.maze_w, cfg.maze_h, cfg.cell),
                         cell_center((0, 0), cfg.cell), cell_center(farthest_cell(maze, (0, 0)), cfg.cell))
        z0 = world.robot_pose()[0][2]
        for xy, yaw in random_views(cfg, n_views, np.random.default_rng(seed)):
            p.resetBasePositionAndOrientation(world.husky, [xy[0], xy[1], z0], p.getQuaternionFromEuler([0, 0, yaw]))
            for label, style, pat in CONDITIONS:
                world.set_wall_style(style)
                cfg.projector = pat is not None
                if pat:
                    world.projector.set_pattern(pat)
                L, R, gt, cam, seg = world.render_stereo()
                wall = np.isin(seg, world.wall_ids)
                for name, vc, matcher in matchers:
                    est, valid = matcher.compute_depth(L, R)
                    fm = frame_metrics(est, valid, gt, cam, wall, vc)
                    a = acc[(label, name)]
                    for k in ("surf", "valid", "wrong", "fake"):
                        a[k] += fm[k]
                    a["frames"] += 1
                    r = fm["rel"]
                    a["rel"].append(r if len(r) <= SAMPLE else rng_s.choice(r, SAMPLE, replace=False))
        print("seed %d done" % seed)
    cfg.projector = False
    out = {}
    for key, a in acc.items():
        rel = np.concatenate(a["rel"]) if a["rel"] else np.array([])
        out[key] = dict(coverage=a["valid"] / max(a["surf"], 1), wrong=a["wrong"] / max(a["valid"], 1),
                        err_med=float(np.median(rel)) if len(rel) else float("nan"),
                        fake_per_frame=a["fake"] / max(a["frames"], 1))
    return out


def drive(seeds):
    """Drive with each variant (textured walls). run_navigation builds its own StereoMatcher (via depth_source), so
    the no-median variant swaps the class used there for the duration of the run"""
    rows = []
    for name, _, s in VARIANTS:
        for seed in seeds:
            vc, cls = variant_cfg(Config(seed=seed), s)
            depth_source.StereoMatcher = cls
            try:
                m = run_navigation.run(vc, record=False, verbose=False)
            finally:
                depth_source.StereoMatcher = StereoMatcher
            rows.append(dict(variant=name, seed=seed, reached=m["reached"], sim_time_s=m["sim_time_s"],
                             collisions=m["collisions"], no_path=m["no_path"], map_iou_raw=m["map_iou_raw"],
                             map_iou_refined=m["map_iou_refined"], depth_rel_err_median=m["depth_rel_err_median"],
                             wall_valid_ratio=m["wall_valid_ratio"]))
            print("drive %-10s seed %d | reached %s | %.1fs | collisions %d | no-path %d | IoU %.3f"
                  % (name, seed, m["reached"], m["sim_time_s"], m["collisions"], m["no_path"], m["map_iou_raw"]))
    return rows


def plot(res, drive_rows, path):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False})
    """Kept deliberately light on text: short titles, no per-bar numbers (they are in the CSV / console table)"""
    has_drive = bool(drive_rows)
    names = [v[1].split("\n")[0] for v in VARIANTS]          # first line of each label only
    fig = plt.figure(figsize=(14, 9.5 if has_drive else 5.5))
    gs = fig.add_gridspec(2 if has_drive else 1, 3, height_ratios=[1.3, 1] if has_drive else [1])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    y = np.arange(len(VARIANTS))
    h = 0.26
    panels = [("coverage", 100, "① Wall with a depth [%]", "higher = fewer holes"),
              ("wrong", 100, "② Wrong depths [%]", "lower = better  (> 10% off)"),
              ("fake_per_frame", 1, "③ Fake obstacle points / frame", "lower = better  (→ fake walls)")]
    for ax, (key, scale, title, note) in zip(axes, panels):
        for j, ((label, _, _), col) in enumerate(zip(CONDITIONS, COLORS)):
            ax.barh(y + (j - 1) * h, [scale * res[(label, v[0])][key] for v in VARIANTS], height=h - 0.04,
                    color=col, label=label)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=18)
        ax.text(0, 1.01, note, transform=ax.transAxes, fontsize=8.5, color=TEXT2, va="bottom")
        ax.set_yticks(y, names if ax is axes[0] else [""] * len(VARIANTS), fontsize=9.5)
        ax.invert_yaxis()
        ax.axhspan(-0.5, 0.5, color="#f3f3f3", zorder=0)        # the current pipeline
        ax.grid(True, axis="x", color=GRID_COLOR, lw=0.8); ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10)

    if has_drive:
        ax = fig.add_subplot(gs[1, :])
        seeds = sorted({r["seed"] for r in drive_rows})
        x = np.arange(len(VARIANTS))
        w = 0.8 / len(seeds)
        for i, (seed, col) in enumerate(zip(seeds, SEED_COLORS)):
            rows = {r["variant"]: r for r in drive_rows if r["seed"] == seed}
            xs = x + (i - (len(seeds) - 1) / 2) * w
            ax.bar(xs, [rows[v[0]]["map_iou_raw"] for v in VARIANTS], width=w - 0.04, color=col,
                   label="maze %d" % seed)
            for xx, v in zip(xs, VARIANTS):
                r = rows[v[0]]
                ax.text(xx, r["map_iou_raw"] + 0.015, "✓" if r["reached"] else "✗", ha="center", va="bottom",
                        fontsize=14, fontweight="bold", color="#008a17" if r["reached"] else "#dc3c3d")
        ax.set_xticks(x, names, fontsize=9.5)
        ax.set(ylim=(0, 0.75), ylabel="map accuracy (IoU)")
        ax.axvspan(-0.5, 0.5, color="#f3f3f3", zorder=0)
        ax.grid(True, axis="y", color=GRID_COLOR, lw=0.8); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        ax.set_title("④ Real driving (textured walls)", loc="left", fontsize=11, fontweight="bold", pad=18)
        ax.text(0, 1.01, "✓ reached the goal   ✗ failed", transform=ax.transAxes, fontsize=8.5, color=TEXT2,
                va="bottom")
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3, w_pad=2)
    fig.savefig(path, dpi=150)


def load_results(out_dir):
    """Read the CSVs written by main() so the figure can be redrawn without rerunning (--plot-only)"""
    res = {}
    with open(os.path.join(out_dir, "depth_filter_ablation.csv"), newline="") as f:
        for r in csv.DictReader(f):
            res[(r["condition"], r["variant"])] = dict(coverage=float(r["coverage"]), wrong=float(r["wrong_gt10pct"]),
                                                       err_med=float(r["rel_err_median"]),
                                                       fake_per_frame=float(r["fake_points_per_frame"]))
    drive_rows = []
    path = os.path.join(out_dir, "depth_filter_ablation_drive.csv")
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                drive_rows.append(dict(r, seed=int(r["seed"]), reached=r["reached"] == "True",
                                       map_iou_raw=float(r["map_iou_raw"])))
    return res, drive_rows


def main(seeds, n_views, drive_seeds, out_dir):
    cfg = Config()
    os.makedirs(out_dir, exist_ok=True)
    res = collect(cfg, seeds, n_views)
    print("\n%d views × %d mazes, pixels up to %.1f m" % (n_views, len(seeds), cfg.max_range))
    print("%-30s %-12s %9s %9s %9s %12s" % ("condition", "variant", "coverage", "err med", "wrong", "fake/frame"))
    with open(os.path.join(out_dir, "depth_filter_ablation.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "variant", "coverage", "rel_err_median", "wrong_gt10pct",
                                       "fake_points_per_frame"])
        for label, *_ in CONDITIONS:
            for name, *_ in VARIANTS:
                r = res[(label, name)]
                print("%-30s %-12s %8.1f%% %8.2f%% %8.2f%% %12.1f" % (label, name, 100 * r["coverage"],
                      100 * r["err_med"], 100 * r["wrong"], r["fake_per_frame"]))
                w.writerow([label, name, r["coverage"], r["err_med"], r["wrong"], r["fake_per_frame"]])
            print()
    drive_rows = drive(drive_seeds) if drive_seeds else []
    if drive_rows:
        with open(os.path.join(out_dir, "depth_filter_ablation_drive.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(drive_rows[0])); w.writeheader(); w.writerows(drive_rows)
    plot(res, drive_rows, os.path.join(out_dir, "depth_filter_ablation.png"))
    print("saved:", os.path.join(out_dir, "depth_filter_ablation.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--views", type=int, default=60, help="random viewpoints per maze")
    ap.add_argument("--drive-seeds", type=int, nargs="*", default=[1, 2], help="mazes to drive (empty = skip)")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved CSVs")
    a = ap.parse_args()
    if a.plot_only:
        plot(*load_results(a.out_dir), os.path.join(a.out_dir, "depth_filter_ablation.png"))
    else:
        main(a.seeds, a.views, a.drive_seeds, a.out_dir)

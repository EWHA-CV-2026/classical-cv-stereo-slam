"""Depth error vs distance, compared with the stereo error theory (team member A, 11/30)

[Theory]
Stereo depth is z = f·B / d. A disparity error Δd turns into a depth error
    Δz ≈ |dz/dd| · Δd = (f·B / d²) · Δd = z² / (f·B) · Δd
so, if the matcher's disparity error Δd does not depend on distance,
    - the disparity error stays flat over z
    - the absolute depth error grows with z²      (relative error Δz / z grows with z)
This script checks both on wall pixels and fits the exponent of Δz ∝ z^k (theory: k = 2).

[Data]
Random viewpoints (random position within each cell, random heading) in several mazes.
Only wall pixels (selected via segmentation) with a valid depth are used; ground-truth depth is for evaluation only.
Conditions: textured walls + passive stereo, plain walls + projected pattern (bandpass),
            textured walls + projected pattern (bandpass)
Camera: --camera default (baseline 15 cm) or d435i (baseline 50 mm, FOV 87° × 58°, team member A, 12/3).
        The virtual D435i spec (stereonav/depth_source.py: error std 2% at 2 m, growing with z²) is drawn as a
        grey reference line in ① and ②. Its median absolute error is 0.674 σ (Gaussian noise).

[Outputs]
depth_vs_distance[_cam-d435i].png   4 panels read as one story: ① matching error [px] vs z (flat), ② depth error
                                    [cm] vs z with the z² theory, ③ matching error vs wall angle, ④ valid ratio vs z
depth_vs_distance[_cam-d435i].csv   per condition × distance bin

Run: python -m experiments.depth_vs_distance --seeds 1 2 3 --views 60
     python -m experiments.depth_vs_distance --seeds 1 2 3 --views 60 --camera d435i     # experiment 1
"""
import argparse
import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

from stereonav.config import CAMERA_PRESETS, Config
from stereonav.maze import cell_center, farthest_cell, make_maze, wall_segments
from stereonav.stereo import StereoMatcher
from stereonav.world import SimWorld

CONDITIONS = [  # (label, wall style, projector pattern or None)
    ("textured wall, passive", "noise", None),
    ("plain wall, projector (bandpass)", "plain", "bandpass"),
    ("textured wall, projector (bandpass)", "noise", "bandpass"),
]
COLORS = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1, 2, 3
THEORY_COLOR, GRID_COLOR, TEXT2 = "#6b6b6b", "#e6e6e6", "#5c5c5c"
SPEC_COLOR = "#8a8a8a"                              # virtual D435i reference line
GAUSS_MED = 0.6745                                  # median |x| of a unit Gaussian


def random_views(cfg, n, rng):
    for _ in range(n):
        i, j = rng.integers(cfg.maze_w), rng.integers(cfg.maze_h)
        xy = cell_center((i, j), cfg.cell) + rng.uniform(-0.25, 0.25, 2) * cfg.cell
        yield xy, rng.uniform(0, 2 * np.pi)


def wall_angle(gt, cfg):
    """Angle between the wall and the image plane [deg]: 0 = wall faces the camera head-on, 90 = seen edge-on.
    Surface normal from the ground-truth 3D points (back-projection), evaluation only"""
    H, W = gt.shape
    u = np.arange(W, dtype=np.float32)[None, :] - cfg.cx
    v = np.arange(H, dtype=np.float32)[:, None] - cfg.cy
    P = [u * gt / cfg.focal, v * gt / cfg.focal, gt]
    Pu = np.stack([cv2.Sobel(c.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) for c in P], -1)
    Pv = np.stack([cv2.Sobel(c.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) for c in P], -1)
    n = np.cross(Pu, Pv)
    return np.degrees(np.arccos(np.clip(np.abs(n[..., 2]) / (np.linalg.norm(n, axis=-1) + 1e-12), 0, 1)))


def collect(cfg, seeds, n_views, z_max):
    """Returns {label: (gt, est, slant, wall_gt_all, angle)} — valid wall pixels (+ their slant and angle) and all
    wall pixels in range.
    slant = |∂d/∂u| of the ground-truth disparity [px/px]: 0 for a wall facing the camera, large for a wall seen obliquely
    angle = wall angle to the image plane [deg] (same idea in intuitive units, used for the plot)"""
    data = {c[0]: ([], [], [], [], []) for c in CONDITIONS}
    matcher = StereoMatcher(cfg)
    for seed in seeds:
        cfg.seed = seed
        maze = make_maze(cfg.maze_w, cfg.maze_h, seed)
        world = SimWorld(cfg, wall_segments(maze, cfg.maze_w, cfg.maze_h, cfg.cell),
                         cell_center((0, 0), cfg.cell), cell_center(farthest_cell(maze, (0, 0)), cfg.cell))
        z0 = world.robot_pose()[0][2]
        rng = np.random.default_rng(seed)
        for xy, yaw in random_views(cfg, n_views, rng):
            p.resetBasePositionAndOrientation(world.husky, [xy[0], xy[1], z0], p.getQuaternionFromEuler([0, 0, yaw]))
            for label, style, pat in CONDITIONS:
                world.set_wall_style(style)
                cfg.projector = pat is not None
                if pat:
                    world.projector.set_pattern(pat)
                L, R, gt, cam, seg = world.render_stereo()
                est, valid = matcher.compute_depth(L, R)
                wall = np.isin(seg, world.wall_ids) & (gt > cfg.z_min) & (gt < z_max)
                m = wall & valid
                d_gt = (cfg.focal * cfg.baseline / gt).astype(np.float32)
                slant = np.abs(cv2.Sobel(d_gt, cv2.CV_32F, 1, 0, ksize=3)) / 8      # Sobel x → px of disparity per px
                ang = wall_angle(gt, cfg)
                for lst, v in zip(data[label], (gt[m], est[m], slant[m], gt[wall], ang[m])):
                    lst.append(v)
        print("seed %d done" % seed)
    cfg.projector = False
    return {k: tuple(np.concatenate(a) for a in v) for k, v in data.items()}


MIN_PIXELS = 1000          # bins with fewer valid pixels are not reported
FRONTAL = 0.05             # slant below this [px/px] = wall roughly facing the camera


def bin_stats(gt, est, slant, gt_all, edges, fB):
    rows = []
    d_err_all = np.abs(fB / est - fB / gt)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (gt >= lo) & (gt < hi)
        n_all = int(((gt_all >= lo) & (gt_all < hi)).sum())
        if m.sum() < MIN_PIXELS:
            rows.append(dict(z=(lo + hi) / 2, n=int(m.sum()), valid=m.sum() / max(n_all, 1)))
            continue
        abs_err = np.abs(est[m] - gt[m])
        mf = m & (slant < FRONTAL)
        rows.append(dict(z=(lo + hi) / 2, n=int(m.sum()), valid=m.sum() / max(n_all, 1),
                         abs_err_med=float(np.median(abs_err)),
                         rel_err_med=float(np.median(abs_err / gt[m])),
                         disp_err_med=float(np.median(d_err_all[m])),
                         disp_err_p90=float(np.percentile(d_err_all[m], 90)),
                         gross=float((abs_err / gt[m] > 0.1).mean()),
                         slant_med=float(np.median(slant[m])),
                         frontal_frac=float(mf.sum() / m.sum()),
                         disp_err_frontal=float(np.median(d_err_all[mf])) if mf.sum() >= MIN_PIXELS else None,
                         abs_err_frontal=float(np.median(np.abs(est[mf] - gt[mf]))) if mf.sum() >= MIN_PIXELS else None))
    return rows


def slant_table(d_err, slant):
    """Disparity error grouped by surface slant — tests the fronto-parallel assumption of block matching"""
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 10]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (slant >= lo) & (slant < hi)
        if m.sum() >= MIN_PIXELS:
            out.append((lo, hi, int(m.sum()), float(np.median(d_err[m]))))
    return out


ANGLE_EDGES = [0, 15, 30, 45, 60, 75, 90]


def angle_table(d_err, angle):
    """Disparity error grouped by wall angle [deg] (intuitive version of slant_table)"""
    out = []
    for lo, hi in zip(ANGLE_EDGES[:-1], ANGLE_EDGES[1:]):
        m = (angle >= lo) & (angle < hi + (hi == 90))
        if m.sum() >= MIN_PIXELS:
            out.append((lo, hi, int(m.sum()), float(np.median(d_err[m]))))
    return out


def main(seeds, n_views, z_max, bin_w, out_dir, camera="default"):
    cfg = Config.from_camera(camera)
    suffix = "" if camera == "default" else "_cam-%s" % camera
    fB = cfg.focal * cfg.baseline
    edges = np.arange(cfg.z_min, z_max + 1e-9, bin_w)
    data = collect(cfg, seeds, n_views, z_max)
    os.makedirs(out_dir, exist_ok=True)

    results = {}
    print("\ncamera %s | f·B = %.2f px·m, z_min = %.2f m, %d views × %d mazes"
          % (camera, fB, cfg.z_min, n_views, len(seeds)))
    for label, (gt, est, slant, gt_all, angle) in data.items():
        rows = bin_stats(gt, est, slant, gt_all, edges, fB)
        ok = [r for r in rows if "abs_err_med" in r]
        d_err = np.abs(fB / est - fB / gt)
        sigma_d = float(np.median(d_err[slant < FRONTAL]))                 # disparity error on frontal walls [px]
        fit = lambda key: np.polyfit(np.log([r["z"] for r in ok if r[key] is not None]),
                                     np.log([r[key] for r in ok if r[key] is not None]), 1)[0]   # Δz ∝ z^k
        k_all, k = fit("abs_err_med"), fit("abs_err_frontal")
        results[label] = dict(rows=rows, sigma_d=sigma_d, k=k, k_all=k_all, slant=slant_table(d_err, slant),
                              angle=angle_table(d_err, angle))
        print("\n[%s]  frontal-wall disparity error (median) = %.3f px" % (label, sigma_d))
        print("  fitted exponent of |Δz| ∝ z^k (theory 2): frontal walls k = %.2f, all walls k = %.2f" % (k, k_all))
        print("  theory column = z²/(f·B) · %.3f px" % sigma_d)
        print("%6s %8s %7s %12s %11s %9s %10s %7s %7s %9s %10s" % (
            "z[m]", "pixels", "valid", "|Δz| med[mm]", "theory[mm]", "rel.err", "|Δd| med", "gross",
            "slant", "frontal", "|Δd| front"))
        for r in rows:
            if "abs_err_med" not in r:
                print("%6.2f %8d %6.0f%%   (too few pixels)" % (r["z"], r["n"], 100 * r["valid"])); continue
            df = r["disp_err_frontal"]
            print("%6.2f %8d %6.0f%% %12.1f %11.1f %8.2f%% %8.3fpx %6.1f%% %7.3f %8.0f%% %10s"
                  % (r["z"], r["n"], 100 * r["valid"], 1000 * r["abs_err_med"], 1000 * r["z"] ** 2 / fB * sigma_d,
                     100 * r["rel_err_med"], r["disp_err_med"], 100 * r["gross"], r["slant_med"],
                     100 * r["frontal_frac"], "%.3fpx" % df if df is not None else "-"))
        print("  disparity error by surface slant |∂d/∂u|:")
        for lo, hi, n, e in results[label]["slant"]:
            print("    %.2f ~ %-5.2f  %8d px   |Δd| med %.3f px" % (lo, hi, n, e))
        print("  disparity error by wall angle (0° = facing the camera):")
        for lo, hi, n, e in results[label]["angle"]:
            print("    %2d ~ %2d°  %8d px   |Δd| med %.3f px" % (lo, hi, n, e))

    csv_path = os.path.join(out_dir, "depth_vs_distance%s.csv" % suffix)
    png_path = os.path.join(out_dir, "depth_vs_distance%s.png" % suffix)
    with open(csv_path, "w", newline="") as f:
        keys = ["z", "n", "valid", "abs_err_med", "rel_err_med", "disp_err_med", "disp_err_p90", "gross",
                "slant_med", "frontal_frac", "disp_err_frontal", "abs_err_frontal"]
        w = csv.writer(f); w.writerow(["condition"] + keys + ["theory_abs_err"])
        for label, res in results.items():
            for r in res["rows"]:
                w.writerow([label] + [r.get(k, "") for k in keys] + [r["z"] ** 2 / fB * res["sigma_d"]])

    plot(results, fB, z_max, cfg, png_path)
    print("\nsaved:", png_path, csv_path)


def plot(results, fB, z_max, cfg, path):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False})
    """Four panels that read as one story:
    ① the matcher misses by about the same number of pixels at every distance,
    ② but one pixel costs z²/(f·B) of depth, so the depth error grows ≈ z²,
    ③ walls seen at an angle are matched worse,
    ④ how much of the wall gets a depth at all."""
    names = {CONDITIONS[0][0]: "Textured wall, cameras only (passive)",
             CONDITIONS[1][0]: "Plain wall + pattern projector (active)",
             CONDITIONS[2][0]: "Textured wall + pattern projector (active)"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.2))
    (a, b), (c, d) = axes
    z_data = max(r["z"] for res in results.values() for r in res["rows"] if "abs_err_med" in r)
    zz = np.linspace(cfg.z_min, z_data, 200)

    def header(ax, title, how):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=34)
        ax.text(0, 1.02, how, transform=ax.transAxes, fontsize=8.5, color=TEXT2, va="bottom")

    for (label, res), col in zip(results.items(), COLORS):
        name = names[label]
        ok = [r for r in res["rows"] if "abs_err_med" in r]
        okf = [r for r in ok if r["abs_err_frontal"] is not None]
        # ① pixel error vs distance (walls facing the camera): theory = flat line
        a.plot([r["z"] for r in okf], [r["disp_err_frontal"] for r in okf], "-o", color=col, lw=2, ms=4,
               label=name)
        a.axhline(res["sigma_d"], color=col, lw=1, ls="--")       # typical value is printed and saved in the CSV
        # ② depth error [cm] vs distance with the z² theory
        b.plot([r["z"] for r in okf], [100 * r["abs_err_frontal"] for r in okf], "-o", color=col, lw=2, ms=4,
               label=name)
        b.plot(zz, 100 * zz ** 2 / fB * res["sigma_d"], "--", color=col, lw=1)
        # ③ pixel error vs wall angle
        st = res["angle"]
        c.plot([(lo + hi) / 2 for lo, hi, *_ in st], [e for *_, e in st], "-o", color=col, lw=2, ms=5, label=name)
        # ④ valid ratio
        d.plot([r["z"] for r in ok], [100 * r["valid"] for r in ok], "-o", color=col, lw=2, ms=4, label=name)

    # Virtual D435i (spec model in stereonav/depth_source.py): σ(z) = rel_2m · z² / 2 m, median |error| = 0.674 σ.
    # In matching-error units of *this* camera that is a constant: Δd = Δz · f·B / z²
    spec_med = GAUSS_MED * cfg.d435i_rel_err_2m / 2.0                  # median |Δz| / z² [1/m]
    spec_lbl = "Virtual D435i (spec: %.0f %% at 2 m)" % (100 * cfg.d435i_rel_err_2m)
    a.axhline(spec_med * fB, color=SPEC_COLOR, lw=1.5, ls=":", label=spec_lbl)
    zs = np.linspace(cfg.d435i_min_z, min(cfg.d435i_max_z, z_data), 200)
    b.plot(zs, 100 * spec_med * zs ** 2, ":", color=SPEC_COLOR, lw=1.5, label=spec_lbl)

    header(a, "① Matching error stays about the same at any distance",
           "How many pixels the left↔right match is off (walls facing the camera).\n"
           "Dashed = each condition's typical error (theory: constant). Lower = sharper matching.")
    a.set(xlabel="distance to wall [m]", ylabel="matching error [px]", ylim=(0, None))

    header(b, "② …but far away, each pixel costs more depth",
           "Depth error in cm (walls facing the camera).\n"
           "Dashed = theory z²/(f·B)·Δd, so error grows ≈ distance².")
    b.set(xlabel="distance to wall [m]", ylabel="depth error [cm]", ylim=(0, None))
    cost = "\n".join(" %.1f m away → %4.1f cm" % (z, 100 * z ** 2 / fB) for z in (0.5, 1.0, 2.0, 3.0))
    b.text(0.03, 0.96, "1 px of matching error =\n" + cost, transform=b.transAxes, fontsize=8.5,
           family="monospace", color=TEXT2, va="top",
           bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#d0d0d0"))

    header(c, "③ Walls seen at an angle are harder to match",
           "Matching error by wall angle.\n"
           "0° = wall faces the camera head-on, 90° = seen almost edge-on.")
    c.set(xlabel="wall angle to the camera [°]", ylabel="matching error [px]", ylim=(0, None), xlim=(0, 90),
          xticks=ANGLE_EDGES)

    header(d, "④ How much of the wall gets a depth at all",
           "Share of wall pixels whose depth passed all checks.\n"
           "Higher = fewer holes in the map.")
    d.set(xlabel="distance to wall [m]", ylabel="wall pixels with a depth [%]", ylim=(0, 100))

    for ax in (a, b, d):                             # the map only uses depths up to max_range
        ax.axvspan(cfg.max_range, ax.get_xlim()[1], color="#f3f3f3", zorder=0)
        top = ax is not d                            # ①② have free space at the top, ④ at the bottom
        ax.text(cfg.max_range + 0.05, 0.97 if top else 0.02, "not used for the map (> %.0f m)" % cfg.max_range,
                transform=ax.get_xaxis_transform(), fontsize=8, color=TEXT2, va="top" if top else "bottom")
    for ax in (a, b, c, d):
        ax.grid(True, color=GRID_COLOR, lw=0.8); ax.set_axisbelow(True)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.text(0.99, 0.005, "camera: baseline %.0f mm, f·B = %.1f px·m" % (1000 * cfg.baseline, fB),
             ha="right", va="bottom", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93), h_pad=3, w_pad=3)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--views", type=int, default=60, help="random viewpoints per maze")
    ap.add_argument("--z-max", type=float, default=4.0, help="farthest distance to evaluate [m]")
    ap.add_argument("--bin", type=float, default=0.2, help="distance bin width [m]")
    ap.add_argument("--camera", choices=tuple(CAMERA_PRESETS), default="default",
                    help="camera preset: default / d435i (baseline 50 mm, FOV 87x58)")
    ap.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()
    main(a.seeds, a.views, a.z_max, a.bin, a.out_dir, a.camera)

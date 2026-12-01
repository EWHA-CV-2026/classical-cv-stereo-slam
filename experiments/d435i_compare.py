"""Our simulated stereo camera vs the Intel RealSense D435i (team member A, 12/1)

[Question]
Is our simulated depth camera realistic? Compare its geometry and measured accuracy with the D435i spec sheet.

[D435i numbers used] (public spec sheets)
  https://www.intel.com/content/www/us/en/products/sku/190004/intel-realsense-depth-camera-d435i/specifications.html
  https://www.bhphotovideo.com/c/product/1495418-REG/intel_82635d435idk5p_realsense_depth_camera_d435i.html
  https://framos.com/products/3d/3d-modules/depth-module-d430-20744/  (D430 module: 50 mm baseline)
- stereo baseline 50 mm (D430 depth module inside the D435/D435i)
- depth field of view 87° × 58° (H × V), depth resolution up to 1280 × 720 (848 × 480 is a common lower mode)
- minimum depth ≈ 0.28 m at 1280 × 720, operating range ≈ 0.3 – 3 m
- depth accuracy ≤ 2 % at 2 m
- active stereo with an infrared (invisible) pattern projector + a separate RGB camera

[Derived] focal length in pixels f = (W / 2) / tan(HFOV / 2). The "depth per pixel" factor of a stereo camera is
f·B: one pixel of matching error costs Δz = z² / (f·B) of depth, so cameras with the same f·B are equally precise for
the same pixel error. The spec "2 % at 2 m" corresponds to a matching error Δd = 0.02 · f·B / 2 px.

[Ours] focal length / baseline / max_disp from config.py; measured matching error and depth error from
outputs/depth_vs_distance.csv (run experiments/depth_vs_distance.py first).

[Outputs] d435i_compare.png (error vs distance + spec table), d435i_compare.csv

Run: python -m experiments.d435i_compare
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stereonav.config import Config

D435I = dict(baseline=0.050, hfov=87.0, vfov=58.0, res=[(1280, 720), (848, 480)], min_z=0.28, range=(0.3, 3.0),
             acc_z=2.0, acc_rel=0.02, max_disp=126)   # max_disp: assumed; consistent with min-Z ≈ 0.28 m at 1280×720
COLORS = ["#257de0", "#f47230"]
SPEC_COLOR, GRID_COLOR, TEXT2 = "#191919", "#e6e6e6", "#666666"


def focal(w, hfov):
    return (w / 2) / np.tan(np.radians(hfov) / 2)


def read_measured(path):
    """{condition: [(z, abs_err_frontal [m], disp_err_frontal [px]), ...]} and the frontal Δd per condition"""
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["abs_err_frontal"]:
                rows.setdefault(r["condition"], []).append(
                    (float(r["z"]), float(r["abs_err_frontal"]), float(r["disp_err_frontal"])))
    return rows


def main(csv_path, out_dir):
    cfg = Config()
    ours_hfov = 2 * np.degrees(np.arctan(np.tan(np.radians(cfg.cam_fov) / 2) * cfg.cam_w / cfg.cam_h))
    fB_ours = cfg.focal * cfg.baseline
    cams = [("Ours (simulation)", cfg.cam_w, cfg.cam_h, cfg.focal, cfg.baseline, ours_hfov, cfg.cam_fov,
             cfg.z_min, cfg.max_disp)]
    for w, h in D435I["res"]:
        f = focal(w, D435I["hfov"])
        cams.append(("D435i %d×%d" % (w, h), w, h, f, D435I["baseline"], D435I["hfov"], D435I["vfov"],
                     f * D435I["baseline"] / D435I["max_disp"], D435I["max_disp"]))

    print("%-22s %10s %8s %9s %10s %9s %9s %12s" % ("camera", "resolution", "f [px]", "baseline", "f·B [px·m]",
                                                   "HFOV", "min z", "1 px @ 2 m"))
    table = []
    for name, w, h, f, B, hf, vf, zmin, D in cams:
        fB = f * B
        table.append(dict(camera=name, resolution="%d×%d" % (w, h), focal_px=f, baseline_m=B, fB=fB, hfov=hf,
                          vfov=vf, min_z_m=zmin, cm_per_px_at_2m=100 * 4 / fB))
        print("%-22s %10s %8.1f %8.0fmm %10.1f %8.1f° %8.2fm %10.1fcm"
              % (name, "%d×%d" % (w, h), f, 1000 * B, fB, hf, zmin, 100 * 4 / fB))
    for t in table[1:]:
        t["spec_disp_err_px"] = D435I["acc_rel"] * t["fB"] / D435I["acc_z"]
        print("  %s: spec 2%% at 2 m  ↔  matching error %.2f px" % (t["camera"], t["spec_disp_err_px"]))

    meas = read_measured(csv_path)
    acc = {}
    for label, rows in meas.items():
        near = [r for r in rows if abs(r[0] - D435I["acc_z"]) <= 0.11]
        acc[label] = (np.mean([r[1] for r in near]) / D435I["acc_z"], np.median([r[2] for r in rows]))
        print("  ours, %-35s depth error at 2 m = %.2f %%  (matching error %.2f px)"
              % (label, 100 * acc[label][0], acc[label][1]))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "d435i_compare.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[1])); w.writeheader(); w.writerows(table)
    plot(cfg, table, meas, acc, os.path.join(out_dir, "d435i_compare.png"))
    print("saved:", os.path.join(out_dir, "d435i_compare.png"))


def plot(cfg, table, meas, acc, path):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0])
    zz = np.linspace(0.2, 3.0, 200)
    # D435i spec: ≤ 2 % at 2 m, extended over distance with the stereo z² law
    spec = D435I["acc_rel"] * D435I["acc_z"] * (zz / D435I["acc_z"]) ** 2
    ax.plot(zz, 100 * spec, "--", color=SPEC_COLOR, lw=1.3, label="D435i spec: ≤ 2 % at 2 m (extended with z²)")
    ax.plot([D435I["acc_z"]], [100 * D435I["acc_rel"] * D435I["acc_z"]], "D", color=SPEC_COLOR, ms=6)
    names = {"textured wall, passive": "Ours: textured wall, cameras only (measured)",
             "plain wall, projector (bandpass)": "Ours: plain wall + projector (measured)"}
    for (label, rows), col in zip(meas.items(), COLORS):
        rows = [r for r in rows if r[0] <= 3.0]
        ax.plot([r[0] for r in rows], [100 * r[1] for r in rows], "-o", color=col, lw=2, ms=4,
                label=names.get(label, label))
    ax.annotate("spec point: 4 cm at 2 m", (D435I["acc_z"], 100 * D435I["acc_rel"] * D435I["acc_z"]),
                xytext=(D435I["acc_z"] - 0.08, 100 * D435I["acc_rel"] * D435I["acc_z"] + 0.6), fontsize=8,
                color=TEXT2, ha="right")
    ax.axvline(cfg.max_range, color="#bdbdbd", lw=1, ls=":")
    ax.text(cfg.max_range + 0.03, 0.97, "our map uses ≤ %.0f m" % cfg.max_range, transform=ax.get_xaxis_transform(),
            fontsize=8, color=TEXT2, va="top")
    ax.set(xlabel="distance to wall [m]", ylabel="depth error [cm]", xlim=(0, 3.1), ylim=(0, None))
    ax.set_title("Depth error: our camera vs the D435i spec", loc="left", fontsize=11, fontweight="bold", pad=34)
    ax.text(0, 1.02, "Ours = median error on walls facing the camera (experiment 2).\n"
                     "Below the dashed line = at least as accurate as the D435i spec.",
            transform=ax.transAxes, fontsize=8.5, color=TEXT2, va="bottom")
    ax.grid(True, color=GRID_COLOR, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # spec table
    tx = fig.add_subplot(gs[1]); tx.axis("off")
    ours, hi, lo = table
    a_tex = acc.get("textured wall, passive", (np.nan, np.nan))
    a_pro = acc.get("plain wall, projector (bandpass)", (np.nan, np.nan))
    cells = [
        ["Resolution", ours["resolution"], hi["resolution"], lo["resolution"]],
        ["Baseline (camera gap)", "%.0f mm" % (1000 * ours["baseline_m"]), "50 mm", "50 mm"],
        ["Horizontal FOV", "%.0f°" % ours["hfov"], "87°", "87°"],
        ["Focal length f", "%.0f px" % ours["focal_px"], "%.0f px" % hi["focal_px"], "%.0f px" % lo["focal_px"]],
        ["f·B (precision factor)", "%.1f" % ours["fB"], "%.1f" % hi["fB"], "%.1f" % lo["fB"]],
        ["1 px error at 2 m costs", "%.1f cm" % ours["cm_per_px_at_2m"], "%.1f cm" % hi["cm_per_px_at_2m"],
         "%.1f cm" % lo["cm_per_px_at_2m"]],
        ["Closest depth", "%.2f m" % ours["min_z_m"], "≈ 0.28 m (spec)", "≈ %.2f m" % lo["min_z_m"]],
        ["Working range", "%.1f – %.0f m (map)" % (ours["min_z_m"], cfg.max_range), "0.3 – 3 m (spec)",
         "0.3 – 3 m (spec)"],
        ["Error at 2 m", "%.1f %% / %.1f %%" % (100 * a_tex[0], 100 * a_pro[0]), "≤ 2 % (spec)", "≤ 2 % (spec)"],
        ["Matching error", "%.2f / %.2f px" % (a_tex[1], a_pro[1]), "≈ %.2f px*" % hi["spec_disp_err_px"],
         "≈ %.2f px*" % lo["spec_disp_err_px"]],
        ["Projector", "visible pattern", "infrared (invisible)", "infrared (invisible)"],
    ]
    t = tx.table(cellText=cells, colLabels=["", "Ours (sim)", "D435i\n1280×720", "D435i\n848×480"],
                 cellLoc="center", colLoc="center", loc="upper center", colWidths=[0.34, 0.24, 0.21, 0.21])
    t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 2.0)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#e0e0e0")
        if r == 0:
            cell.set_text_props(fontweight="bold"); cell.set_facecolor("#f3f3f3")
        if c == 0:
            cell.set_text_props(ha="left", color=TEXT2); cell._loc = "left"
        if r in (5, 6) and c > 0:                       # the two rows the comparison hinges on
            cell.set_facecolor("#fff4ec")
    tx.set_title("Spec comparison", loc="left", fontsize=11, fontweight="bold", pad=34)
    tx.text(0, 1.02, "Ours: textured wall (cameras only) / plain wall + projector.\n"
                     "* matching error the D435i may have and still meet ≤ 2 % at 2 m.",
            transform=tx.transAxes, fontsize=8.5, color=TEXT2, va="bottom")
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/depth_vs_distance.csv", help="output of experiments/depth_vs_distance")
    ap.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()
    main(a.csv, a.out_dir)

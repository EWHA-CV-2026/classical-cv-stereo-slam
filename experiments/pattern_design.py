"""Pattern projection and Fourier pattern design (team member A, 11/29)

Part 1 — Fourier analysis of each candidate pattern (no simulation)
  - horizontal energy   fraction of (non-DC) power with |fx| ≥ f_lo: horizontal texture the NCC window can use
                        (power with only vertical frequency = horizontal stripes → aperture problem)
  - coarse band         fraction of power at |f| ≤ 0.25 cycles/px: what survives the pyramid level (Nyquist of 160×120)
  - ambiguity           highest horizontal autocorrelation value at lags 3..max_disp
                        (autocorrelation = inverse FFT of the power spectrum, Wiener–Khinchin)
                        close to 1 → the pattern repeats → NCC has several equally good disparities
Part 2 — depth on many viewpoints: every cell center × 4 headings, for passive and for each projected pattern

Outputs
  pattern_spectra.png   rows = patterns, columns = pattern | log power spectrum | horizontal autocorrelation
  pattern_depth.png     one viewpoint on plain walls: left camera / our depth / GT depth for each condition
  pattern_depth.csv     every condition × viewpoint

Run: python -m experiments.pattern_design --seed 1
     python -m experiments.pattern_design --seed 1 --walls plain noise --modes pyramid single
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np
import pybullet as p

from stereonav.config import Config
from stereonav.evaluation import depth_error, wall_valid_ratio
from stereonav.maze import cell_center, farthest_cell, make_maze, wall_segments
from stereonav.projector import PATTERNS, make_pattern
from stereonav.stereo import StereoMatcher
from stereonav.visualization import colorize, label
from stereonav.world import SimWorld


# ---------- Part 1: Fourier analysis ----------
def spectrum_stats(P, cfg):
    h, w = P.shape
    F = np.fft.fft2(P - P.mean())
    power = np.abs(F) ** 2
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    total = max(power.sum(), 1e-12)
    f_lo = 1.0 / min(cfg.ncc_win, 2 * cfg.coarse_win)
    horiz = power[(np.abs(fx) >= f_lo) & np.ones_like(fy, bool)].sum() / total
    coarse = power[(np.sqrt(fx ** 2 + fy ** 2) <= 0.25)].sum() / total
    acf = np.real(np.fft.ifft2(power)); acf /= max(acf[0, 0], 1e-12)  # Wiener–Khinchin
    acf_h = acf[0, :w // 2]                                              # horizontal lags 0..w/2
    amb = float(acf_h[3:cfg.max_disp + 1].max())
    return dict(mean=float(P.mean()), contrast=float(P.std()), horiz=horiz, coarse=coarse, ambiguity=amb), power, acf_h


def spectra_figure(rows, cfg, path):
    S = 200
    tiles = []
    for kind, P, power, acf_h, st in rows:
        pat = cv2.resize((P[:64, :64] * 255).astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
        lp = np.log1p(np.fft.fftshift(power)); lp = (255 * lp / max(lp.max(), 1e-9)).astype(np.uint8)
        spec = cv2.applyColorMap(cv2.resize(lp, (S, S), interpolation=cv2.INTER_AREA), cv2.COLORMAP_MAGMA)
        h, w = P.shape                                                   # mark the coarse Nyquist circle (0.25 cyc/px)
        cv2.ellipse(spec, (S // 2, S // 2), (int(0.25 * S), int(0.25 * S)), 0, 0, 360, (0, 255, 0), 1)
        plot = np.full((S, S, 3), 255, np.uint8)
        L = min(cfg.max_disp + 1, len(acf_h))
        xs = np.linspace(5, S - 5, L); ys = S / 2 - acf_h[:L] * (S / 2 - 10)
        cv2.line(plot, (5, S // 2), (S - 5, S // 2), (180, 180, 180), 1)
        cv2.polylines(plot, [np.stack([xs, ys], 1).astype(np.int32)], False, (200, 60, 0), 1, cv2.LINE_AA)
        row = np.hstack([cv2.cvtColor(pat, cv2.COLOR_GRAY2BGR), spec, plot])
        label(row, kind, 5, 15)
        label(row, "log |F|^2 (green: coarse Nyquist)", S + 5, 15)
        label(row, "horiz. autocorr, lag 0..%d  amb=%.2f" % (L - 1, st["ambiguity"]), 2 * S + 5, 15)
        tiles.append(row)
    cv2.imwrite(path, np.vstack(tiles))


# ---------- Part 2: depth on many viewpoints ----------
def viewpoints(cfg):
    for i in range(cfg.maze_w):
        for j in range(cfg.maze_h):
            for yaw in (0, np.pi / 2, np.pi, 3 * np.pi / 2):
                yield cell_center((i, j), cfg.cell), yaw


def main(seed, walls_list, modes, out_dir):
    cfg = Config(seed=seed)
    os.makedirs(out_dir, exist_ok=True)

    print("== Part 1: Fourier analysis of the patterns ==")
    print("%-9s %6s %9s %13s %12s %10s" % ("pattern", "mean", "contrast", "horiz.energy", "coarse band", "ambiguity"))
    rows = []
    for kind in PATTERNS:
        P = make_pattern(kind, cfg.cam_h, cfg.cam_w, cfg)
        st, power, acf_h = spectrum_stats(P, cfg)
        rows.append((kind, P, power, acf_h, st))
        print("%-9s %6.2f %9.2f %12.0f%% %11.0f%% %10.2f" % (kind, st["mean"], st["contrast"], 100 * st["horiz"],
                                                         100 * st["coarse"], st["ambiguity"]))
    spectra_figure(rows, cfg, os.path.join(out_dir, "pattern_spectra.png"))

    print("\n== Part 2: depth over %d viewpoints (seed %d) ==" % (cfg.maze_w * cfg.maze_h * 4, seed))
    maze = make_maze(cfg.maze_w, cfg.maze_h, cfg.seed)
    world = SimWorld(cfg, wall_segments(maze, cfg.maze_w, cfg.maze_h, cfg.cell),
                     cell_center((0, 0), cfg.cell), cell_center(farthest_cell(maze, (0, 0)), cfg.cell))
    z0 = world.robot_pose()[0][2]
    conditions = [None] + PATTERNS
    views = list(viewpoints(cfg))
    put = lambda xy, yaw: p.resetBasePositionAndOrientation(world.husky, [xy[0], xy[1], z0],
                                                            p.getQuaternionFromEuler([0, 0, yaw]))
    records, examples, spread = [], [], []
    for style in walls_list:
        world.set_wall_style(style)
        for k, (xy, yaw) in enumerate(views):
            put(xy, yaw)
            for pat in conditions:
                cfg.projector = pat is not None
                if pat:
                    world.projector.set_pattern(pat)
                L, R, gt, cam, seg = world.render_stereo()
                for mode in modes:
                    cfg.stereo_mode = mode
                    ts = time.time(); est, valid = StereoMatcher(cfg).compute_depth(L, R); dt = time.time() - ts
                    err, vr = depth_error(est, valid, gt, cfg.z_min, cfg.max_range)
                    wr = wall_valid_ratio(valid, gt, seg, world.wall_ids, cfg.z_min, cfg.max_range)
                    records.append(dict(wall=style, projector=pat or "none", mode=mode, view=k,
                                        rel_err=err, valid=vr, wall_valid=wr, time=dt))
                if pat is None and style == walls_list[-1]:            # how varied the in-range depth is (for the figure)
                    m = (gt > cfg.z_min) & (gt < cfg.max_range)
                    spread.append(gt[m].std() * m.mean() if m.any() else 0.0)

    # Example figure: the viewpoint with the most varied depth, on the last wall style
    best = int(np.argmax(spread)); put(*views[best]); cfg.stereo_mode = modes[0]
    for pat in conditions:
        cfg.projector = pat is not None
        if pat:
            world.projector.set_pattern(pat)
        L, R, gt, cam, seg = world.render_stereo()
        est, valid = StereoMatcher(cfg).compute_depth(L, R)
        ex = np.hstack([L, colorize(est, valid), colorize(gt)])
        label(ex, "%s wall / projector: %s" % (walls_list[-1], pat or "none (passive)"), 5, 15)
        examples.append(ex)
    cfg.projector = False

    with open(os.path.join(out_dir, "pattern_depth.csv"), "w", newline="") as f:
        wr_ = csv.DictWriter(f, fieldnames=list(records[0].keys())); wr_.writeheader(); wr_.writerows(records)
    cv2.imwrite(os.path.join(out_dir, "pattern_depth.png"), cv2.cvtColor(np.vstack(examples), cv2.COLOR_RGB2BGR))

    print("%-6s %-9s %-8s %10s %12s %10s %9s" % ("wall", "projector", "mode", "rel.err", "depth valid", "wall valid", "time[s]"))
    for style in walls_list:
        for pat in ["none"] + PATTERNS:
            for mode in modes:
                rs = [r for r in records if r["wall"] == style and r["projector"] == pat and r["mode"] == mode]
                errs = [r["rel_err"] for r in rs if r["rel_err"] is not None]
                wvs = [r["wall_valid"] for r in rs if r["wall_valid"] is not None]
                print("%-6s %-9s %-8s %9.1f%% %11.0f%% %9.0f%% %9.3f"
                      % (style, pat, mode, 100 * np.median(errs) if errs else np.nan,
                         100 * np.mean([r["valid"] for r in rs]), 100 * np.mean(wvs) if wvs else np.nan,
                         np.mean([r["time"] for r in rs])))
    print("saved:", os.path.join(out_dir, "pattern_spectra.png"), os.path.join(out_dir, "pattern_depth.png"),
          os.path.join(out_dir, "pattern_depth.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--walls", nargs="+", choices=["plain", "noise"], default=["plain"])
    ap.add_argument("--modes", nargs="+", choices=["pyramid", "single"], default=["pyramid"])
    ap.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()
    main(a.seed, a.walls, a.modes, a.out_dir)

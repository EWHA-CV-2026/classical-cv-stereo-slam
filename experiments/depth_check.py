"""Depth check: single resolution vs pyramid, textured walls vs plain walls (team member A, 11/26)

Compares four conditions on one frame at the start position. Ground-truth depth and segmentation are used for evaluation only

Columns of the output table
- relative error: median of |estimated depth − ground truth| / ground truth
- depth valid ratio: fraction of pixels within 0.2~2 m that got a depth
- wall valid ratio: the same ratio over wall pixels only (walls selected via segmentation)
Output figure (depth_check.png): rows = conditions, columns = left camera / our depth (black = invalid pixels) / ground-truth depth

Run: python -m experiments.depth_check --seed 1
"""
import argparse
import os
import time

import cv2
import numpy as np

from stereonav.config import Config
from stereonav.evaluation import depth_error, wall_valid_ratio
from stereonav.maze import cell_center, farthest_cell, make_maze, wall_segments
from stereonav.stereo import StereoMatcher
from stereonav.visualization import colorize, label
from stereonav.world import SimWorld


def main(seed=1, out_dir="outputs"):
    cfg = Config(seed=seed)
    walls = make_maze(cfg.maze_w, cfg.maze_h, cfg.seed)
    goal = farthest_cell(walls, (0, 0))
    world = SimWorld(cfg, wall_segments(walls, cfg.maze_w, cfg.maze_h, cfg.cell),
                     cell_center((0, 0), cfg.cell), cell_center(goal, cfg.cell))

    rows, tiles = [], []
    for style in ["noise", "plain"]:
        world.set_wall_style(style)
        L, R, gt, cam, seg = world.render_stereo()
        for mode in ["single", "pyramid"]:
            cfg.stereo_mode = mode
            matcher = StereoMatcher(cfg)
            ts = time.time(); est, valid = matcher.compute_depth(L, R); dt = time.time() - ts
            err, vr = depth_error(est, valid, gt, cfg.z_min, cfg.max_range)
            wr = wall_valid_ratio(valid, gt, seg, world.wall_ids, cfg.z_min, cfg.max_range, min_pixels=0)
            rows.append((style, mode, dt, err, vr, wr))
            tiles.append(np.hstack([L, colorize(est, valid), colorize(gt)]))
    world.set_wall_style(cfg.wall_style)

    print("%-6s %-8s %8s %10s %12s %12s" % ("wall", "mode", "time[s]", "rel. err", "depth valid", "wall valid"))
    for style, mode, dt, err, vr, wr in rows:
        print("%-6s %-8s %8.3f %9.1f%% %11.0f%% %11.0f%%"
              % (style, mode, dt, 100 * (err if err is not None else np.nan), 100 * vr, 100 * (wr or 0)))

    grid = np.vstack(tiles)
    for i, (style, mode, *_) in enumerate(rows):
        label(grid, "%s wall / %s" % (style, mode), 5, i * cfg.cam_h + 15)
    label(grid, "Left camera", 5, 30)
    label(grid, "Our depth (black=invalid)", cfg.cam_w + 5, 15)
    label(grid, "GT depth", 2 * cfg.cam_w + 5, 15)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "depth_check.png")
    cv2.imwrite(path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print("figure saved:", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()
    main(a.seed, a.out_dir)

"""VO offline dataset

Drives the known maze path with GT pose (data collection only) and saves left/right images + GT pose every 0.05 s,
then caches depth from the team's stereo.py. Stride 5 = 0.25 s = perceive_dt of the driving loop.

    python -m experiments.vo_dataset --seeds 0-9
"""
import argparse
import csv
import hashlib
import json
import shutil
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from stereonav.config import Config
from stereonav.maze import STEP, cell_center, farthest_cell, make_maze, wall_segments

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets" / "vo_maze"
POSE_FIELDS = ["frame", "sim_time_s", "left", "right", "gt_x", "gt_y", "gt_z", "gt_yaw_rad", "wall_contact"]
# Settings that change depth. If any of these differ, the existing cache cannot be reused
DEPTH_KEYS = ["stereo_mode", "max_disp", "ncc_win", "ncc_min", "tex_min", "lr_tol", "pyr_levels",
              "coarse_win", "coarse_fill", "search_r", "smooth_sigma", "noise_std"]


def parse_seeds(s):
    """'0-9' → [0..9], '1,3,7' → [1, 3, 7]"""
    s = str(s).strip()
    if "-" in s and "," not in s:
        a, b = map(int, s.split("-", 1))
        return list(range(a, b + 1))
    return [int(x) for x in s.split(",") if x.strip()]


def seed_dir(dataset, seed):
    return Path(dataset) / f"seed_{seed:03d}"


# ---------- Recording ----------
def maze_path(walls, start, goal):
    """Cell path from start to goal along open passages (BFS). Used only for data collection"""
    prev, q = {start: None}, deque([start])
    while q:
        c = q.popleft()
        for d, (dx, dy) in STEP.items():
            n = (c[0] + dx, c[1] + dy)
            if d not in walls[c[0]][c[1]] and 0 <= n[0] < len(walls) and 0 <= n[1] < len(walls[0]) and n not in prev:
                prev[n] = c; q.append(n)
    path, node = [], goal
    while node is not None:
        path.append(node); node = prev[node]
    return path[::-1]


def record_seed(seed, dataset, wall_style="noise", frame_dt=0.05, max_sim_sec=150.0):
    import pybullet as p
    from stereonav.world import SimWorld

    cfg = Config(seed=seed, wall_style=wall_style)
    walls = make_maze(cfg.maze_w, cfg.maze_h, seed)
    start, goal = (0, 0), farthest_cell(walls, (0, 0))
    world = SimWorld(cfg, wall_segments(walls, cfg.maze_w, cfg.maze_h, cfg.cell),
                     cell_center(start, cfg.cell), cell_center(goal, cfg.cell))
    path = [cell_center(c, cfg.cell) for c in maze_path(walls, start, goal)]

    folder = seed_dir(dataset, seed)
    (folder / "left").mkdir(parents=True, exist_ok=True)
    (folder / "right").mkdir(parents=True, exist_ok=True)
    capture_every = max(1, round(frame_dt * 240))
    rows, step, idx, finished = [], 0, 1, False
    try:
        while step / 240 <= max_sim_sec:
            pos, yaw, _ = world.robot_pose()
            while idx < len(path) - 1 and np.linalg.norm(path[idx] - pos[:2]) < 0.16:
                idx += 1
            dist = float(np.linalg.norm(path[idx] - pos[:2]))
            if idx == len(path) - 1 and dist < 0.16:
                finished = True; break
            if step % capture_every == 0:
                L, R, *_ = world.render_stereo()
                name = f"frame_{len(rows):06d}.png"           # PNG: avoid JPEG artifacts affecting stereo/SIFT
                cv2.imwrite(str(folder / "left" / name), cv2.cvtColor(L, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(folder / "right" / name), cv2.cvtColor(R, cv2.COLOR_RGB2BGR))
                rows.append(dict(frame=len(rows), sim_time_s=round(step / 240, 6),
                                 left=f"left/{name}", right=f"right/{name}",
                                 gt_x=pos[0], gt_y=pos[1], gt_z=pos[2], gt_yaw_rad=yaw,
                                 wall_contact=int(world.touching_wall())))
            # Rotate in place first, then move forward (includes both turning and straight segments)
            d = path[idx] - pos[:2]
            err = (np.arctan2(d[1], d[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
            if abs(err) > 0.30:
                v, w = 0.0, float(np.clip(2.2 * err, -1.0, 1.0))
            else:
                v, w = float(np.clip(0.55 * dist, 0.06, 0.16)), float(np.clip(2.5 * err, -1.0, 1.0))
            if world.touching_wall():
                v, w = -0.08, 0.3
            world.set_wheels(v, w)
            world.step(); step += 1
    finally:
        p.disconnect()

    with open(folder / "poses.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=POSE_FIELDS); wr.writeheader(); wr.writerows(rows)
    meta = dict(seed=seed, wall_style=wall_style, frame_dt_s=frame_dt, num_frames=len(rows),
                sim_time_s=step / 240, reached_goal=finished,
                cam_w=cfg.cam_w, cam_h=cfg.cam_h, cam_fov=cfg.cam_fov, baseline=cfg.baseline,
                robot_scale=cfg.robot_scale,
                note="GT-guided control for data collection only; VO uses left RGB + computed depth")
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


# ---------- Reading ----------
def load_sequence(dataset, seed):
    folder = seed_dir(dataset, seed)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    with open(folder / "poses.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return folder, meta, rows


def config_from_meta(meta, **overrides):
    """Camera settings from the recording + current config.py defaults for everything else"""
    return Config(seed=int(meta["seed"]), wall_style=meta["wall_style"], cam_w=int(meta["cam_w"]),
                  cam_h=int(meta["cam_h"]), cam_fov=float(meta["cam_fov"]), baseline=float(meta["baseline"]),
                  robot_scale=float(meta["robot_scale"]), **overrides)


def load_rgb(folder, rel):
    bgr = cv2.imread(str(folder / rel))
    if bgr is None:
        raise FileNotFoundError(folder / rel)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def depth_file(folder, stereo_mode, frame):
    return folder / f"depth_{stereo_mode}" / f"frame_{int(frame):06d}.npz"


def load_depth(folder, stereo_mode, frame):
    with np.load(depth_file(folder, stereo_mode, frame)) as z:
        return z["depth"].astype(np.float32), z["valid"].astype(bool)


# ---------- Depth cache ----------
def depth_info(cfg):
    src = (ROOT / "stereonav" / "stereo.py").read_bytes()
    return dict({k: getattr(cfg, k) for k in DEPTH_KEYS}, stereo_py_sha256=hashlib.sha256(src).hexdigest()[:16])


def cache_depth(dataset, seed, stereo_mode="pyramid", refresh=False):
    from stereonav.stereo import StereoMatcher

    folder, meta, rows = load_sequence(dataset, seed)
    cfg = config_from_meta(meta, stereo_mode=stereo_mode)
    out = folder / f"depth_{stereo_mode}"
    info_path = out / "info.json"
    info = depth_info(cfg)
    if out.exists() and not refresh:
        old = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else None
        if old != info:
            raise RuntimeError(f"{out} was computed with different stereo settings/code. "
                               f"Use --refresh-depth to recompute it.")
    elif out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    matcher = StereoMatcher(cfg)
    todo = [r for r in rows if not depth_file(folder, stereo_mode, r["frame"]).exists()]
    for k, r in enumerate(todo, 1):
        depth, valid = matcher.compute_depth(load_rgb(folder, r["left"]), load_rgb(folder, r["right"]))
        np.savez_compressed(depth_file(folder, stereo_mode, r["frame"]),
                            depth=depth.astype(np.float32), valid=valid.astype(np.uint8))
        if k % 100 == 0:
            print(f"  depth {k}/{len(todo)}", flush=True)
    return len(todo)


def main():
    ap = argparse.ArgumentParser(description="VO offline dataset: record + depth cache")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--wall-style", choices=["noise", "plain"], default="noise")
    ap.add_argument("--stereo-mode", choices=["single", "pyramid"], default=Config.stereo_mode)
    ap.add_argument("--frame-dt", type=float, default=0.05,
                    help="recording interval [s]. 0.05 → stride 5 equals perceive_dt (0.25 s)")
    ap.add_argument("--max-sim-sec", type=float, default=150.0)
    ap.add_argument("--rerecord", action="store_true", help="delete and record the selected seeds again")
    ap.add_argument("--refresh-depth", action="store_true", help="recompute depth with the current stereo.py")
    a = ap.parse_args()

    for seed in parse_seeds(a.seeds):
        folder = seed_dir(a.dataset, seed)
        if folder.exists() and (a.rerecord or not (folder / "meta.json").exists()):
            shutil.rmtree(folder)                              # also removes an incomplete recording
        if not folder.exists():
            print(f"[seed {seed}] recording...", flush=True)
            m = record_seed(seed, a.dataset, a.wall_style, a.frame_dt, a.max_sim_sec)
            print(f"  {m['num_frames']} frames | reached goal: {m['reached_goal']}", flush=True)
        else:
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            if meta["wall_style"] != a.wall_style or abs(float(meta["frame_dt_s"]) - a.frame_dt) > 1e-9:
                raise SystemExit(f"[seed {seed}] existing recording has wall_style={meta['wall_style']}, "
                                 f"frame_dt={meta['frame_dt_s']} → add --rerecord, or use another --dataset")
        n = cache_depth(a.dataset, seed, a.stereo_mode, a.refresh_depth)
        print(f"[seed {seed}] depth_{a.stereo_mode}: {n} frames computed", flush=True)


if __name__ == "__main__":
    main()

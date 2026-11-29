"""Main entry point: maze navigation with our own stereo depth camera (no LiDAR)

The robot does not know the maze map; it only knows the goal coordinates.
Every perceive_dt: render stereo → compute depth → update map → replan with A*; follow the path in between.
Ground-truth depth and ground-truth walls are used for evaluation only.

Examples
    python run_navigation.py --seed 1
    python run_navigation.py --seed 3 --no-video --max-sim-sec 120
    python run_navigation.py --seed 1 --no-wall-refine --wall-style plain
    python run_navigation.py --seed 1 --stereo-mode single
"""
import argparse
import json
import os
import time

import imageio
import numpy as np

from stereonav.config import Config
from stereonav.evaluation import depth_error, gt_wall_grid, map_iou, wall_valid_ratio
from stereonav.mapping import OccupancyMap
from stereonav.maze import cell_center, farthest_cell, make_maze, wall_segments
from stereonav.planner import astar
from stereonav.stereo import StereoMatcher
from stereonav.visualization import Visualizer
from stereonav.world import SimWorld


def run(cfg, record=True, out_dir="outputs", fps=8, verbose=True):
    # ---- Maze and world ----
    walls = make_maze(cfg.maze_w, cfg.maze_h, cfg.seed)
    start, goal = (0, 0), farthest_cell(walls, (0, 0))
    goal_xy = cell_center(goal, cfg.cell)
    segments = wall_segments(walls, cfg.maze_w, cfg.maze_h, cfg.cell)
    world = SimWorld(cfg, segments, cell_center(start, cfg.cell), goal_xy)
    if verbose:
        print("\nseed %d | 출발 칸 %s → 목적지 칸 %s | 벽 %d개 (%s) | 매칭 %s"
              % (cfg.seed, start, goal, len(world.wall_ids), cfg.wall_style, cfg.stereo_mode))
        print("초점거리 f = %.1f px, f·B = %.2f px·m, 최소 측정 거리 %.2f m"
              % (cfg.focal, cfg.focal * cfg.baseline, cfg.z_min))

    matcher = StereoMatcher(cfg)
    omap = OccupancyMap(cfg)
    vis = Visualizer(cfg, omap, goal_xy) if record else None

    frames, trail, depth_errs, valid_ratios, wall_valid_ratios = [], [], [], [], []
    path_world, path_cells = None, None
    collision_steps, collisions, step, replans, no_path = 0, 0, 0, 0, 0
    recover_until, was_touching = -1, False
    perceive_every = int(cfg.perceive_dt * 240)
    t0 = time.time(); stereo_time = 0.0
    reached = False

    while step / 240 < cfg.max_sim_sec:
        pos, yaw, _ = world.robot_pose()                      # ground-truth pose (to be replaced once VO is implemented)
        if np.linalg.norm(goal_xy - pos[:2]) < cfg.goal_tol:
            reached = True; break

        # ---- Perception & replanning ----
        if step % perceive_every == 0:
            world.set_wheels(0, 0)
            L, R, gt, cam, seg = world.render_stereo()
            ts = time.time(); est, valid = matcher.compute_depth(L, R); stereo_time += time.time() - ts
            err, ratio = depth_error(est, valid, gt, cfg.z_min, cfg.max_range)
            if err is not None:
                depth_errs.append(err)
            valid_ratios.append(ratio)
            wr = wall_valid_ratio(valid, gt, seg, world.wall_ids, cfg.z_min, cfg.max_range)
            if wr is not None:
                wall_valid_ratios.append(wr)
            omap.update(omap.depth_to_points(est, valid, cam), cam)
            occ, blocked, cost = omap.planning_grid(pos[:2], goal_xy)
            path_cells = astar(blocked, cost, omap.to_cell(pos[:2]), omap.to_cell(goal_xy)); replans += 1
            if path_cells is None:
                no_path += 1
                path_world = None                              # discard the previous path if no path is found
            else:
                path_world = [omap.to_world(c) for c in path_cells]
            trail.append(pos[:2].copy())
            if record:
                frames.append(vis.compose(step / 240, trail, path_world, occ, blocked, path_cells,
                                          pos[:2], L, est, valid, gt))

        # ---- Path following ----
        if step < recover_until:
            world.set_wheels(-0.2, 0)                          # recovery behavior: back up
        elif path_world:
            dists = [np.linalg.norm(w - pos[:2]) for w in path_world]
            i0 = int(np.argmin(dists))
            tgt = next((w for w in path_world[i0:] if np.linalg.norm(w - pos[:2]) > cfg.lookahead), path_world[-1])
            d = tgt - pos[:2]
            err_yaw = (np.arctan2(d[1], d[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
            world.set_wheels(cfg.v_max * max(0.0, np.cos(err_yaw)) ** 6,
                             np.clip(3.0 * err_yaw, -cfg.w_max, cfg.w_max))
        else:
            world.set_wheels(0, 0.8)                           # no path: rotate in place and observe again
        world.step(); step += 1

        touching = world.touching_wall()
        if touching:
            collision_steps += 1
            if not was_touching:
                collisions += 1
                recover_until = step + int(0.8 * 240)
        was_touching = touching

    world.set_wheels(0, 0)

    # ---- Evaluation ----
    gt_walls = gt_wall_grid(omap, segments, cfg.wall_t)
    raw_occ = omap.raw_occupancy()
    ref_occ = omap.refined_occupancy() if cfg.use_wall_refine else raw_occ
    _, blocked, _ = omap.planning_grid(world.robot_pose()[0][:2], goal_xy)
    metrics = {
        "seed": cfg.seed,
        "wall_style": cfg.wall_style,
        "stereo_mode": cfg.stereo_mode,
        "projector": cfg.proj_pattern if cfg.projector else None,
        "reached": bool(reached),
        "sim_time_s": round(step / 240, 1),
        "collisions": collisions,
        "contact_time_s": round(collision_steps / 240, 1),
        "replans": replans,
        "no_path": no_path,
        "goal_blocked": bool(blocked[omap.to_cell(goal_xy)]),
        "depth_rel_err_median": float(np.median(depth_errs)) if depth_errs else None,
        "depth_valid_ratio": float(np.mean(valid_ratios)) if valid_ratios else None,
        "wall_valid_ratio": float(np.mean(wall_valid_ratios)) if wall_valid_ratios else None,
        "map_iou_raw": float(map_iou(omap, raw_occ, gt_walls)),
        "map_iou_refined": float(map_iou(omap, ref_occ, gt_walls)),
        "stereo_s_per_frame": stereo_time / max(replans, 1),
        "wall_time_s": round(time.time() - t0, 1),
    }
    if verbose:
        print("지도 IoU | 보정 전 %.3f | 보정 후 %.3f" % (metrics["map_iou_raw"], metrics["map_iou_refined"]))
        print("목적지 도착: %s | 주행 시간(시뮬레이션) %.1fs | 벽 충돌 %d회 (접촉 시간 합계 %.1fs)"
              % (reached, metrics["sim_time_s"], collisions, metrics["contact_time_s"]))
        print("재계획 %d회 | depth 상대오차(중앙값) %.1f%% | 측정 범위 내 depth 획득률 %.0f%%"
              % (replans, 100 * (metrics["depth_rel_err_median"] or 0), 100 * (metrics["depth_valid_ratio"] or 0)))
        if metrics["wall_valid_ratio"] is not None:
            print("벽 픽셀 depth 획득률 %.0f%% (벽이 2m 안에 보인 프레임 기준)" % (100 * metrics["wall_valid_ratio"]))
        print("스테레오 계산 평균 %.2fs/프레임 | 전체 계산 시간 %.0fs" % (metrics["stereo_s_per_frame"], metrics["wall_time_s"]))
        print("경로 없음 횟수: %d / 재계획 %d회 | 목적지 칸이 막혔나: %s" % (no_path, replans, metrics["goal_blocked"]))

    # ---- Save ----
    os.makedirs(out_dir, exist_ok=True)
    tag = "seed%d_%s_%s" % (cfg.seed, cfg.wall_style, cfg.stereo_mode)
    if cfg.projector:
        tag += "_proj-%s" % cfg.proj_pattern
    with open(os.path.join(out_dir, "metrics_%s.json" % tag), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    if record and frames:
        frames += [frames[-1]] * 8
        video = os.path.join(out_dir, "stereo_nav_%s.mp4" % tag)
        imageio.mimsave(video, frames, fps=fps, macro_block_size=1)
        metrics["video"] = video
        if verbose:
            print("영상 저장:", video)
    return metrics


def parse_args():
    ap = argparse.ArgumentParser(description="스테레오 Depth 카메라 기반 미로 자율주행")
    ap.add_argument("--seed", type=int, default=Config.seed, help="미로 모양")
    ap.add_argument("--max-sim-sec", type=float, default=Config.max_sim_sec, help="최대 주행 시간(시뮬레이션)")
    ap.add_argument("--wall-style", choices=["noise", "plain"], default=Config.wall_style)
    ap.add_argument("--stereo-mode", choices=["single", "pyramid"], default=Config.stereo_mode,
                    help="depth 계산 방식: 전체 탐색(single) / Gaussian pyramid(pyramid)")
    ap.add_argument("--no-wall-refine", action="store_true", help="Canny + Hough 벽 보정 끄기 (ablation)")
    ap.add_argument("--projector", action="store_true", help="무늬 투사(액티브 스테레오) 켜기")
    ap.add_argument("--pattern", choices=["bandpass", "dots", "noise", "stripes", "hstripes"],
                    default=Config.proj_pattern, help="투사 무늬 종류 (--projector와 함께 사용)")
    ap.add_argument("--no-video", action="store_true", help="영상 프레임을 만들지 않음 (빠름, 실험용)")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--fps", type=int, default=8)
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    cfg = Config(seed=a.seed, max_sim_sec=a.max_sim_sec, wall_style=a.wall_style,
                 stereo_mode=a.stereo_mode, use_wall_refine=not a.no_wall_refine,
                 projector=a.projector, proj_pattern=a.pattern)
    run(cfg, record=not a.no_video, out_dir=a.out_dir, fps=a.fps)

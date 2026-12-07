"""Main entry point: maze navigation with our own stereo depth camera (no LiDAR)

The robot does not know the maze map; it only knows the goal coordinates.
The goal is the maze exit: the farthest cell lies on the outer wall, which is open; the robot drives out through it.
Every perceive_dt: render stereo → compute depth → update map → replan with A*; follow the path in between.
Ground-truth depth and ground-truth walls are used for evaluation only.

Robot pose (--pose): gt (default) / shadow (drive with GT, only record VO) / vo (drive with VO; GT for evaluation)
    Between VO updates the pose is predicted from the commanded (v, w).
    --yaw-correct: yaw from wall directions (Manhattan axis observed at the start)
    --pos-correct: also position from the robot's own map

Examples
    python run_navigation.py --seed 1
    python run_navigation.py --seed 3 --no-video --max-sim-sec 120
    python run_navigation.py --seed 1 --wall-refine --wall-style plain
    python run_navigation.py --seed 1 --stereo-mode single
    python run_navigation.py --seed 1 --pose vo
    python run_navigation.py --seed 1 --pose vo --yaw-correct
    python run_navigation.py --seed 1 --camera d435i --depth-source d435i     # experiment 1: virtual D435i
"""
import argparse
import json
import os
import time

import imageio
import numpy as np

from stereonav.config import CAMERA_PRESETS, Config
from stereonav.depth_source import DEPTH_SOURCES, make_depth_source
from stereonav.evaluation import depth_error, gt_wall_grid, map_iou, wall_valid_ratio
from stereonav.mapping import OccupancyMap
from stereonav.maze import STEP, cell_center, exit_side as maze_exit_side, farthest_cell, make_maze, wall_segments
from stereonav.planner import astar
from stereonav.visualization import Visualizer
from stereonav.vo import PlanarStereoVO, left_camera_extrinsic, pose_matrix, wrap_angle
from stereonav.world import SimWorld

POSE_SOURCES = ("gt", "shadow", "vo")
YAW_RATE_SCALE = 0.4      # Husky turns ~20–46% of the commanded yaw rate (wheel slip); for the prediction only
# --pose vo arrival (success is still judged on the actual position: past the exit)
VO_STOP_TOL = 0.1         # stop when the estimate is this close to the goal (margin for the VO error)
VO_ARRIVE_CONFIRM = 2     # on this many perception frames in a row
VO_SLOW_RADIUS = 0.5      # slow down inside this radius
VO_PRED_GATE_M = 0.2      # reject VO results this far from the prediction
# Exit: the goal cell's outer wall is open; drive out through it
EXIT_OUT_M = 0.4          # target point this far beyond the outer wall line (map margin is 0.5 m)
EXIT_PASS_M = 0.2         # success: actual center beyond the outer wall line by this much
EXIT_STOP_TOL = 0.1       # gt/shadow: stop this close to the target point (0.4 - 0.1 > EXIT_PASS_M, with margin)


def camera_from_pose(x, y, yaw, z, T_base_cam):
    """Left camera (position, forward, left, up) from a planar robot pose — same format as render_stereo()"""
    T = pose_matrix(x, y, yaw, z) @ T_base_cam
    right, down, forward = T[:3, 0], T[:3, 1], T[:3, 2]
    return T[:3, 3].copy(), forward.copy(), -right, -down


def run(cfg, record=True, out_dir="outputs", fps=8, verbose=True, pose_source="gt", yaw_correct=False,
        pos_correct=False):
    if pose_source not in POSE_SOURCES:
        raise ValueError("pose_source must be one of %s" % (POSE_SOURCES,))
    yaw_correct = (yaw_correct or pos_correct) and pose_source != "gt"   # pos_correct implies yaw_correct
    pos_correct = pos_correct and yaw_correct
    # ---- Maze and world ----
    walls = make_maze(cfg.maze_w, cfg.maze_h, cfg.seed)
    start, goal = (0, 0), farthest_cell(walls, (0, 0))        # goal = exit cell (on the outer wall)
    exit_side = maze_exit_side(walls, goal)
    goal_xy = cell_center(goal, cfg.cell) + np.array(STEP[exit_side], float) * (0.5 * cfg.cell + EXIT_OUT_M)
    segments = wall_segments(walls, cfg.maze_w, cfg.maze_h, cfg.cell)
    world = SimWorld(cfg, segments, cell_center(start, cfg.cell), goal_xy)
    if verbose:
        print("\nseed %d | start cell %s → goal cell %s | %d walls (%s) | matching %s | pose %s"
              % (cfg.seed, start, goal, len(world.wall_ids), cfg.wall_style, cfg.stereo_mode, pose_source))
        print("camera %s | depth source %s" % (cfg.camera, cfg.depth_source))
        print("focal length f = %.1f px, f·B = %.2f px·m, min measurable depth %.2f m"
              % (cfg.focal, cfg.focal * cfg.baseline, cfg.z_min))

    depth_src = make_depth_source(cfg)                         # our stereo (default) / ground truth / virtual D435i
    omap = OccupancyMap(cfg)
    omap.open_exit(goal, exit_side)                            # the robot knows the boundary, exit included
    vis = Visualizer(cfg, omap, goal_xy) if record else None

    # ---- Visual odometry (shadow / vo) ----
    # Only the start pose is taken from the simulation (the robot knows where it starts)
    vo, est = None, None
    if pose_source != "gt":
        p0, yaw0, _ = world.robot_pose()
        vo = PlanarStereoVO(cfg, (p0[0], p0[1], yaw0), base_z=p0[2], pred_gate_m=VO_PRED_GATE_M)
        est = np.array([p0[0], p0[1], yaw0])                   # estimated pose: VO + command prediction
        base_z, T_base_cam = p0[2], left_camera_extrinsic(cfg)
    # Map for VO's position correction: the driving map in vo mode; in shadow a separate map drawn with the VO pose
    vo_map = OccupancyMap(cfg) if (pose_source == "shadow" and pos_correct) else omap
    vo_ok, pose_errs, yaw_errs, vo_trace, yaw_ok, map_ok = [], [], [], [], [], []
    v_cmd, w_cmd = 0.0, 0.0

    frames, trail, depth_errs, valid_ratios, wall_valid_ratios = [], [], [], [], []
    path_world, path_cells = None, None
    collision_steps, collisions, step, replans, no_path = 0, 0, 0, 0, 0
    recover_until, was_touching = -1, False
    fallback_plans = 0                                         # replans that needed the smaller inflation
    perceive_every = int(cfg.perceive_dt * 240)
    t0 = time.time(); stereo_time = 0.0; vo_time = 0.0
    reached = False
    arrive_count = 0                                           # consecutive perception frames inside VO_STOP_TOL

    def set_wheels(v, w):
        nonlocal v_cmd, w_cmd
        v_cmd, w_cmd = v, w
        world.set_wheels(v, w)

    while step / 240 < cfg.max_sim_sec:
        gt_pos, gt_yaw, _ = world.robot_pose()                 # ground truth: control only in gt/shadow, evaluation always
        if pose_source == "vo":
            pos, yaw = np.array([est[0], est[1], base_z]), est[2]
        else:
            pos, yaw = gt_pos, gt_yaw
        if pose_source != "vo" and np.linalg.norm(goal_xy - pos[:2]) < EXIT_STOP_TOL:   # gt/shadow: stop at once
            break

        # ---- Perception & replanning ----
        if step % perceive_every == 0:
            set_wheels(0, 0)
            L, R, gt, cam, seg, L_raw = world.render_stereo(raw=True)   # L_raw: no projected pattern (for VO)
            ts = time.time(); est_depth, valid = depth_src.compute_depth(L, R, gt); stereo_time += time.time() - ts
            if vo is not None:
                ts = time.time()
                vo.set_pose(*est)                              # prediction: kept if tracking fails, checks new results
                # VO uses the image without the projected pattern (like a D435i RGB camera)
                vo_pose, q = vo.update(L_raw, est_depth, valid, time_s=step / 240)
                vo_time += time.time() - ts
                est[:] = vo_pose                               # tracked: measured from the reference frame
                corr = None
                if yaw_correct:                                # before this frame enters the map
                    yaw_err_before = float(np.degrees(wrap_angle(est[2] - gt_yaw)))   # evaluation only
                    ts = time.time()
                    corr = vo.manhattan_yaw_correction(est_depth, valid)
                    yaw_ok.append(corr["yaw_ok"])
                    if pos_correct:
                        corr.update(vo.map_position_correction(est_depth, valid, vo_map.raw_occupancy(),
                                                               (vo_map.gx0, vo_map.gy0), cfg.grid_res))
                        map_ok.append(corr["map_ok"])
                    vo_time += time.time() - ts
                    est[:] = vo.get_pose()
                    if vo_map is not omap:                     # shadow: update VO's own map
                        cam_vo = camera_from_pose(est[0], est[1], est[2], base_z, T_base_cam)
                        vo_map.update(vo_map.depth_to_points(est_depth, valid, cam_vo), cam_vo)
                if q["status"] != "initialized":
                    vo_ok.append(q["ok"])
                pose_errs.append(float(np.hypot(est[0] - gt_pos[0], est[1] - gt_pos[1])))
                yaw_errs.append(abs(np.degrees(wrap_angle(est[2] - gt_yaw))))
                vo_trace.append(dict(time_s=step / 240, gt_x=gt_pos[0], gt_y=gt_pos[1], gt_yaw=gt_yaw,
                                     est_x=est[0], est_y=est[1], est_yaw=est[2], pos_err_m=pose_errs[-1],
                                     yaw_err_deg=yaw_errs[-1],
                                     **{k: q[k] for k in ("status", "motion_source", "matches", "usable_3d",
                                                          "inliers", "inlier_ratio", "step_m", "step_yaw_deg")},
                                     **({} if corr is None else dict(yaw_err_before_corr_deg=yaw_err_before, **corr))))
                if pose_source == "vo":
                    cam = camera_from_pose(est[0], est[1], est[2], base_z, T_base_cam)
                    pos, yaw = np.array([est[0], est[1], base_z]), est[2]
            err, ratio = depth_error(est_depth, valid, gt, cfg.z_min, cfg.max_range)
            if err is not None:
                depth_errs.append(err)
            valid_ratios.append(ratio)
            wr = wall_valid_ratio(valid, gt, seg, world.wall_ids, cfg.z_min, cfg.max_range)
            if wr is not None:
                wall_valid_ratios.append(wr)
            omap.update(omap.depth_to_points(est_depth, valid, cam), cam)
            occ, blocked, cost = omap.planning_grid(pos[:2], goal_xy)
            path_cells = astar(blocked, cost, omap.to_cell(pos[:2]), omap.to_cell(goal_xy)); replans += 1
            if path_cells is None:                             # corridor closed by inflation → retry with a smaller one
                _, blocked_fb, cost_fb = omap.planning_grid(pos[:2], goal_xy, fallback=True)
                path_cells = astar(blocked_fb, cost_fb, omap.to_cell(pos[:2]), omap.to_cell(goal_xy))
                if path_cells is not None:
                    fallback_plans += 1
                    blocked = blocked_fb                       # show what was actually planned on
            if path_cells is None:
                no_path += 1
                path_world = None                              # discard the previous path if no path is found
            else:
                path_world = [omap.to_world(c) for c in path_cells]
            trail.append(pos[:2].copy())
            if record:
                frames.append(vis.compose(step / 240, trail, path_world, occ, blocked, path_cells,
                                          pos[:2], L, est_depth, valid, gt))
            if pose_source == "vo":                            # arrival, right after a VO update
                arrive_count = arrive_count + 1 if np.linalg.norm(goal_xy - pos[:2]) < VO_STOP_TOL else 0
                if arrive_count >= VO_ARRIVE_CONFIRM:
                    break

        # ---- Path following ----
        if step < recover_until:
            set_wheels(-0.2, 0)                                # recovery behavior: back up
        elif arrive_count > 0:
            set_wheels(0, 0)                                   # inside VO_STOP_TOL: hold and re-check
        elif path_world:
            dists = [np.linalg.norm(w - pos[:2]) for w in path_world]
            i0 = int(np.argmin(dists))
            tgt = next((w for w in path_world[i0:] if np.linalg.norm(w - pos[:2]) > cfg.lookahead), path_world[-1])
            d = tgt - pos[:2]
            err_yaw = (np.arctan2(d[1], d[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
            v = cfg.v_max * max(0.0, np.cos(err_yaw)) ** 6
            if pose_source == "vo":                            # slow down near the goal
                v *= float(np.clip(np.linalg.norm(goal_xy - pos[:2]) / VO_SLOW_RADIUS, 0.3, 1.0))
            set_wheels(v, np.clip(3.0 * err_yaw, -cfg.w_max, cfg.w_max))
        else:
            set_wheels(0, 0.8)                                 # no path: rotate in place and observe again
        world.step(); step += 1
        if est is not None:                                  # predict the pose until the next VO update
            est[0] += v_cmd * np.cos(est[2]) / 240
            est[1] += v_cmd * np.sin(est[2]) / 240
            est[2] = wrap_angle(est[2] + YAW_RATE_SCALE * w_cmd / 240)

        touching = world.touching_wall()
        if touching:
            collision_steps += 1
            if not was_touching:
                collisions += 1
                recover_until = step + int(0.8 * 240)
        was_touching = touching

    world.set_wheels(0, 0)
    gt_final = world.robot_pose()[0][:2]
    # success is judged by the actual position: center past the outer wall line at the exit
    line = {"W": 0.0, "E": cfg.maze_w * cfg.cell, "S": 0.0, "N": cfg.maze_h * cfg.cell}[exit_side]
    beyond = float(((gt_final[0] if exit_side in "WE" else gt_final[1]) - line) * (1 if exit_side in "EN" else -1))
    reached = beyond > EXIT_PASS_M

    # ---- Evaluation ----
    gt_walls = gt_wall_grid(omap, segments, cfg.wall_t)
    raw_occ = omap.raw_occupancy()
    ref_occ = omap.refined_occupancy() if cfg.use_wall_refine else raw_occ
    _, blocked, _ = omap.planning_grid(gt_final, goal_xy)
    metrics = {
        "seed": cfg.seed,
        "wall_style": cfg.wall_style,
        "stereo_mode": cfg.stereo_mode,
        "projector": cfg.proj_pattern if cfg.projector else None,
        "camera": cfg.camera,
        "depth_source": cfg.depth_source,
        "pose_source": pose_source,
        "reached": bool(reached),
        "goal_dist_m": float(np.linalg.norm(goal_xy - gt_final)),   # actual distance to the goal at the end
        "sim_time_s": round(step / 240, 1),
        "collisions": collisions,
        "contact_time_s": round(collision_steps / 240, 1),
        "replans": replans,
        "no_path": no_path,
        "fallback_plans": fallback_plans,
        "goal_blocked": bool(blocked[omap.to_cell(goal_xy)]),
        "depth_rel_err_median": float(np.median(depth_errs)) if depth_errs else None,
        "depth_valid_ratio": float(np.mean(valid_ratios)) if valid_ratios else None,
        "wall_valid_ratio": float(np.mean(wall_valid_ratios)) if wall_valid_ratios else None,
        "map_iou_raw": float(map_iou(omap, raw_occ, gt_walls)),
        "map_iou_refined": float(map_iou(omap, ref_occ, gt_walls)),
        "stereo_s_per_frame": stereo_time / max(replans, 1),
        "wall_time_s": round(time.time() - t0, 1),
    }
    metrics.update(exit_cell=list(goal), exit_side=exit_side, beyond_wall_m=beyond)
    if vo is not None:
        metrics.update({
            "vo_tracking_rate": float(np.mean(vo_ok)) if vo_ok else None,
            "vo_pos_err_rmse_m": float(np.sqrt(np.mean(np.square(pose_errs)))),
            "vo_pos_err_final_m": float(np.hypot(est[0] - gt_final[0], est[1] - gt_final[1])),
            "vo_pos_err_max_m": float(np.max(pose_errs)),
            "vo_yaw_err_mean_deg": float(np.mean(yaw_errs)),
            "vo_s_per_frame": vo_time / max(replans, 1),
            "yaw_correct": yaw_correct,
            "pos_correct": pos_correct,
            "yaw_corr_rate": float(np.mean(yaw_ok)) if yaw_ok else None,     # share of frames with a yaw correction
            "pos_corr_rate": float(np.mean(map_ok)) if map_ok else None,     # share of frames with a map position fix
        })
    if verbose:
        print("map IoU | raw %.3f | refined %.3f" % (metrics["map_iou_raw"], metrics["map_iou_refined"]))
        print("reached goal: %s | driving time (simulated) %.1fs | wall collisions %d (total contact time %.1fs)"
              % (reached, metrics["sim_time_s"], collisions, metrics["contact_time_s"]))
        print("replans %d | depth relative error (median) %.1f%% | depth valid ratio in range %.0f%%"
              % (replans, 100 * (metrics["depth_rel_err_median"] or 0), 100 * (metrics["depth_valid_ratio"] or 0)))
        print("exit %s%s | %.2f m beyond the outer wall line" % (goal, exit_side, beyond))
        if metrics["wall_valid_ratio"] is not None:
            print("wall pixel depth valid ratio %.0f%% (frames with a wall within 2 m)" % (100 * metrics["wall_valid_ratio"]))
        print("stereo time %.2fs/frame | total wall-clock time %.0fs" % (metrics["stereo_s_per_frame"], metrics["wall_time_s"]))
        print("no path: %d of %d replans | goal cell blocked: %s" % (no_path, replans, metrics["goal_blocked"]))
        if vo is not None:
            print("VO position error | RMSE %.2fm | final %.2fm | max %.2fm | mean yaw error %.1f° | tracking %.0f%% | %.2fs/frame"
                  % (metrics["vo_pos_err_rmse_m"], metrics["vo_pos_err_final_m"], metrics["vo_pos_err_max_m"],
                     metrics["vo_yaw_err_mean_deg"], 100 * (metrics["vo_tracking_rate"] or 0), metrics["vo_s_per_frame"]))

    # ---- Save ----
    os.makedirs(out_dir, exist_ok=True)
    tag = "seed%d_%s_%s" % (cfg.seed, cfg.wall_style, cfg.stereo_mode)
    if cfg.projector:
        tag += "_proj-%s" % cfg.proj_pattern
    if cfg.camera != "default":                                # default camera / stereo keep the previous file names
        tag += "_cam-%s" % cfg.camera
    if cfg.depth_source != "stereo":
        tag += "_depth-%s" % cfg.depth_source
    if pose_source != "gt":
        tag += "_" + pose_source                               # gt keeps the previous file names
    if yaw_correct:
        tag += "_yawcorr"
    if pos_correct:
        tag += "_poscorr"
    with open(os.path.join(out_dir, "metrics_%s.json" % tag), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    if vo_trace:                                               # per-perception VO log (shadow / vo)
        import csv
        with open(os.path.join(out_dir, "vo_trace_%s.csv" % tag), "w", newline="") as f:
            fields = list(dict.fromkeys(k for row in vo_trace for k in row))   # some keys only on some frames
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(vo_trace)
    if record and frames:
        frames += [frames[-1]] * 8
        video = os.path.join(out_dir, "stereo_nav_%s.mp4" % tag)
        imageio.mimsave(video, frames, fps=fps, macro_block_size=1)
        metrics["video"] = video
        if verbose:
            print("video saved:", video)
    return metrics


def parse_args():
    ap = argparse.ArgumentParser(description="Maze navigation with a classical stereo depth camera")
    ap.add_argument("--seed", type=int, default=Config.seed, help="maze layout")
    ap.add_argument("--max-sim-sec", type=float, default=Config.max_sim_sec, help="max driving time (simulated) [s]")
    ap.add_argument("--wall-style", choices=["noise", "plain"], default=Config.wall_style)
    ap.add_argument("--stereo-mode", choices=["single", "pyramid"], default=Config.stereo_mode,
                    help="depth matching: full search (single) / Gaussian pyramid (pyramid)")
    ap.add_argument("--pose", choices=POSE_SOURCES, default="gt",
                    help="robot pose: ground truth (gt) / drive with GT, record VO (shadow) / drive with VO (vo)")
    ap.add_argument("--yaw-correct", action="store_true",
                    help="correct VO yaw with wall directions (Manhattan axes seen at the start; --pose shadow/vo only)")
    ap.add_argument("--pos-correct", action="store_true",
                    help="correct VO position perpendicular to walls against the robot's own occupancy map (implies --yaw-correct)")
    ap.add_argument("--wall-refine", action="store_true", help="enable Canny + Hough wall refinement (ablation, off by default)")
    ap.add_argument("--projector", action="store_true", help="enable pattern projection (active stereo)")
    ap.add_argument("--pattern", choices=["bandpass", "dots", "noise", "stripes", "hstripes"],
                    default=Config.proj_pattern, help="projected pattern (use with --projector)")
    ap.add_argument("--camera", choices=tuple(CAMERA_PRESETS), default="default",
                    help="camera preset: default / RealSense D435i geometry (d435i: baseline 50 mm, FOV 87°×58°)")
    ap.add_argument("--depth-source", choices=DEPTH_SOURCES, default=Config.depth_source,
                    help="depth source: our stereo (stereo) / ground truth (gt) / virtual D435i (d435i)")
    ap.add_argument("--no-video", action="store_true", help="do not render video frames (faster, for experiments)")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--fps", type=int, default=8)
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    cfg = Config.from_camera(a.camera, seed=a.seed, max_sim_sec=a.max_sim_sec, wall_style=a.wall_style,
                             stereo_mode=a.stereo_mode, use_wall_refine=a.wall_refine,
                             projector=a.projector, proj_pattern=a.pattern, depth_source=a.depth_source)
    run(cfg, record=not a.no_video, out_dir=a.out_dir, fps=a.fps, pose_source=a.pose, yaw_correct=a.yaw_correct,
        pos_correct=a.pos_correct)

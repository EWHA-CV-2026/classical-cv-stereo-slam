"""Run multiple mazes without video and collect the metrics into one table (team member B)

Example: python -m experiments.batch_eval --seeds 1 2 3 7 --stereo-mode pyramid
         python -m experiments.batch_eval --seeds 1 2 3 7 --wall-style plain --projector --pattern bandpass
         python -m experiments.batch_eval --seeds 1 2 3 7 --camera d435i --depth-source d435i
Output: outputs/batch_<condition>.csv (projector runs get a _proj-<pattern> suffix, so passive results are not overwritten)
"""
import argparse
import csv
import os

from run_navigation import run
from stereonav.config import CAMERA_PRESETS, Config
from stereonav.depth_source import DEPTH_SOURCES

COLUMNS = ["seed", "wall_style", "stereo_mode", "projector", "camera", "depth_source", "reached", "sim_time_s", "collisions", "no_path",
           "depth_rel_err_median", "depth_valid_ratio", "wall_valid_ratio",
           "map_iou_raw", "map_iou_refined", "stereo_s_per_frame", "wall_time_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 7])
    ap.add_argument("--wall-style", choices=["noise", "plain"], default=Config.wall_style)
    ap.add_argument("--stereo-mode", choices=["single", "pyramid"], default=Config.stereo_mode)
    ap.add_argument("--wall-refine", action="store_true", help="turn on Canny + Hough wall refinement (off by default)")
    ap.add_argument("--projector", action="store_true", help="enable pattern projection (active stereo)")
    ap.add_argument("--pattern", choices=["bandpass", "dots", "noise", "stripes", "hstripes"],
                    default=Config.proj_pattern, help="projected pattern (used with --projector)")
    ap.add_argument("--camera", choices=tuple(CAMERA_PRESETS), default="default",
                    help="camera preset: default / d435i (baseline 50 mm, FOV 87x58)")
    ap.add_argument("--depth-source", choices=DEPTH_SOURCES, default=Config.depth_source,
                    help="depth: our stereo (stereo) / ground truth (gt) / virtual D435i (d435i)")
    ap.add_argument("--max-sim-sec", type=float, default=Config.max_sim_sec)
    ap.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()

    rows = []
    for seed in a.seeds:
        cfg = Config.from_camera(a.camera, seed=seed, wall_style=a.wall_style, stereo_mode=a.stereo_mode,
                                 use_wall_refine=a.wall_refine, max_sim_sec=a.max_sim_sec,
                                 projector=a.projector, proj_pattern=a.pattern, depth_source=a.depth_source)
        m = run(cfg, record=False, out_dir=a.out_dir, verbose=False)
        rows.append(m)
        print("seed %d | 도착 %s | %.1fs | 충돌 %d | 경로 없음 %d | IoU %.3f"
              % (seed, m["reached"], m["sim_time_s"], m["collisions"], m["no_path"], m["map_iou_raw"]))

    tag = "%s_%s%s%s%s%s" % (a.wall_style, a.stereo_mode,
                             "_proj-%s" % a.pattern if a.projector else "",   # same suffixes as run_navigation.py
                             "_cam-%s" % a.camera if a.camera != "default" else "",
                             "_depth-%s" % a.depth_source if a.depth_source != "stereo" else "",
                             "_refine" if a.wall_refine else "")
    path = os.path.join(a.out_dir, "batch_%s.csv" % tag)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    n = sum(r["reached"] for r in rows)
    print("성공 %d / %d → %s" % (n, len(rows), path))


if __name__ == "__main__":
    main()

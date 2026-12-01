"""Run multiple mazes without video and collect the metrics into one table (team member B)

Example: python -m experiments.batch_eval --seeds 1 2 3 7 --stereo-mode pyramid
         python -m experiments.batch_eval --seeds 1 2 3 7 --wall-style plain --projector --pattern bandpass
Output: outputs/batch_<condition>.csv (projector runs get a _proj-<pattern> suffix, so passive results are not overwritten)
"""
import argparse
import csv
import os

from run_navigation import run
from stereonav.config import Config

COLUMNS = ["seed", "wall_style", "stereo_mode", "projector", "reached", "sim_time_s", "collisions", "no_path",
           "depth_rel_err_median", "depth_valid_ratio", "wall_valid_ratio",
           "map_iou_raw", "map_iou_refined", "stereo_s_per_frame", "wall_time_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 7])
    ap.add_argument("--wall-style", choices=["noise", "plain"], default=Config.wall_style)
    ap.add_argument("--stereo-mode", choices=["single", "pyramid"], default=Config.stereo_mode)
    ap.add_argument("--no-wall-refine", action="store_true")
    ap.add_argument("--projector", action="store_true", help="enable pattern projection (active stereo)")
    ap.add_argument("--pattern", choices=["bandpass", "dots", "noise", "stripes", "hstripes"],
                    default=Config.proj_pattern, help="projected pattern (used with --projector)")
    ap.add_argument("--max-sim-sec", type=float, default=Config.max_sim_sec)
    ap.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()

    rows = []
    for seed in a.seeds:
        cfg = Config(seed=seed, wall_style=a.wall_style, stereo_mode=a.stereo_mode,
                     use_wall_refine=not a.no_wall_refine, max_sim_sec=a.max_sim_sec,
                     projector=a.projector, proj_pattern=a.pattern)
        m = run(cfg, record=False, out_dir=a.out_dir, verbose=False)
        rows.append(m)
        print("seed %d | 도착 %s | %.1fs | 충돌 %d | 경로 없음 %d | IoU %.3f"
              % (seed, m["reached"], m["sim_time_s"], m["collisions"], m["no_path"], m["map_iou_raw"]))

    tag = "%s_%s%s%s" % (a.wall_style, a.stereo_mode,
                         "_proj-%s" % a.pattern if a.projector else "",   # same suffix as run_navigation.py
                         "_norefine" if a.no_wall_refine else "")
    path = os.path.join(a.out_dir, "batch_%s.csv" % tag)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    n = sum(r["reached"] for r in rows)
    print("성공 %d / %d → %s" % (n, len(rows), path))


if __name__ == "__main__":
    main()

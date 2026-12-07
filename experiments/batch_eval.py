"""Run multiple mazes without video, save per-maze metrics, and summarize each condition (team member B)

One condition (as before):
    python -m experiments.batch_eval --seeds 0 1 2 3 4 5 6 7 8 9
    python -m experiments.batch_eval --seeds 0-9 --wall-style plain --projector --pattern bandpass
    python -m experiments.batch_eval --seeds 0-9 --pose vo --projector --pos-correct
    python -m experiments.batch_eval --seeds 0-9 --camera d435i --depth-source d435i

Several conditions at once (ablation table): every combination of the --grid values is run, the other options
are shared. Boolean keys take 0/1.
    python -m experiments.batch_eval --seeds 0-9 --pose vo --pos-correct --grid projector=0,1 wall_refine=0,1
    python -m experiments.batch_eval --seeds 0-9 --grid stereo_mode=pyramid,single wall_style=noise,plain

Output (in --out-dir, default outputs/):
    batch_<condition>.csv  one row per maze, written after every maze. Mazes already in the file are skipped, so an
                           interrupted run continues where it stopped (--rerun starts the condition over)
    summary.csv            one row per condition: success rate, mean collisions, mean time of successful runs,
                           mean map IoU, mean wall depth ratio, ... A condition run again replaces its row
"""
import argparse
import csv
import itertools
import os

import numpy as np

from run_navigation import POSE_SOURCES, run
from stereonav.config import CAMERA_PRESETS, Config
from stereonav.depth_source import DEPTH_SOURCES

PATTERNS = ["bandpass", "dots", "noise", "stripes", "hstripes"]

# Condition keys (names used by --grid) → allowed values. Booleans are written as 0/1
CONDITION_KEYS = {
    "wall_style": ["noise", "plain"],
    "stereo_mode": ["single", "pyramid"],
    "wall_refine": [0, 1],
    "projector": [0, 1],
    "pattern": PATTERNS,
    "camera": list(CAMERA_PRESETS),
    "depth_source": list(DEPTH_SOURCES),
    "pose": list(POSE_SOURCES),
    "yaw_correct": [0, 1],
    "pos_correct": [0, 1],
}
BOOL_KEYS = {"wall_refine", "projector", "yaw_correct", "pos_correct"}

COLUMNS = (["seed"] + list(CONDITION_KEYS) +
           ["reached", "beyond_wall_m", "sim_time_s", "collisions", "contact_time_s", "no_path", "fallback_plans",
            "depth_rel_err_median", "depth_valid_ratio", "wall_valid_ratio", "map_iou_raw", "map_iou_refined",
            "vo_pos_err_rmse_m", "vo_pos_err_final_m", "vo_tracking_rate", "stereo_s_per_frame", "wall_time_s"])

SUMMARY_COLUMNS = (["condition"] + list(CONDITION_KEYS) +
                   ["n", "reached", "success_rate", "collisions_mean", "sim_time_success_mean_s", "no_path_mean",
                    "fallback_plans_mean", "map_iou_raw_mean", "map_iou_refined_mean", "wall_valid_ratio_mean",
                    "depth_rel_err_median_mean", "beyond_wall_m_mean", "vo_pos_err_rmse_m_mean", "wall_time_mean_s"])


def parse_seeds(items):
    """'0-9' or '0 1 2' or '0,3,7' → [0, 1, ...]"""
    seeds = []
    for item in items:
        for part in str(item).split(","):
            if "-" in part:
                lo, hi = part.split("-")
                seeds += list(range(int(lo), int(hi) + 1))
            elif part:
                seeds.append(int(part))
    return list(dict.fromkeys(seeds))


def parse_grid(items):
    """['projector=0,1', 'stereo_mode=pyramid,single'] → {'projector': [0, 1], 'stereo_mode': [...]}"""
    grid = {}
    for item in items:
        if "=" not in item:
            raise SystemExit("--grid entries look like key=v1,v2 (got %r)" % item)
        key, values = item.split("=", 1)
        key = key.strip().replace("-", "_")
        if key not in CONDITION_KEYS:
            raise SystemExit("--grid key %r is not one of %s" % (key, ", ".join(CONDITION_KEYS)))
        vals = [v.strip() for v in values.split(",") if v.strip()]
        if key in BOOL_KEYS:
            words = {"1": 1, "true": 1, "on": 1, "yes": 1, "0": 0, "false": 0, "off": 0, "no": 0}
            if any(v.lower() not in words for v in vals):
                raise SystemExit("--grid %s takes 0/1 (got %s)" % (key, vals))
            vals = [words[v.lower()] for v in vals]
        bad = [v for v in vals if v not in CONDITION_KEYS[key]]
        if bad:
            raise SystemExit("--grid %s: %s not in %s" % (key, bad, CONDITION_KEYS[key]))
        grid[key] = vals
    return grid


def normalize(c):
    """Write the condition the way it actually runs, so equal runs get one row:
    no projector → no pattern; pos_correct → yaw_correct too (run_navigation.py does that); gt pose → no VO corrections"""
    c = dict(c)
    if not c["projector"]:
        c["pattern"] = ""
    if c["pose"] == "gt":
        c["yaw_correct"] = c["pos_correct"] = 0
    elif c["pos_correct"]:
        c["yaw_correct"] = 1
    return c


def condition_tag(c):
    """File-name tag; the first parts match run_navigation.py so files are easy to pair"""
    tag = "%s_%s" % (c["wall_style"], c["stereo_mode"])
    if c["projector"]:
        tag += "_proj-%s" % c["pattern"]
    if c["camera"] != "default":
        tag += "_cam-%s" % c["camera"]
    if c["depth_source"] != "stereo":
        tag += "_depth-%s" % c["depth_source"]
    if c["pose"] != "gt":
        tag += "_" + c["pose"]
    if c["yaw_correct"]:
        tag += "_yawcorr"
    if c["pos_correct"]:
        tag += "_poscorr"
    if c["wall_refine"]:
        tag += "_refine"
    return tag


def run_one(c, seed, max_sim_sec, out_dir):
    cfg = Config.from_camera(c["camera"], seed=seed, wall_style=c["wall_style"], stereo_mode=c["stereo_mode"],
                             use_wall_refine=bool(c["wall_refine"]), max_sim_sec=max_sim_sec,
                             projector=bool(c["projector"]), proj_pattern=c["pattern"] or Config.proj_pattern,
                             depth_source=c["depth_source"])
    m = run(cfg, record=False, out_dir=out_dir, verbose=False, pose_source=c["pose"],
            yaw_correct=bool(c["yaw_correct"]), pos_correct=bool(c["pos_correct"]))
    row = {k: m.get(k) for k in COLUMNS}
    row.update(seed=seed, **c)                                 # the condition as requested, not as run() renamed it
    return row


def to_number(v):
    if v in (None, "", "None", "nan"):
        return None
    if v in (True, "True"):
        return 1.0
    if v in (False, "False"):
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def mean_of(rows, key, where=None):
    vals = [to_number(r.get(key)) for r in rows if where is None or where(r)]
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def summarize(tag, c, rows):
    ok = lambda r: to_number(r["reached"]) == 1.0
    n, reached = len(rows), sum(ok(r) for r in rows)
    s = dict(condition=tag, **c, n=n, reached=reached, success_rate=round(reached / n, 4) if n else None)
    s.update(collisions_mean=mean_of(rows, "collisions"),
             sim_time_success_mean_s=mean_of(rows, "sim_time_s", ok),
             no_path_mean=mean_of(rows, "no_path"),
             fallback_plans_mean=mean_of(rows, "fallback_plans"),
             map_iou_raw_mean=mean_of(rows, "map_iou_raw"),
             map_iou_refined_mean=mean_of(rows, "map_iou_refined"),
             wall_valid_ratio_mean=mean_of(rows, "wall_valid_ratio"),
             depth_rel_err_median_mean=mean_of(rows, "depth_rel_err_median"),
             beyond_wall_m_mean=mean_of(rows, "beyond_wall_m"),
             vo_pos_err_rmse_m_mean=mean_of(rows, "vo_pos_err_rmse_m"),
             wall_time_mean_s=mean_of(rows, "wall_time_s"))
    return s


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, columns, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)                                      # never leave a half-written file behind


def fmt(v, spec):
    return "-" if v is None else spec % v


def print_summary(s):
    print("  → success %d/%d (%s) | mean collisions %s | mean time (successful runs) %s | no path %s | map IoU %s / %s | wall valid %s%s"
          % (s["reached"], s["n"], fmt(None if s["success_rate"] is None else 100 * s["success_rate"], "%.0f%%"),
             fmt(s["collisions_mean"], "%.1f"), fmt(s["sim_time_success_mean_s"], "%.1fs"),
             fmt(s["no_path_mean"], "%.1f"), fmt(s["map_iou_raw_mean"], "%.3f"), fmt(s["map_iou_refined_mean"], "%.3f"),
             fmt(None if s["wall_valid_ratio_mean"] is None else 100 * s["wall_valid_ratio_mean"], "%.0f%%"),
             "" if s["vo_pos_err_rmse_m_mean"] is None else " | VO position error %.2fm" % s["vo_pos_err_rmse_m_mean"]))


def main():
    ap = argparse.ArgumentParser(description="Batch evaluation over mazes + per-condition summary (summary.csv)")
    ap.add_argument("--seeds", nargs="+", default=["1", "2", "3", "7"], help="e.g. 0-9, or 0 1 2, or 0,3,7")
    ap.add_argument("--wall-style", choices=CONDITION_KEYS["wall_style"], default=Config.wall_style)
    ap.add_argument("--stereo-mode", choices=CONDITION_KEYS["stereo_mode"], default=Config.stereo_mode)
    ap.add_argument("--wall-refine", action="store_true", help="turn on Canny + Hough wall refinement (off by default)")
    ap.add_argument("--projector", action="store_true", help="enable pattern projection (active stereo)")
    ap.add_argument("--pattern", choices=PATTERNS, default=Config.proj_pattern,
                    help="projected pattern (used with --projector)")
    ap.add_argument("--camera", choices=tuple(CAMERA_PRESETS), default="default",
                    help="camera preset: default / d435i (baseline 50 mm, FOV 87x58)")
    ap.add_argument("--depth-source", choices=DEPTH_SOURCES, default=Config.depth_source,
                    help="depth: our stereo (stereo) / ground truth (gt) / virtual D435i (d435i)")
    ap.add_argument("--pose", choices=POSE_SOURCES, default="gt",
                    help="robot pose: ground truth (gt) / GT + VO logged (shadow) / VO (vo)")
    ap.add_argument("--yaw-correct", action="store_true", help="VO yaw correction from wall angles (shadow/vo)")
    ap.add_argument("--pos-correct", action="store_true", help="VO position correction from the map (includes yaw)")
    ap.add_argument("--grid", nargs="+", default=[], metavar="KEY=V1,V2",
                    help="run every combination; keys: " + ", ".join(CONDITION_KEYS))
    ap.add_argument("--max-sim-sec", type=float, default=Config.max_sim_sec)
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--rerun", action="store_true", help="ignore mazes already saved for a condition and run them again")
    a = ap.parse_args()

    seeds = parse_seeds(a.seeds)
    base = dict(wall_style=a.wall_style, stereo_mode=a.stereo_mode, wall_refine=int(a.wall_refine),
                projector=int(a.projector), pattern=a.pattern, camera=a.camera, depth_source=a.depth_source,
                pose=a.pose, yaw_correct=int(a.yaw_correct), pos_correct=int(a.pos_correct))
    grid = parse_grid(a.grid)
    keys = list(grid)
    combos = [{**base, **dict(zip(keys, combo))} for combo in itertools.product(*grid.values())] if keys else [base]
    conditions = list({condition_tag(c): c for c in map(normalize, combos)}.values())   # drop duplicates, keep order

    os.makedirs(a.out_dir, exist_ok=True)
    summary_path = os.path.join(a.out_dir, "summary.csv")
    print("%d conditions × %d mazes → %s" % (len(conditions), len(seeds), summary_path))

    for i, c in enumerate(conditions, 1):
        tag = condition_tag(c)
        path = os.path.join(a.out_dir, "batch_%s.csv" % tag)
        done = {} if a.rerun else {int(r["seed"]): r for r in read_csv(path)}
        print("\n[%d/%d] %s%s" % (i, len(conditions), tag,
                                 " (skipping %d mazes already saved)" % len(set(done) & set(seeds)) if done else ""))
        for seed in seeds:
            if seed in done:
                continue
            row = run_one(c, seed, a.max_sim_sec, a.out_dir)
            done[seed] = row
            write_csv(path, COLUMNS, [done[k] for k in sorted(done)])       # saved after every maze
            print("  seed %d | success %s | %.1fs | collisions %d | no path %d | IoU %.3f"
                  % (seed, row["reached"], row["sim_time_s"], row["collisions"], row["no_path"], row["map_iou_raw"]))

        rows = [done[s] for s in seeds if s in done]                          # summarize the requested seeds only
        s = summarize(tag, c, rows)
        print_summary(s)
        summary = [r for r in read_csv(summary_path) if r["condition"] != tag] + [s]
        write_csv(summary_path, SUMMARY_COLUMNS, summary)

    print("\nsummary → %s" % summary_path)


if __name__ == "__main__":
    main()

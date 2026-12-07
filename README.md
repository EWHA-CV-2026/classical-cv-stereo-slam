# Depth Camera & SLAM with Classical CV

We build a stereo depth camera from two cameras and classical computer-vision techniques only,
then use it to map a PyBullet maze and drive to a goal without LiDAR.

The robot does not know the maze layout; it only knows the goal coordinates. Every 0.25 s it computes depth
from the left/right camera images, fills an occupancy map with that depth, and replans its path with A*
while driving. Ground-truth depth and ground-truth walls are used for evaluation only.

## Pipeline and Course Techniques

| Step | Course technique | File |
| --- | --- | --- |
| Noise suppression before matching | Gaussian smoothing | `stereo.py` |
| Left/right correspondence | Cross-correlation (normalized NCC), neighborhood operations (box filter) | `stereo.py` |
| Fast correspondence search | Image sampling, Gaussian pyramid (coarse-to-fine), image warping (remap) | `stereo.py` |
| Depth denoising | Median filter | `stereo.py` |
| Active stereo: projected pattern for textureless walls | Point operations (intensity addition, 1/z² falloff), image warping (remap) | `projector.py` |
| Pattern design | Fourier transform (power spectrum, band-pass filtering, autocorrelation via Wiener–Khinchin) | `projector.py`, `experiments/pattern_design.py` |
| Depth → 3D points → map | Projective transform (camera matrix), coordinate transforms | `mapping.py` |
| Obstacle inflation | Neighborhood operations (dilation) | `mapping.py` |
| Robot pose estimation | SIFT, RANSAC, transform estimation | `vo.py` |

## Project Structure

| File | Role | Owner |
| --- | --- | --- |
| `run_navigation.py` | Main entry point: maze generation → driving loop → evaluation → save video & metrics | Shared |
| `stereonav/config.py` | All settings with descriptions | Shared |
| `stereonav/maze.py` | Maze generation (used only for world building and evaluation) | Shared |
| `stereonav/world.py` | PyBullet world, Husky robot, stereo cameras, wall style switching, wheel control | Shared |
| `stereonav/stereo.py` | Stereo depth computation (single / Gaussian pyramid) | Ahhyeon |
| `stereonav/projector.py` | Pattern projector (active stereo) and candidate patterns incl. Fourier-designed band-pass | Ahhyeon |
| `stereonav/depth_source.py` | Depth source switch: our stereo / ground truth / virtual D435i (spec-based error model) | Ahhyeon |
| `stereonav/mapping.py` | Occupancy map (obstacle/free counts, planning grid) | Gaeun |
| `stereonav/planner.py` | A* path planning | Gaeun |
| `stereonav/vo.py` | Visual odometry | Yujin |
| `stereonav/evaluation.py` | Evaluation metrics (depth error, valid ratio, wall valid ratio, map IoU) | Shared |
| `stereonav/visualization.py` | Result video frame composition | Shared |
| `experiments/depth_check.py` | Compare single/pyramid × textured/plain walls on one frame | Ahhyeon |
| `experiments/pattern_design.py` | Fourier analysis of candidate patterns + depth over 100 viewpoints (passive vs projected) | Ahhyeon |
| `experiments/depth_vs_distance.py` | Depth error vs distance compared with the stereo error theory Δz ≈ z²/(f·B)·Δd (passive vs projected, `--camera d435i` adds the virtual D435i spec line) | Ahhyeon |
| `experiments/depth_filter_ablation.py` | Turn the stereo filters off one at a time: holes, wrong depths, fake obstacle points, driving | Ahhyeon |
| `experiments/d435i_compare.py` | Compare our simulated stereo camera with the RealSense D435i spec (uses depth_vs_distance.csv) | Ahhyeon |
| `experiments/batch_eval.py` | Run multiple mazes (and condition grids) without video; per-maze CSV + per-condition `summary.csv` | Gaeun |

## Setup (Windows, Anaconda) — first time only

### 1. Open Anaconda Prompt

Search for **"Anaconda Prompt"** in the Start menu and open it. Use this prompt rather than a regular
PowerShell window so that `conda` commands work out of the box.

### 2. Create the project environment

Run these one at a time:

```bat
cd path\to\stereonav_project
conda create -n stereonav --override-channels -c conda-forge python=3.11 pybullet -y
conda activate stereonav
pip install -r requirements.txt
python -c "import pybullet, cv2, imageio; print('ok')"
```

- `--override-channels -c conda-forge` tells conda to download only from conda-forge instead of the default
  Anaconda channel. The Windows build of pybullet is on conda-forge, so this is required.
- When the prompt prefix changes from `(base)` to `(stereonav)`, the environment is active.
- If the last line prints `ok`, the setup succeeded.

### 3. Quick driving test

In the same prompt:

```bat
python run_navigation.py --seed 1 --no-video --max-sim-sec 60
```

### 4. Connect VS Code

Press `Ctrl + Shift + P` → **Python: Select Interpreter** → choose **stereonav (conda)**.
If it is not in the list, restart VS Code and it will appear.

### 5. Enable conda in the VS Code terminal (PowerShell)

The VS Code terminal on Windows is PowerShell, which does not know `conda` by default.
Without this step, `python` may point to a different Python installation that has none of the packages.

1. In **Anaconda Prompt**, run:

   ```bat
   conda init powershell
   ```

2. In the **VS Code terminal**, allow PowerShell to run the conda startup script (press `Y` if asked):

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```

3. Quit VS Code completely and reopen it.

4. Open a new terminal. It should start with `(base)`. Activate the environment and check which Python is used:

   ```powershell
   conda activate stereonav
   python -c "import sys; print(sys.executable)"
   ```

   The output should end with `anaconda3\envs\stereonav\python.exe`.

## Running (every time)

1. Activate the environment first, in either **Anaconda Prompt** or the **VS Code terminal**. Check that the prompt starts with `(stereonav)`.

   ```bat
   conda activate stereonav
   cd path\to\stereonav_project
   ```

2. In VS Code, make sure the interpreter is set to **stereonav** (`Ctrl + Shift + P` → **Python: Select Interpreter**).

3. Run:

   ```bash
   # Single run (saves video + metrics to outputs/)
   python run_navigation.py --seed 1
   python run_navigation.py --seed 1 --stereo-mode single     # full-search matching (slow)
   python run_navigation.py --seed 1 --wall-style plain       # plain (textureless) walls
   python run_navigation.py --seed 3 --no-video               # metrics only (fast)
   python run_navigation.py --seed 1 --max-sim-sec 60         # limit simulated driving time
   python run_navigation.py --seed 1 --wall-style plain --projector                  # active stereo (band-pass pattern)
   python run_navigation.py --seed 1 --wall-style plain --projector --pattern dots   # other patterns: dots/noise/stripes/hstripes
   python run_navigation.py --seed 1 --camera d435i                                  # D435i geometry (baseline 50 mm, FOV 87°×58°)
   python run_navigation.py --seed 1 --camera d435i --depth-source d435i             # depth: stereo (ours, default) / gt / d435i (virtual)

   # Experiments
   python -m experiments.depth_check --seed 1                 # depth check table + depth_check.png
   python -m experiments.batch_eval --seeds 0-9               # multiple mazes → batch_*.csv + summary.csv (success rate, collisions, IoU, ...)
   python -m experiments.batch_eval --seeds 0-9 --pose vo --projector --pos-correct   # VO driving, the team's main condition
   python -m experiments.batch_eval --seeds 0-9 --pose vo --pos-correct --grid projector=0,1   # ablation: every combination → one summary.csv
   python -m experiments.batch_eval --seeds 1 2 3 7 --wall-style plain --projector   # plain walls with pattern projection → batch_plain_pyramid_proj-bandpass.csv
   python -m experiments.pattern_design --seed 1 --walls plain noise   # pattern spectra + depth table → pattern_*.png/csv
   python -m experiments.depth_vs_distance --seeds 1 2 3 --views 60    # error vs distance vs theory → depth_vs_distance.png/csv
   python -m experiments.depth_filter_ablation --seeds 1 2 3 --views 60 --drive-seeds 1 2   # filter ablation → depth_filter_ablation*.png/csv
   python -m experiments.d435i_compare                         # D435i spec comparison (run depth_vs_distance first)
   python -m experiments.depth_vs_distance --seeds 1 2 3 --views 60 --camera d435i   # D435i camera + virtual D435i spec line → depth_vs_distance_cam-d435i.png/csv
   ```

Other settings can be changed via the defaults in `stereonav/config.py`.

## Reproducing the Report Tables

All commands run from the project root with the `stereonav` environment active.

**Before you start**
- **Run time.** One maze takes about 1–6 minutes, so a 50-maze condition takes several hours.
- **Resuming.** `batch_eval` saves a row after every maze and skips mazes already saved for that condition. A stopped run
  continues with the same command. Add `--rerun` to start a condition over.
- **One simulation at a time per `TEMP` folder.** Every run writes the wall texture to `%TEMP%\stereonav_tex\noise.png`.
  To run several processes in parallel, give each process its own `TEMP`/`TMP` folder *and* its own `--out-dir`,
  then merge the `batch_*.csv` files.
- **Where the numbers are.** Each `--out-dir` gets one `batch_<condition>.csv` per condition (one row per maze) and a
  `summary.csv` (one row per condition). Table columns map to these fields:

| Table column | `summary.csv` field (`batch_*.csv` field) |
| --- | --- |
| Depth error | `depth_rel_err_median_mean` |
| Wall valid | `wall_valid_ratio_mean` |
| VO tracking | mean of `vo_tracking_rate` in `batch_*.csv` |
| Pose RMSE | `vo_pos_err_rmse_m_mean` |
| Map IoU | `map_iou_raw_mean` |
| Reached / Success | `reached`, `success_rate` |
| Collisions | `collisions_mean` |
| Time | `sim_time_success_mean_s` (successful runs only) |

### Table 1: virtual D435i comparison with VO poses

Mazes 0–49, 240 s limit, VO with yaw and position correction (`--pos-correct` includes yaw correction).
All six rows end up in `outputs/table1/summary.csv`.

```bash
python -m experiments.batch_eval --seeds 0-49 --wall-style noise --pose vo --pos-correct --grid projector=0,1 --out-dir outputs/table1   # ours, textured, projector off / on
python -m experiments.batch_eval --seeds 0-49 --wall-style plain --pose vo --pos-correct --grid projector=0,1 --out-dir outputs/table1   # ours, plain, projector off / on
python -m experiments.batch_eval --seeds 0-49 --wall-style noise --pose vo --pos-correct --camera d435i --depth-source d435i --out-dir outputs/table1   # virtual D435i, textured
python -m experiments.batch_eval --seeds 0-49 --wall-style plain --pose vo --pos-correct --camera d435i --depth-source d435i --out-dir outputs/table1   # virtual D435i, plain
```

### Table 2: depth sources with the ground-truth pose

Mazes 0–49, ground-truth pose (the default). The main columns use the D435i camera (`--camera d435i`: 5 cm baseline,
87°×58°); the *15 cm* Map IoU column repeats the same runs with the default camera.

```bash
# 5 cm (D435i camera)
python -m experiments.batch_eval --seeds 0-49 --camera d435i --grid wall_style=noise,plain projector=0,1 --out-dir outputs/table2_5cm   # ours: 4 rows
python -m experiments.batch_eval --seeds 0-49 --camera d435i --depth-source gt --out-dir outputs/table2_5cm                            # ground truth
python -m experiments.batch_eval --seeds 0-49 --camera d435i --depth-source d435i --out-dir outputs/table2_5cm                         # virtual D435i

# 15 cm (default camera): Map IoU column only
python -m experiments.batch_eval --seeds 0-49 --grid wall_style=noise,plain projector=0,1 --out-dir outputs/table2_15cm
python -m experiments.batch_eval --seeds 0-49 --depth-source gt --out-dir outputs/table2_15cm
python -m experiments.batch_eval --seeds 0-49 --depth-source d435i --out-dir outputs/table2_15cm
```

### Table 3: ground-truth pose vs VO pose

Our stereo depth, default camera (15 cm), textured walls, projector on, mazes 0–49. Both rows are already produced
by Tables 1 and 2:

| Row | Run |
| --- | --- |
| VO | Table 1, `outputs/table1/`, condition `noise_pyramid_proj-bandpass_vo_yawcorr_poscorr` |
| GT | Table 2 (15 cm), `outputs/table2_15cm/`, condition `noise_pyramid_proj-bandpass` |

To run them on their own:

```bash
python -m experiments.batch_eval --seeds 0-49 --projector --pose vo --pos-correct --out-dir outputs/table3   # VO
python -m experiments.batch_eval --seeds 0-49 --projector --out-dir outputs/table3                          # GT pose (the default)
```

### Fig. 5: wall-based pose correction

Our stereo depth, default camera, textured walls, projector on, VO driving, mazes 0–49.

```bash
python -m experiments.batch_eval --seeds 0-49 --projector --pose vo --out-dir outputs/fig5                 # no correction
python -m experiments.batch_eval --seeds 0-49 --projector --pose vo --yaw-correct --out-dir outputs/fig5   # yaw correction
python -m experiments.batch_eval --seeds 0-49 --projector --pose vo --pos-correct --out-dir outputs/fig5   # yaw + position correction
```

Position error at every perception step is `pos_err_m` in `vo_trace_<tag>.csv`; travel distance follows from the
ground-truth positions `gt_x`, `gt_y` in the same file.

### Table 4: localization ablation and the turn-rate scale k_ω

Table 4 has no reproduction command. It was produced by editing the code directly between runs: switching off VO
updates, position correction or yaw correction in the driving loop of `run_navigation.py`, and setting the turn-rate
scale k_ω (`YAW_RATE_SCALE` in `run_navigation.py`, default 0.4) to 0.3 or 0.5. All runs use our stereo depth, the
default camera, textured walls with the projector on, and mazes 0–49.

### Table 5 and Fig. 3: projected patterns

100 viewpoints (every cell of maze 1 × 4 directions), ground-truth pose, default camera. Prints the table and saves
`pattern_spectra.png` (Fig. 3), `pattern_depth.png` and `pattern_depth.csv` (`stripes` = vertical, `hstripes` = horizontal).

```bash
python -m experiments.pattern_design --seed 1 --walls plain noise
```

### Fig. 4: depth error vs distance (D435i geometry)

Mazes 1–3, 60 random viewpoints each, D435i camera (5 cm baseline), distances up to 4 m in 0.2 m bins. Saves
`depth_vs_distance_cam-d435i.png` and `depth_vs_distance_cam-d435i.csv`.

```bash
python -m experiments.depth_vs_distance --seeds 1 2 3 --views 60 --camera d435i
```

## Outputs

`run_navigation.py` saves its results in the `outputs/` folder **under the folder you run it from** (change it with
`--out-dir`). Run it from the project root to get `stereonav_project/outputs/`. The last line of the console output
shows the saved video path.

Every file name starts from the same tag, `seed<N>_<wall>_<matching>`, and options add suffixes in this order:

| Option | Suffix |
| --- | --- |
| `--projector` | `_proj-<pattern>` |
| `--camera d435i` | `_cam-d435i` |
| `--depth-source gt` / `d435i` | `_depth-gt` / `_depth-d435i` |
| `--pose shadow` / `vo` | `_shadow` / `_vo` |
| `--yaw-correct` | `_yawcorr` |
| `--pos-correct` | `_yawcorr_poscorr` |

For example, `python run_navigation.py --seed 1 --projector --pose vo --pos-correct` saves
`outputs/metrics_seed1_noise_pyramid_proj-bandpass_vo_yawcorr_poscorr.json`.

- `metrics_<tag>.json`: metrics for one run
- `vo_trace_<tag>.csv`: estimated vs ground-truth pose at every perception step (`--pose shadow` / `vo` only)
- `stereo_nav_<tag>.mp4`: result video (not saved with `--no-video`)
  - Left: actual world (for viewing only); yellow line is the current planned path, red line is the actual trajectory
  - Middle: map built by the robot from stereo (gray = unobserved, white = observed free, black = detected wall, pink = inflated area)
  - Right: left camera / computed depth (black = no depth) / ground-truth depth (evaluation only)

| Metric | Meaning |
| --- | --- |
| `reached` / `sim_time_s` / `collisions` | Goal reached / simulated time [s] / number of wall collisions |
| `no_path` | Number of replans where A* found no path |
| `depth_rel_err_median` | Median relative depth error during driving |
| `depth_valid_ratio` / `wall_valid_ratio` | Depth valid ratio for pixels at 0.2–2 m / for wall pixels only |
| `map_iou_raw` | Map IoU against ground-truth walls |
| `stereo_s_per_frame` | Depth computation time per frame |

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
| Recovering broken wall lines | Canny edge detector, Hough transform | `mapping.py` |
| Obstacle inflation | Neighborhood operations (dilation) | `mapping.py` |
| Robot pose estimation (planned) | SIFT, RANSAC, transform estimation | `vo.py` |

## Project Structure

| File | Role | Owner |
| --- | --- | --- |
| `run_navigation.py` | Main entry point: maze generation → driving loop → evaluation → save video & metrics | Shared |
| `stereonav/config.py` | All settings with descriptions | Shared |
| `stereonav/maze.py` | Maze generation (used only for world building and evaluation) | Shared |
| `stereonav/world.py` | PyBullet world, Husky robot, stereo cameras, wall style switching, wheel control | Shared |
| `stereonav/stereo.py` | Stereo depth computation (single / Gaussian pyramid) | A |
| `stereonav/projector.py` | Pattern projector (active stereo) and candidate patterns incl. Fourier-designed band-pass | A |
| `stereonav/depth_source.py` | Depth source switch: our stereo / ground truth / virtual D435i (spec-based error model) | A |
| `stereonav/mapping.py` | Occupancy map (obstacle/free counts, Canny + Hough wall refinement, planning grid) | B |
| `stereonav/planner.py` | A* path planning | B |
| `stereonav/vo.py` | Visual odometry (planned) | C |
| `stereonav/evaluation.py` | Evaluation metrics (depth error, valid ratio, wall valid ratio, map IoU) | Shared |
| `stereonav/visualization.py` | Result video frame composition | Shared |
| `experiments/depth_check.py` | Compare single/pyramid × textured/plain walls on one frame | A |
| `experiments/pattern_design.py` | Fourier analysis of candidate patterns + depth over 100 viewpoints (passive vs projected) | A |
| `experiments/depth_vs_distance.py` | Depth error vs distance compared with the stereo error theory Δz ≈ z²/(f·B)·Δd (passive vs projected, `--camera d435i` adds the virtual D435i spec line) | A |
| `experiments/depth_filter_ablation.py` | Turn the stereo filters off one at a time: holes, wrong depths, fake obstacle points, driving | A |
| `experiments/d435i_compare.py` | Compare our simulated stereo camera with the RealSense D435i spec (uses depth_vs_distance.csv) | A |
| `experiments/batch_eval.py` | Run multiple mazes (and condition grids) without video; per-maze CSV + per-condition `summary.csv` | B |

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
   python run_navigation.py --seed 1 --wall-refine            # enable Canny + Hough wall refinement (off by default)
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
   python -m experiments.batch_eval --seeds 0-9 --pose vo --pos-correct --grid projector=0,1 wall_refine=0,1   # ablation: every combination → one summary.csv
   python -m experiments.batch_eval --seeds 1 2 3 7 --wall-style plain --projector   # same, with pattern projection → batch_*_proj-bandpass.csv
   python -m experiments.batch_eval --seeds 1 2 3 7 --camera d435i --depth-source d435i   # experiment 1 conditions → batch_*_cam-d435i_depth-d435i.csv
   python -m experiments.pattern_design --seed 1 --walls plain noise   # pattern spectra + depth table → pattern_*.png/csv
   python -m experiments.depth_vs_distance --seeds 1 2 3 --views 60    # error vs distance vs theory → depth_vs_distance.png/csv
   python -m experiments.depth_vs_distance --seeds 1 2 3 --views 60 --camera d435i   # experiment 1: D435i camera + virtual D435i spec line → depth_vs_distance_cam-d435i.png/csv
   python -m experiments.depth_filter_ablation --seeds 1 2 3 --views 60 --drive-seeds 1 2   # filter ablation → depth_filter_ablation*.png/csv
   python -m experiments.d435i_compare                         # D435i spec comparison (run depth_vs_distance first)
   ```

Other settings can be changed via the defaults in `stereonav/config.py`.

### Google Colab

```python
!git clone https://github.com/<organization>/<repository>.git
%cd <repository>
!pip install -q -r requirements.txt
!python run_navigation.py --seed 1

from base64 import b64encode
from IPython.display import HTML
mp4 = open("outputs/stereo_nav_seed1_noise_pyramid.mp4", "rb").read()
HTML('<video width=900 controls loop><source src="data:video/mp4;base64,%s" type="video/mp4"></video>' % b64encode(mp4).decode())
```

## Outputs

- `outputs/metrics_seed<N>_<wall>_<matching>.json`: metrics for one run
- `outputs/stereo_nav_seed<N>_<wall>_<matching>.mp4`: result video
  - Left: actual world (for viewing only); yellow line is the current planned path, red line is the actual trajectory
  - Middle: map built by the robot from stereo (gray = unobserved, white = observed free, black = detected wall, pink = inflated area)
  - Right: left camera / computed depth (black = no depth) / ground-truth depth (evaluation only)

| Metric | Meaning |
| --- | --- |
| `reached` / `sim_time_s` / `collisions` | Goal reached / simulated time [s] / number of wall collisions |
| `no_path` | Number of replans where A* found no path |
| `depth_rel_err_median` | Median relative depth error during driving |
| `depth_valid_ratio` / `wall_valid_ratio` | Depth valid ratio for pixels at 0.2–2 m / for wall pixels only |
| `map_iou_raw` / `map_iou_refined` | Map IoU against ground-truth walls (before / after Hough refinement) |
| `stereo_s_per_frame` | Depth computation time per frame |

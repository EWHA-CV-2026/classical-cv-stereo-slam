"""All settings. For experiments, override them with run_navigation.py command-line options or edit the defaults here"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Config:
    # ---- Maze ----
    seed: int = 1
    maze_w: int = 5
    maze_h: int = 5
    cell: float = 1.0            # size of one maze cell [m]
    wall_h: float = 0.5          # wall height [m]
    wall_t: float = 0.06         # wall thickness [m]
    wall_style: str = "noise"    # "noise" (textured walls) / "plain" (plain walls: a condition where passive stereo fails)
    robot_scale: float = 0.5     # Husky size scale

    # ---- Stereo camera ----
    cam_w: int = 320
    cam_h: int = 240
    cam_fov: float = 70.0        # vertical field of view [deg] (about 86° horizontal)
    cam_near: float = 0.05
    cam_far: float = 15.0
    baseline: float = 0.15       # distance between cameras [m]
    max_disp: int = 128          # maximum disparity to search [px] → minimum measurable depth = f·B / max_disp
    ncc_win: int = 9             # matching window size [px]
    ncc_min: float = 0.75        # discard matching scores below this
    tex_min: float = 60.0        # discard if horizontal intensity variation in the window (mean of Ix²) is below this
    lr_tol: float = 1.0          # tolerance for the left-right consistency check [px]
    max_range: float = 2.0       # only depths up to this distance are added to the map [m]

    # ---- Matching mode (team member A, 11/26) ----
    # stereo_mode   "single": full search over disparity 0~max_disp at full resolution (original, slow)
    #               "pyramid": Gaussian pyramid coarse-to-fine (about 6x faster, similar accuracy)
    # pyr_levels    how many times to halve the image. 1 means a coarse search at 160×120 (2 or more is untested)
    # coarse_win    matching window at low resolution [px]. Smaller than the original (9) since the image is smaller
    # coarse_fill   range for filling failed low-resolution pixels from neighboring values [px] (0 disables)
    #               disabled by default (12/1, was 7): the fill takes the nearest neighbor depth and the left-right
    #               check runs only at low resolution, so far walls next to near walls came out up to ~40% too close
    #               → fake walls blocked the path (10 mazes: 7/10 → 10/10 reached when disabled, B's analysis)
    #               cost of disabling: fewer depths very close to a wall (0.3 m: 14% → 7% valid)
    # search_r      range to re-check at full resolution: 2·d_coarse ± search_r [px]
    #               larger is slower; smaller misses more pixels
    # smooth_sigma  Gaussian smoothing σ before matching [px] (0 disables). Use 0.8~1.0 for noise experiments
    # noise_std     (experimental) Gaussian noise σ added to images [intensity] (0 disables)
    #               simulated images are too clean, so this is used as the "noisy image" condition for the D435i comparison
    stereo_mode: str = "pyramid"
    pyr_levels: int = 1
    coarse_win: int = 5
    coarse_fill: int = 0
    search_r: int = 3
    smooth_sigma: float = 0.0
    noise_std: float = 0.0

    # ---- Pattern projector / active stereo (team member A, 11/29) — see stereonav/projector.py ----
    # projector        False: passive stereo (original) / True: add a projected pattern to both camera images
    # proj_pattern     "bandpass" (Fourier-designed) / "dots" / "noise" / "stripes" / "hstripes"
    # proj_gain        brightness added by a fully lit pattern pixel at proj_ref_dist [intensity, 0~255]
    # proj_ref_dist    closer than this the pattern does not get brighter; farther it falls off as 1/z² [m]
    # proj_dot_density fraction of projector pixels that are dots for the "dots" pattern
    projector: bool = False
    proj_pattern: str = "bandpass"
    proj_gain: float = 80.0
    proj_ref_dist: float = 1.0
    proj_dot_density: float = 0.15

    # ---- Depth source / camera preset (team member A, 12/2) — see stereonav/depth_source.py ----
    # camera            "default" (settings above) / "d435i" (RealSense D435i geometry, see CAMERA_PRESETS below)
    #                   set it with Config.from_camera(name, ...) so the preset values are applied
    # depth_source      "stereo" (our stereo matcher) / "gt" (simulator depth, upper bound) / "d435i" (virtual D435i)
    # d435i_min_z/max_z valid range of the virtual D435i [m] (spec: min-Z 0.28 m at 1280×720, ideal range 0.3~3 m)
    # d435i_rel_err_2m  relative depth error std at 2 m (spec: < 2%); grows with z² like any stereo camera
    # d435i_noise_px    blur of the noise field [px] (0 = independent per pixel)
    camera: str = "default"
    depth_source: str = "stereo"
    d435i_min_z: float = 0.28
    d435i_max_z: float = 3.0
    d435i_rel_err_2m: float = 0.02
    d435i_noise_px: float = 0.0

    # ---- Map ----
    grid_res: float = 0.05       # size of one map cell [m]
    map_margin: float = 0.5      # margin outside the maze [m]
    pts_per_cell: int = 15       # one obstacle vote when this many points land in a cell within one frame
    hit_thresh: int = 2          # a cell is an obstacle once it has this many obstacle votes
    hit_max: int = 4             # cap on obstacle votes (so free-space observations can clear them)

    # ---- Wall line refinement (Canny + Hough) ----
    # Off by default (12/3). Canny finds both sides of a wall blob, so every wall became two parallel lines drawn next
    # to it: map IoU 0.66 → 0.47 with the real-thickness GT. Driving (10 exit mazes, VO + projector) was the same with
    # it on or off (10/10 both); the corridor that closed only moved from one maze to another (seed 0 on, seed 8 off),
    # and the inflation fallback in planning_grid fixes both. Turn on with --wall-refine for the ablation
    use_wall_refine: bool = False
    hough_thresh: int = 15       # Hough voting threshold
    min_line_len: float = 0.30   # ignore segments shorter than this [m]
    max_line_gap: float = 0.25   # join gaps shorter than this [m]
    angle_tol: float = 10.0      # only lines within this angle of horizontal/vertical count as walls [deg]

    # ---- Path planning ----
    inflate: float = 0.28        # obstacle inflation radius [m]
    inflate_fallback: float = 0.20   # no path with `inflate` → plan once more with this radius. With VO the same wall is
                                 # drawn at slightly different places and gets 0.15–0.2 m thick, which closed 1 m
                                 # corridors (seed 1: 82% of the no-path replans had a path at 0.20). Still larger than
                                 # half the robot width (~0.17 m), so paths that scrape the body along a wall stay blocked
    escape_clear: float = 0.12   # robot inside the inflated zone: cells this far from a wall are opened around it [m]
    clearance: float = 0.55      # path cost increases within this distance of a wall [m]

    # ---- Driving ----
    perceive_dt: float = 0.25    # perception & replanning period [s]
    max_sim_sec: float = 240.0   # maximum driving time (simulated time)
    v_max: float = 0.45          # maximum forward speed [m/s]
    w_max: float = 1.5           # maximum turning speed [rad/s]
    lookahead: float = 0.35      # path-following lookahead distance [m]
    goal_tol: float = 0.2        # distance for declaring the goal reached [m]

    @classmethod
    def from_camera(cls, camera="default", **overrides):
        """Config with a camera preset applied; explicit overrides win over the preset"""
        if camera not in CAMERA_PRESETS:
            raise ValueError("camera must be one of %s" % (tuple(CAMERA_PRESETS),))
        return cls(**{**CAMERA_PRESETS[camera], "camera": camera, **overrides})

    # ---- Camera intrinsics (computed automatically) ----
    @property
    def focal(self):
        return (self.cam_h / 2) / np.tan(np.radians(self.cam_fov) / 2)

    @property
    def cx(self):
        return (self.cam_w - 1) / 2

    @property
    def cy(self):
        return (self.cam_h - 1) / 2

    @property
    def z_min(self):
        return self.focal * self.baseline / self.max_disp


# Camera presets (team member A, 12/2). "d435i" copies the D435i depth geometry: baseline 50 mm, FOV 87° × 58°.
# The resolution stays near 320 px wide for CPU time (a real D435i uses 848×480 or 1280×720), so f·B is 8.5 instead of
# 22~34 and our stereo error at 2 m is about 2~3× larger than with the default camera. 320×188 keeps the 87:58 FOV
# ratio (horizontal 86.7°). max_disp 64 → z_min 0.13 m (still closer than the D435i's 0.28 m).
CAMERA_PRESETS = {
    "default": {},
    "d435i": dict(cam_w=320, cam_h=188, cam_fov=58.0, baseline=0.05, max_disp=64),
}

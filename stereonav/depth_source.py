"""Where the depth image comes from (--depth-source) — owned by team member A

Experiment 1 compares three depth sources with everything else (map, planner, pose) kept the same:
    stereo : our own stereo matcher (stereo.py) — the default
    gt     : the simulator's depth buffer as is (upper bound: a perfect sensor)
    d435i  : a *virtual* RealSense D435i — ground-truth depth with the error and range limits of the public spec.
             This is NOT a real D435i; it is an error model built from its datasheet.

All three return (depth [m], valid) in the same format, so the rest of the pipeline does not know which one it uses.
Use with the D435i camera preset (--camera d435i) so that all three see the same field of view.

[Virtual D435i model]
- Range: pixels closer than d435i_min_z (0.28 m) or farther than d435i_max_z (3 m) are invalid
- Error: stereo error grows with z² (Δz ≈ z² / (f·B) · Δd), so the noise std is
      σ(z) = d435i_rel_err_2m · z² / 2 m        → relative error 1% at 1 m, 2% at 2 m, 3% at 3 m
  The spec says "< 2% at 2 m", so using exactly 2% is conservative (slightly worse than the spec).
- Noise is independent per pixel when d435i_noise_px = 0. Real stereo errors are correlated over the matching window;
  set d435i_noise_px > 0 to blur the noise field (std is kept the same). Independent noise partly averages out
  in the map, so it flatters the virtual sensor a little.
- Active stereo (IR projector): depth is available on plain walls too, so wall texture does not matter.
"""
import cv2
import numpy as np

from stereonav.stereo import StereoMatcher

DEPTH_SOURCES = ("stereo", "gt", "d435i")


class GroundTruthDepth:
    """Simulator depth buffer as is (evaluation upper bound)"""
    def __init__(self, cfg):
        self.cfg = cfg

    def compute_depth(self, left_rgb, right_rgb, gt):
        valid = (gt > self.cfg.cam_near) & (gt < 0.99 * self.cfg.cam_far)   # drop the empty background
        return np.where(valid, gt, 0.0), valid


class VirtualD435i:
    """Ground-truth depth + D435i spec error model (see the module docstring)"""
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)           # fixed seed for reproducibility

    def noise_field(self, shape):
        n = self.rng.standard_normal(shape).astype(np.float32)
        s = self.cfg.d435i_noise_px
        if s > 0:                                            # spatially correlated noise, std rescaled back to 1
            n = cv2.GaussianBlur(n, (0, 0), s)
            n /= max(float(n.std()), 1e-6)
        return n

    def compute_depth(self, left_rgb, right_rgb, gt):
        cfg = self.cfg
        valid = (gt >= cfg.d435i_min_z) & (gt <= cfg.d435i_max_z)
        sigma = cfg.d435i_rel_err_2m * gt ** 2 / 2.0
        depth = gt + sigma * self.noise_field(gt.shape)
        valid &= depth > 0
        return np.where(valid, depth, 0.0), valid


class StereoDepth:
    """Our own stereo matcher (ground truth is not used)"""
    def __init__(self, cfg):
        self.matcher = StereoMatcher(cfg)

    def compute_depth(self, left_rgb, right_rgb, gt):
        return self.matcher.compute_depth(left_rgb, right_rgb)


def make_depth_source(cfg):
    """Returns an object with compute_depth(left_rgb, right_rgb, gt_depth) -> (depth, valid) for cfg.depth_source"""
    kinds = {"stereo": StereoDepth, "gt": GroundTruthDepth, "d435i": VirtualD435i}
    if cfg.depth_source not in kinds:
        raise ValueError("depth_source must be one of %s" % (DEPTH_SOURCES,))
    return kinds[cfg.depth_source](cfg)

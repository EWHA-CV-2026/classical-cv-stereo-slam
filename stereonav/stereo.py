"""Our own stereo depth computation (NCC block matching) — owned by team member A

The only function called from outside is StereoMatcher.compute_depth(left_rgb, right_rgb) -> (depth, valid)
Uses one of the two methods below depending on cfg.stereo_mode

Course techniques: Gaussian smoothing, cross-correlation (normalized NCC), neighborhood operations (box filter),
                   image sampling, Gaussian pyramid (coarse-to-fine), image warping (remap), median filter

[Common steps]
1. For each disparity d, shift the right image by d and compute window-wise normalized cross-correlation (NCC)
2. Pick the d with the highest NCC per pixel → fit a parabola to the neighboring values for subpixel refinement
3. Invalidate pixels with
   - low matching score
   - insufficient horizontal texture (horizontal edges look the same when shifted left/right: the aperture problem)
   - failed left-right consistency check (differs from the disparity found again using the right image as reference)
   → median filter
4. depth z = f · B / d

[Function structure]
compute_depth(left, right)
 ├─ "single"  → depth_single()
 │     to_gray → ncc_cost_volume(all disparities) → argmax → subpixel
 │     → checks (NCC score, horizontal texture, left-right consistency) → finish(median filter → depth)
 └─ "pyramid" → depth_pyramid()
       ① to_gray → pyr_down (Gaussian blur, then keep only even rows/columns: 320×240 → 160×120)
       ② at 160×120, ncc_cost_volume (full disparity range 0~64) + left-right consistency check
       ③ (optional, off by default) fill failed pixels with the maximum valid disparity among their neighbors (coarse_fill)
       ④ multiply disparity by 2 and upsample to 320×240, then re-compare only ±search_r candidates with ncc_at_disparity
       ⑤ discard if the maximum is at the edge of the candidate range → subpixel → texture check → finish

[Why pyramid is faster]
single compares all 128 disparities over the whole 320×240 image
pyramid compares 64 disparities on an image with 1/4 the pixels (= 1/8 the computation), then checks only 7 candidates at full resolution
Measured (seed 1 start position): single 0.22s → pyramid 0.03s, relative error 2.5% → 2.6% (varies by environment)
"""
import cv2
import numpy as np


class StereoMatcher:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)            # for noise_std experiments (fixed seed for reproducibility)

    # ---------- Common helpers ----------
    def box(self, img, win=None):
        win = win or self.cfg.ncc_win
        return cv2.blur(img, (win, win), borderType=cv2.BORDER_REFLECT)

    def to_gray(self, rgb):
        """Grayscale conversion + (experimental) sensor noise + Gaussian smoothing before matching"""
        cfg = self.cfg
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if cfg.noise_std > 0:                                  # simulate sensor noise
            g = g + self.rng.normal(0, cfg.noise_std, g.shape).astype(np.float32)
        if cfg.smooth_sigma > 0:                               # suppress noise before matching
            g = cv2.GaussianBlur(g, (0, 0), cfg.smooth_sigma)
        return g

    @staticmethod
    def pyr_down(img):
        """One Gaussian pyramid level: remove high frequencies with a σ=1 Gaussian to prevent aliasing, then keep only even rows/columns"""
        return cv2.GaussianBlur(img, (5, 5), 1.0)[::2, ::2].copy()

    def ncc_cost_volume(self, L, R, max_disp, win):
        """Full-search NCC: NCC for each disparity 0~max_disp, shape (D+1, H, W)"""
        box = self.box
        H, W = L.shape
        mL = box(L, win); varL = box(L * L, win) - mL ** 2
        cost = np.full((max_disp + 1, H, W), -1.0, np.float32)
        for d in range(1, max_disp + 1):
            Rs = np.empty_like(R); Rs[:, d:] = R[:, :-d]; Rs[:, :d] = R[:, :1]
            mR = box(Rs, win); varR = box(Rs * Rs, win) - mR ** 2
            ncc = (box(L * Rs, win) - mL * mR) / np.sqrt(np.maximum(varL * varR, 1e-6))
            ncc[:, :d] = -1.0                                  # outside the right image
            cost[d] = ncc
        return cost

    def lr_check(self, cost, d_best):
        """Check that the disparity found again using the right image as reference matches the left-referenced one"""
        D, H, W = cost.shape
        costR = np.full_like(cost, -1.0)
        for d in range(1, D):
            costR[d][:, :W - d] = cost[d][:, d:]              # right pixel x ↔ left pixel x+d
        dR = np.argmax(costR, axis=0)
        xs = np.arange(W)[None, :] - d_best
        dR_at = np.take_along_axis(dR, np.clip(xs, 0, W - 1), 1)
        return (np.abs(dR_at - d_best) <= self.cfg.lr_tol) & (xs >= 0)

    @staticmethod
    def subpixel(cm, c0, cp):
        """Fit a parabola to the peak and its two neighbors to compute a fractional disparity offset"""
        denom = cm - 2 * c0 + cp
        with np.errstate(divide="ignore", invalid="ignore"):
            sub = np.where(np.abs(denom) > 1e-6, 0.5 * (cm - cp) / denom, 0.0)
        return np.clip(np.nan_to_num(sub), -0.5, 0.5)

    def texture_ok(self, L, win):
        """Horizontal texture check (removes aperture-problem pixels)"""
        gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
        return self.box(gx * gx, win) > self.cfg.tex_min

    def finish(self, disp, valid):
        """median filter → depth"""
        cfg = self.cfg
        disp = np.where(valid, disp, 0).astype(np.float32)
        disp = cv2.medianBlur(disp, 5)
        valid = valid & (disp > 1.0)
        depth = np.where(valid, cfg.focal * cfg.baseline / np.maximum(disp, 1e-3), 0.0)
        return depth, valid

    # ---------- Method 1: single resolution (original) ----------
    def depth_single(self, left_rgb, right_rgb):
        cfg = self.cfg
        D = cfg.max_disp
        L, R = self.to_gray(left_rgb), self.to_gray(right_rgb)
        cost = self.ncc_cost_volume(L, R, D, cfg.ncc_win)
        d_best = np.argmax(cost, axis=0)
        c0 = np.take_along_axis(cost, d_best[None], 0)[0]
        cm = np.take_along_axis(cost, np.clip(d_best - 1, 0, D)[None], 0)[0]
        cp = np.take_along_axis(cost, np.clip(d_best + 1, 0, D)[None], 0)[0]
        disp = d_best + self.subpixel(cm, c0, cp)
        valid = (c0 > cfg.ncc_min) & self.texture_ok(L, cfg.ncc_win) & self.lr_check(cost, d_best) \
                & (d_best > 1) & (d_best < D)
        return self.finish(disp, valid)

    # ---------- Method 2: Gaussian pyramid coarse-to-fine ----------
    def ncc_at_disparity(self, L, R, mL, varL, d, win):
        """Pull the right image by a per-pixel disparity d(y,x) (image warping), then compute window NCC

        At full resolution each pixel has a different disparity to check. Gathering an 81-pixel window per pixel
        is too slow (0.03s per candidate), so we pull the right image by the per-pixel disparity in one go (cv2.remap)
        and compute NCC with a box filter as before. Neighboring pixels in the window use their own d, so this equals
        regular NCC where d is smooth, with a small approximation only at boundaries where depth changes abruptly
        """
        box = self.box
        H, W = L.shape
        map_x = (np.arange(W, dtype=np.float32)[None, :] - d.astype(np.float32))
        map_y = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, 1)
        Rw = cv2.remap(R, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        mR = box(Rw, win); varR = box(Rw * Rw, win) - mR ** 2
        ncc = (box(L * Rw, win) - mL * mR) / np.sqrt(np.maximum(varL * varR, 1e-6))
        return np.where(map_x >= 0, ncc, -1.0)

    def depth_pyramid(self, left_rgb, right_rgb):
        cfg, box = self.cfg, self.box
        L, R = self.to_gray(left_rgb), self.to_gray(right_rgb)
        # 1) Build the pyramid (level 0 = original)
        pyrL, pyrR = [L], [R]
        for _ in range(cfg.pyr_levels):
            pyrL.append(self.pyr_down(pyrL[-1])); pyrR.append(self.pyr_down(pyrR[-1]))
        # 2) Full search at the lowest resolution (the search range also shrinks by 2^k)
        s = 2 ** cfg.pyr_levels
        Lc, Rc = pyrL[-1], pyrR[-1]
        cost = self.ncc_cost_volume(Lc, Rc, cfg.max_disp // s, cfg.coarse_win)
        d_c = np.argmax(cost, axis=0)
        c_c = np.take_along_axis(cost, d_c[None], 0)[0]
        valid_c = (c_c > cfg.ncc_min) & self.lr_check(cost, d_c) & (d_c > 0)
        if cfg.coarse_fill:
            # Fill pixels that failed at low resolution with the maximum valid neighboring disparity (= the closer side)
            # to give them another chance at full resolution. Final validity is decided by the full-resolution checks
            # Close to a wall, one block of the wall texture becomes larger than the matching window, so matches only occur
            # at block edges. Without this step the depth valid ratio at 0.3 m from a wall drops to half of single
            # (14% → 7%); filling recovers it to 12%
            # Why the maximum: missing a nearby obstacle is the more dangerous failure
            # Off by default since 12/1: a far wall next to a near wall receives the near wall's disparity, the ±search_r
            # re-search on the blocky wall texture can still pass NCC there, and the left-right check runs only at this
            # coarse level → far walls come out too close and draw fake walls on the map (see config.py coarse_fill)
            k = np.ones((cfg.coarse_fill, cfg.coarse_fill), np.uint8)
            d_fill = cv2.dilate(np.where(valid_c, d_c, 0).astype(np.float32), k).astype(np.int64)
            d_c = np.where(valid_c, d_c, d_fill)
            valid_c = d_c > 0
        # 3) Go up one level at a time: double the disparity, then re-search only within ±search_r
        d_cur, valid_cur = d_c.astype(np.int32), valid_c
        offs = np.arange(-cfg.search_r, cfg.search_r + 1)
        for lvl in range(cfg.pyr_levels - 1, -1, -1):
            Ll, Rl = pyrL[lvl], pyrR[lvl]
            H, W = Ll.shape
            win = cfg.ncc_win if lvl == 0 else cfg.coarse_win
            d_init = 2 * cv2.resize(d_cur.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
            valid_up = cv2.resize(valid_cur.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            mL = box(Ll, win); varL = box(Ll * Ll, win) - mL ** 2
            local = np.stack([self.ncc_at_disparity(Ll, Rl, mL, varL, np.clip(d_init + k, 0, None), win)
                              for k in offs])                  # (2R+1, H, W)
            k_best = np.argmax(local, axis=0)
            c0 = np.take_along_axis(local, k_best[None], 0)[0]
            d_cur = np.clip(d_init + offs[k_best], 0, None)
            # maximum at the edge of the search range → the coarse estimate is likely wrong, so discard
            inside = (k_best > 0) & (k_best < 2 * cfg.search_r)
            valid_cur = valid_up & inside & (c0 > cfg.ncc_min)
        # 4) level 0: subpixel + texture check + median
        kc = np.clip(k_best, 1, 2 * cfg.search_r - 1)
        cm = np.take_along_axis(local, (kc - 1)[None], 0)[0]
        cp = np.take_along_axis(local, (kc + 1)[None], 0)[0]
        disp = d_cur + self.subpixel(cm, c0, cp)
        valid = valid_cur & self.texture_ok(L, cfg.ncc_win) & (d_cur > 1) & (d_cur < cfg.max_disp)
        return self.finish(disp, valid)

    # ---------- Public entry point ----------
    def compute_depth(self, left_rgb, right_rgb):
        """Returns: depth [m] (H, W), valid (H, W) bool"""
        if self.cfg.stereo_mode == "pyramid":
            return self.depth_pyramid(left_rgb, right_rgb)
        return self.depth_single(left_rgb, right_rgb)

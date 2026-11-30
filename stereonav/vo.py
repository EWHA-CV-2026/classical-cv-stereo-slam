"""Visual odometry — team member C

Input : consecutive LEFT RGB frames + our stereo depth (StereoMatcher.compute_depth) + valid mask
Method: SIFT matching → depth → 3D points in the robot base frame → project onto the ground plane (x, y)
        → 2D rigid transform (rotation + translation) with RANSAC
        → refine (tx, ty, yaw) by minimizing the reprojection error in pixels → accumulate over keyframes
Output: estimated robot pose (x, y, yaw) in the world frame

Course techniques: SIFT detector/descriptor, determining unknown transformations (2D rigid, SVD), RANSAC

Reprojection refinement (refine=True)
    Stereo depth error grows along the viewing ray (Δz ∝ z²), so the metric 3D–3D residual used by RANSAC is
    dominated by depth noise, while SIFT keypoint positions are precise to a pixel or better. After RANSAC the
    motion is refined on the inliers by minimizing the symmetric reprojection error
    (reference 3D points → current image, current 3D points → reference image) with Gauss–Newton + Huber weights.
Keyframes (keyframes=True)
    The reference frame is kept while the motion since it is small and the overlap is good, so per-frame noise is
    not accumulated while the robot moves slowly or stands still.
Offline evaluation (seeds 0–9, 0.25 s interval): see experiments/vo_eval.py

GT pose is never used inside this module. GT is used only by experiments/ for the initial pose and evaluation.

Coordinate conventions
- camera optical frame (OpenCV): X = right, Y = down, Z = forward
- robot base frame: +X forward, +Y left, +Z up (same as world.py)

How to use in the driving loop (planned for 11/28~29)
    vo = PlanarStereoVO(cfg, initial_pose=(x0, y0, yaw0), base_z=z0)
    ...
    est, valid = matcher.compute_depth(L, R)
    (x, y, yaw), q = vo.update(L, est, valid, time_s=step / 240)
    cam = vo.camera_frame()        # same format as the 4th return value of world.render_stereo()
"""
import math

import cv2
import numpy as np


# ---------- Basic geometry ----------
def wrap_angle(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def pose_matrix(x, y, yaw, z=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


def planar_pose(T):
    return float(T[0, 3]), float(T[1, 3]), wrap_angle(math.atan2(T[1, 0], T[0, 0]))


def camera_intrinsics(cfg):
    """Camera matrix K, same as config.py focal, cx, cy"""
    return np.array([[cfg.focal, 0, cfg.cx], [0, cfg.focal, cfg.cy], [0, 0, 1]], dtype=np.float64)


def left_camera_extrinsic(cfg):
    """T_base_cam: left camera optical frame → robot base frame (same mount as world.py camera_frame)"""
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1],      # columns = camera right, down, forward expressed in base coordinates
                 [-1, 0, 0],
                 [0, -1, 0]]
    T[:3, 3] = [0.30 * cfg.robot_scale, 0.5 * cfg.baseline, 0.45 * cfg.robot_scale]
    return T


# ---------- 2D rigid transform + RANSAC ----------
def fit_rigid_2d(src, dst):
    """Least-squares dst ≈ R @ src + t (SVD, no scale or reflection)"""
    a, b = src.mean(0), dst.mean(0)
    A, B = src - a, dst - b
    if np.linalg.norm(A) < 1e-9 or np.linalg.norm(B) < 1e-9:
        raise ValueError("degenerate point set")
    U, _, Vt = np.linalg.svd(A.T @ B)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, b - R @ a


def ransac_rigid_2d(src, dst, threshold_m=0.04, iterations=300, min_inliers=12,
                    min_pair_distance=0.05, rng=None):
    """Sample 2 points → rigid transform hypothesis → count inliers by metric residual → refit on inliers
    Returns: (R, t, inlier_mask) or None"""
    if len(src) < max(2, min_inliers):
        return None
    rng = rng if rng is not None else np.random.default_rng(0)
    best, best_score = None, (-1, -np.inf)
    for _ in range(iterations):
        i, j = rng.choice(len(src), 2, replace=False)
        a, b = src[j] - src[i], dst[j] - dst[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if min(na, nb) < min_pair_distance or abs(na - nb) > 2 * threshold_m:
            continue                                          # too close, or distance not preserved → not rigid
        ang = math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
        R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        t = dst[[i, j]].mean(0) - R @ src[[i, j]].mean(0)
        res = np.linalg.norm(src @ R.T + t - dst, axis=1)
        mask = res <= threshold_m
        score = (int(mask.sum()), -float(np.sum(res[mask] ** 2)))
        if score > best_score:
            best, best_score = mask, score
    if best is None or best.sum() < min_inliers:
        return None
    for _ in range(4):                                        # refit on inliers and reclassify
        try:
            R, t = fit_rigid_2d(src[best], dst[best])
        except ValueError:
            return None
        mask = np.linalg.norm(src @ R.T + t - dst, axis=1) <= threshold_m
        if mask.sum() < min_inliers:
            return None
        if np.array_equal(mask, best):
            break
        best = mask
    return R, t, mask


def backproject_to_base(uv, depth, valid, K, T_base_cam, min_depth, max_depth):
    """Pixel (u, v) + depth → camera XYZ → base XYZ (x, y, z), and a validity mask
    RANSAC uses only (x, y): wall features are projected straight down onto the ground plane
    (no ray–ground intersection). The full XYZ is used by the reprojection refinement."""
    u, v = np.rint(uv).astype(int).T
    H, W = depth.shape
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    z = np.zeros(len(uv))
    z[ok] = depth[v[ok], u[ok]]
    ok &= np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    ok[ok] = valid[v[ok], u[ok]]
    cam = np.column_stack(((uv[:, 0] - K[0, 2]) * z / K[0, 0], (uv[:, 1] - K[1, 2]) * z / K[1, 1], z))
    base = cam @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]
    return base, ok


def _rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------- Visual odometry ----------
class PlanarStereoVO:
    """SIFT + stereo depth + RANSAC SE(2) + reprojection refinement

    The reference is the last keyframe. A tracked frame becomes the new keyframe when the motion since the
    keyframe exceeds kf_step_m / kf_yaw_deg or the overlap gets weak (inliers < kf_min_inliers or inlier ratio
    < kf_min_inlier_ratio); with keyframes=False every tracked frame becomes the reference (original behavior).
    After max_lost_frames failures in a row the reference is replaced by the current frame while the pose is held
    (no relocalization, so the error remains)
    """

    def __init__(self, cfg, initial_pose, base_z=0.0, *, ratio=0.75, threshold_m=0.04, iterations=300,
                 min_inliers=12, min_inlier_ratio=0.35, nfeatures=1600, min_depth=None, max_depth=None,
                 max_lost_frames=6, max_step_m=0.50, max_step_yaw_deg=55.0,
                 max_speed_mps=None, max_yaw_rate_deg_s=None, motion_margin_m=0.015, yaw_margin_deg=3.0,
                 refine=True, refine_iters=10, huber_px=1.0,
                 keyframes=True, kf_step_m=0.12, kf_yaw_deg=8.0, kf_min_inliers=40, kf_min_inlier_ratio=0.5,
                 seed=0):
        self.K = camera_intrinsics(cfg)
        self.T_base_cam = left_camera_extrinsic(cfg)
        self.T_cam_base = np.linalg.inv(self.T_base_cam)
        self.refine, self.refine_iters, self.huber_px = refine, refine_iters, huber_px
        self.keyframes, self.kf_step_m, self.kf_yaw_deg = keyframes, kf_step_m, kf_yaw_deg
        self.kf_min_inliers, self.kf_min_inlier_ratio = kf_min_inliers, kf_min_inlier_ratio
        self.min_depth = cfg.z_min if min_depth is None else float(min_depth)
        self.max_depth = cfg.max_range if max_depth is None else float(max_depth)
        self.ratio, self.threshold_m, self.iterations = ratio, threshold_m, iterations
        self.min_inliers, self.min_inlier_ratio = min_inliers, min_inlier_ratio
        self.max_lost_frames = max_lost_frames
        self.max_step_m, self.max_step_yaw_deg = max_step_m, max_step_yaw_deg
        self.max_speed_mps, self.max_yaw_rate_deg_s = max_speed_mps, max_yaw_rate_deg_s
        self.motion_margin_m, self.yaw_margin_deg = motion_margin_m, yaw_margin_deg
        self.sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.rng = np.random.default_rng(seed)
        self.base_z = float(base_z)
        self.T_world_base = pose_matrix(*initial_pose, self.base_z)
        self.reference = None
        self.lost_frames = 0
        self.last_time_s = None
        self.last_match = None                                 # for visualization only

    # ---- Pose outputs ----
    def get_pose(self):
        return planar_pose(self.T_world_base)

    def set_pose(self, x, y, yaw):
        """Overwrite the current estimate, e.g. with a motion prediction between VO updates
        A tracked frame is still measured from the reference frame, so this only matters when tracking fails"""
        self.T_world_base = pose_matrix(x, y, yaw, self.base_z)

    def camera_frame(self):
        """(left camera position, forward, left, up): same format as world.render_stereo() → usable by mapping"""
        T = self.T_world_base @ self.T_base_cam
        right, down, forward = T[:3, 0], T[:3, 1], T[:3, 2]
        return T[:3, 3].copy(), forward.copy(), -right, -down

    # ---- Internals ----
    def _features(self, rgb):
        gray = cv2.cvtColor(np.asarray(rgb)[:, :, :3], cv2.COLOR_RGB2GRAY)
        kp, desc = self.sift.detectAndCompute(gray, None)
        return gray, kp, desc

    def _match(self, desc_ref, desc_cur):
        """Lowe ratio test + one-to-one (each current feature used at most once)"""
        if desc_ref is None or desc_cur is None or len(desc_ref) < 2 or len(desc_cur) < 2:
            return []
        cand = [p[0] for p in self.matcher.knnMatch(desc_ref, desc_cur, k=2)
                if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
        used, out = set(), []
        for m in sorted(cand, key=lambda m: m.distance):
            if m.trainIdx not in used:
                used.add(m.trainIdx); out.append(m)
        return out

    def _motion_limits(self, dt):
        max_step, max_yaw = self.max_step_m, self.max_step_yaw_deg
        if self.max_speed_mps is not None:
            max_step = min(max_step, self.max_speed_mps * dt + self.motion_margin_m)
        if self.max_yaw_rate_deg_s is not None:
            max_yaw = min(max_yaw, self.max_yaw_rate_deg_s * dt + self.yaw_margin_deg)
        return max_step, max_yaw

    def _set_reference(self, gray, kp, desc, depth, valid, time_s):
        self.reference = dict(gray=gray, kp=kp, desc=desc, depth=depth, valid=valid,
                              time_s=time_s, T_world_base=self.T_world_base.copy())

    # ---- Reprojection refinement ----
    def _project(self, X_base):
        """Base-frame 3D points → left image pixels (u, v)"""
        c = X_base @ self.T_cam_base[:3, :3].T + self.T_cam_base[:3, 3]
        z = np.maximum(c[:, 2], 1e-3)
        return np.column_stack((self.K[0, 0] * c[:, 0] / z + self.K[0, 2],
                                self.K[1, 1] * c[:, 1] / z + self.K[1, 2]))

    def _reproj_residual(self, p, P, C, puv, cuv):
        """Motion p = (tx, ty, yaw): X_cur = Rz(yaw) · X_ref + t
        Residual [px] = [reference points → current image, current points → reference image]"""
        R, t = _rot_z(p[2]), np.array([p[0], p[1], 0.0])
        a = self._project(P @ R.T + t) - cuv
        b = self._project((C - t) @ R) - puv
        return np.concatenate([a.ravel(), b.ravel()])

    def _refine_reprojection(self, P, C, puv, cuv, R2, t2):
        """Gauss–Newton with Huber IRLS weights over (tx, ty, yaw), numeric Jacobian (3 parameters)
        Starts from the RANSAC solution; returns the refined (R 2×2, t 2)"""
        p = np.array([t2[0], t2[1], math.atan2(R2[1, 0], R2[0, 0])])
        eps = 1e-4
        for _ in range(self.refine_iters):
            r = self._reproj_residual(p, P, C, puv, cuv)
            J = np.empty((len(r), 3))
            for k in range(3):
                dp = np.zeros(3); dp[k] = eps
                J[:, k] = (self._reproj_residual(p + dp, P, C, puv, cuv) - r) / eps
            a = np.abs(r)
            w = np.where(a <= self.huber_px, 1.0, self.huber_px / np.maximum(a, 1e-12))
            JW = J * w[:, None]
            try:
                step = np.linalg.solve(JW.T @ J + 1e-9 * np.eye(3), -JW.T @ r)
            except np.linalg.LinAlgError:
                break
            p += step
            if np.abs(step).max() < 1e-6:
                break
        c, s = math.cos(p[2]), math.sin(p[2])
        return np.array([[c, -s], [s, c]]), p[:2].copy()

    # ---- Main ----
    def update(self, left_rgb, depth, valid, time_s):
        """Returns: (x, y, yaw), q (quality diagnostics dict; q['ok'] is True if this frame was tracked)"""
        time_s = float(time_s)
        if self.last_time_s is not None and time_s <= self.last_time_s:
            raise ValueError("time_s must be strictly increasing")
        self.last_time_s = time_s
        depth, valid = np.asarray(depth, np.float32), np.asarray(valid, bool)
        gray, kp, desc = self._features(left_rgb)
        q = dict(ok=False, status="initialized", features=len(kp), matches=0, usable_3d=0, inliers=0,
                 inlier_ratio=0.0, residual_median_m=np.nan, step_m=0.0, step_yaw_deg=0.0, reference_dt_s=np.nan,
                 new_keyframe=False)
        self.last_match = None
        if self.reference is None:
            self._set_reference(gray, kp, desc, depth, valid, time_s)
            q["new_keyframe"] = True
            return self.get_pose(), q

        ref = self.reference
        dt = time_s - ref["time_s"]
        q["reference_dt_s"] = dt
        matches = self._match(ref["desc"], desc)
        q.update(matches=len(matches), status="few_matches")
        if len(matches) >= self.min_inliers:
            puv = np.array([ref["kp"][m.queryIdx].pt for m in matches])
            cuv = np.array([kp[m.trainIdx].pt for m in matches])
            P, pok = backproject_to_base(puv, ref["depth"], ref["valid"], self.K, self.T_base_cam,
                                         self.min_depth, self.max_depth)
            C, cok = backproject_to_base(cuv, depth, valid, self.K, self.T_base_cam,
                                         self.min_depth, self.max_depth)
            good = pok & cok                                   # needs depth in both frames
            P, C = P[good], C[good]
            p, c = P[:, :2], C[:, :2]                          # ground-plane (x, y) for RANSAC
            q.update(usable_3d=len(p), status="few_depth_pairs")
            if len(p) >= self.min_inliers:
                q["status"] = "ransac_failed"
                fit = ransac_rigid_2d(p, c, self.threshold_m, self.iterations, self.min_inliers, rng=self.rng)
                if fit is not None:
                    R, t, mask = fit
                    if self.refine:                            # RANSAC inliers → pixel reprojection refinement
                        R, t = self._refine_reprojection(P[mask], C[mask], puv[good][mask], cuv[good][mask], R, t)
                    res = np.linalg.norm(p @ R.T + t - c, axis=1)
                    q.update(inliers=int(mask.sum()), inlier_ratio=float(mask.mean()),
                             residual_median_m=float(np.median(res[mask])))
                    self.last_match = dict(ref_gray=ref["gray"], cur_gray=gray,
                                           ref_uv=puv[good], cur_uv=cuv[good], inliers=mask)
                    # Static points: X_cur = T_cur_ref · X_ref → robot motion is its inverse
                    T_cur_ref = np.eye(4)
                    T_cur_ref[:2, :2], T_cur_ref[:2, 3] = R, t
                    x, y, yaw = planar_pose(ref["T_world_base"] @ np.linalg.inv(T_cur_ref))
                    px, py, pyaw = planar_pose(ref["T_world_base"])
                    step, dyaw = math.hypot(x - px, y - py), math.degrees(abs(wrap_angle(yaw - pyaw)))
                    q.update(step_m=step, step_yaw_deg=dyaw)
                    max_step, max_yaw = self._motion_limits(dt)
                    if q["inlier_ratio"] < self.min_inlier_ratio:
                        q["status"] = "low_inlier_ratio"
                    elif step > max_step or dyaw > max_yaw:
                        q["status"] = "implausible_motion"
                    else:
                        self.T_world_base = pose_matrix(x, y, yaw, self.base_z)
                        new_kf = (not self.keyframes or step > self.kf_step_m or dyaw > self.kf_yaw_deg
                                  or mask.sum() < self.kf_min_inliers
                                  or q["inlier_ratio"] < self.kf_min_inlier_ratio)
                        if new_kf:                             # otherwise keep measuring from the same keyframe
                            self._set_reference(gray, kp, desc, depth, valid, time_s)
                        self.lost_frames = 0
                        q.update(ok=True, status="tracked", new_keyframe=new_kf)
                        return self.get_pose(), q

        self.lost_frames += 1
        if self.lost_frames >= self.max_lost_frames:          # keep the pose, restart from the current frame
            self._set_reference(gray, kp, desc, depth, valid, time_s)
            self.lost_frames = 0
            q.update(status="reinitialized", new_keyframe=True)
        return self.get_pose(), q


def estimate_motion(prev_left, prev_depth, cur_left, cur_depth, cfg):
    """Interface agreed at kickoff (one pair of frames, no state)
    Pixels with depth > 0 are treated as valid
    Returns: motion in the previous robot frame (dx [m], dy [m], dyaw [rad]), or None if it fails"""
    vo = PlanarStereoVO(cfg, (0.0, 0.0, 0.0))
    vo.update(prev_left, prev_depth, np.asarray(prev_depth) > 0, time_s=0.0)
    (x, y, yaw), q = vo.update(cur_left, cur_depth, np.asarray(cur_depth) > 0, time_s=1e-3)
    return (x, y, yaw) if q["ok"] else None

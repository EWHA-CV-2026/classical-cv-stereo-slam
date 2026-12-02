"""Visual odometry: left RGB + stereo depth → robot pose (x, y, yaw). GT is never used here.

update(): SIFT matches to the keyframe → 3D points → ground-plane RANSAC → reprojection refinement
          (PnP with one frame's depth as a fallback; the keyframe is only restarted on a frame with depth).
          With pred_gate_m, results far from the prediction are rejected.
manhattan_yaw_correction(): yaw from the current frame's wall angles (walls along the world axes).
map_position_correction(): position across walls, fitted to the robot's own map.

Frames: camera X right, Y down, Z forward / robot base X forward, Y left, Z up.
"""
import math

import cv2
import numpy as np

# ---------- Tuning ----------
# Tracking
SIFT_FEATURES = 1600
RANSAC_ITERATIONS = 300
MAX_LOST_FRAMES = 6                             # failures in a row → restart the keyframe
MAX_STEP_M, MAX_STEP_YAW_DEG = 0.50, 55.0       # implausible motion from the keyframe
MOTION_MARGIN_M, YAW_MARGIN_DEG = 0.015, 3.0    # slack on the optional speed limits
REFINE_ITERS, HUBER_PX = 10, 1.0                # reprojection refinement
REFINE_MIN_SUPPORT = 0.8                        # share of RANSAC inliers the refined result must keep
KF_STEP_M, KF_YAW_DEG = 0.12, 8.0               # new keyframe after this much motion
KF_MIN_INLIERS, KF_MIN_INLIER_RATIO = 40, 0.5   # or this little overlap
PRED_GATE_DEG = 15.0                            # yaw limit of the prediction check
# Wall corrections
YAW_MIN_WALL_M = 0.4                            # wall length needed for a yaw measurement
YAW_AGREE_DEG, YAW_MIN_SUPPORT = 4.0, 0.6       # walls must agree (angle, length share)
YAW_MAX_CORR_DEG = 20.0                         # applied at once up to this
YAW_MAX_CONFIRMED_DEG = 40.0                    # beyond: ambiguous axis, not applied
YAW_CONFIRM_FRAMES, YAW_CONFIRM_WINDOW, YAW_CONFIRM_SPREAD_DEG = 3, 5, 5.0   # in between: must repeat
MAP_MAX_CORR_M, MAP_GAIN = 0.06, 0.25           # map correction: max offset, applied share


# ---------- Geometry ----------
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


def _rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_intrinsics(cfg):
    """Camera matrix K, same as config.py focal, cx, cy"""
    return np.array([[cfg.focal, 0, cfg.cx], [0, cfg.focal, cfg.cy], [0, 0, 1]], dtype=np.float64)


def left_camera_extrinsic(cfg):
    """T_base_cam: left camera optical frame → robot base frame"""
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1],      # columns = camera right, down, forward expressed in base coordinates
                 [-1, 0, 0],
                 [0, -1, 0]]
    T[:3, 3] = [0.30 * cfg.robot_scale, 0.5 * cfg.baseline, 0.45 * cfg.robot_scale]
    return T


def backproject_to_base(uv, depth, valid, K, T_base_cam, min_depth, max_depth):
    """Pixels + depth → base-frame XYZ, validity mask"""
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


# ---------- 2D rigid transform + RANSAC ----------
def fit_rigid_2d(src, dst):
    """Least-squares dst ≈ R @ src + t (SVD)"""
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
    """2-point RANSAC for a 2D rigid transform, refit on inliers. Returns (R, t, inlier_mask) or None"""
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


# ---------- Wall geometry (drift correction) ----------
def wall_points_xy(depth, valid, K, T_base_cam, min_depth, max_depth, base_z=0.0, z_band=(0.08, 0.45)):
    """Depth → base-frame (x, y) of points at wall height (world z_band, same as OccupancyMap)"""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    uv = np.column_stack((u.ravel(), v.ravel())).astype(np.float64)
    base, ok = backproject_to_base(uv, depth, valid, K, T_base_cam, min_depth, max_depth)
    base = base[ok]
    z = base[:, 2] + base_z
    return base[(z > z_band[0]) & (z < z_band[1]), :2]


def downsample_xy(xy, cell=0.02):
    """One averaged point per cell × cell square"""
    if not len(xy):
        return xy
    _, ids = np.unique(np.floor(xy / cell).astype(np.int32), axis=0, return_inverse=True)
    count = np.bincount(ids)
    return np.column_stack([np.bincount(ids, weights=xy[:, k]) / count for k in range(2)])


def hough_wall_segments(xy, res=0.02, extent=2.2, min_count=1, hough_thresh=10, min_len_m=0.4, max_gap_m=0.1,
                        band_m=0.04, min_refit_points=10):
    """Wall points → top-view image → HoughLinesP; each angle refit by PCA of the nearby points.
    Returns segment angles [rad] and lengths [m] in the robot frame"""
    n = int(2 * extent / res)
    cell = np.floor((xy + extent) / res).astype(int)           # column ← x (forward), row ← y (left)
    inside = np.all((cell >= 0) & (cell < n), axis=1)
    count = np.zeros((n, n), np.int32)
    np.add.at(count, (cell[inside, 1], cell[inside, 0]), 1)
    img = ((count >= min_count) * 255).astype(np.uint8)
    lines = cv2.HoughLinesP(img, 1, np.pi / 180, hough_thresh,
                            minLineLength=int(min_len_m / res), maxLineGap=int(max_gap_m / res))
    if lines is None:
        return np.zeros(0), np.zeros(0)
    x1, y1, x2, y2 = lines.reshape(-1, 4).T.astype(np.float64)
    ang, length = np.arctan2(y2 - y1, x2 - x1), np.hypot(x2 - x1, y2 - y1) * res
    ends = np.column_stack((x1, y1, x2, y2)) * res + 0.5 * res - extent   # pixel centers → metres
    for i, (ax, ay, bx, by) in enumerate(ends):
        t = np.array([bx - ax, by - ay]) / max(length[i], 1e-9)
        d = xy - (ax, ay)
        along, across = d @ t, d @ np.array([-t[1], t[0]])
        pts = xy[(np.abs(across) <= band_m) & (along >= -res) & (along <= length[i] + res)]
        if len(pts) < min_refit_points:
            continue                                           # keep the Hough angle
        axis = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))[1][:, 1]
        ang[i] = math.atan2(axis[1], axis[0]) if axis @ t >= 0 else math.atan2(-axis[1], -axis[0])
    return ang, length


def axis_residual(a):
    """Difference to the nearest multiple of 90°, in [-45°, 45°) [rad]"""
    return (np.asarray(a) + np.pi / 4) % (np.pi / 2) - np.pi / 4


def weighted_median(x, w):
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return float(x[i][np.searchsorted(c, 0.5 * c[-1])])


def measured_map_lines(segments, points, resolution):
    """Refit the map's Hough segments (N×4) to the occupied cells along them"""
    points = np.asarray(points, float).reshape(-1, 2)
    fitted = []
    for ends in np.asarray(segments).reshape(-1, 2, 2):
        direction = ends[1] - ends[0]
        length = np.linalg.norm(direction)
        if length < .1:
            continue
        tangent = direction / length
        normal = np.array([-tangent[1], tangent[0]])
        along = (points - ends[0]) @ tangent
        support = points[(np.abs((points - ends[0]) @ normal) <= 2 * resolution)
                         & (along >= -resolution) & (along <= length + resolution)]
        if len(support) < 6:
            continue
        center = np.median(support, axis=0)
        values, vectors = np.linalg.eigh(np.cov((support - center).T))
        axis = vectors[:, 1]
        if values[0] > .05 * values[1] or abs(axis @ tangent) < math.cos(math.radians(10)):
            continue
        n = np.array([-axis[1], axis[0]])
        center = support.mean(axis=0)
        projected = center + ((ends - center) @ axis)[:, None] * axis
        if any(abs(n @ old_normal) > math.cos(math.radians(3))
               and abs(n @ (projected.mean(axis=0) - old.mean(axis=0))) < resolution / 2
               and np.linalg.norm(projected.mean(axis=0) - old.mean(axis=0)) < .5 * (length + np.linalg.norm(old[1] - old[0]))
               for old, old_normal in fitted):
            continue                                          # duplicate
        fitted.append((projected, n))
    return np.array([line.ravel() for line, _ in fitted], float).reshape(-1, 4)


def match_map_walls(points, segments, initial_pose, uncertainty=0.):
    """Point-to-line fit (IRLS) of wall points to map lines for (x, y) at a fixed yaw; only observable directions
    move (not along a single wall). Returns (pose, quality) or None"""
    if len(points) < 20 or not len(segments):
        return None
    ends = segments.reshape(-1, 2, 2)
    direction = ends[:, 1] - ends[:, 0]
    length = np.linalg.norm(direction, axis=1)
    usable = length >= .1
    ends, direction, length = ends[usable], direction[usable], length[usable]
    if not len(length):
        return None
    tangent = direction / length[:, None]
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    initial = np.asarray(initial_pose, dtype=float)
    pose = initial.copy()
    fixed_ids = None

    rotated = points @ _rot_z(initial[2])[:2, :2].T           # yaw is fixed

    def residuals(pose):
        delta = rotated[:, None, :] + pose[:2] - ends[None, :, 0]
        distance = np.einsum('nki,ki->nk', delta, normals)
        along = np.einsum('nki,ki->nk', delta, tangent)
        gap = np.maximum(np.maximum(-along, along - length), 0.)
        ids = np.argmin(distance ** 2 + gap ** 2, axis=1) if fixed_ids is None else fixed_ids
        rows = np.arange(len(points))
        r = distance[rows, ids]
        good = (np.abs(r) < .15) & (gap[rows, ids] < .1)
        return r, normals[ids], good, ids                     # Jacobian = wall normal

    fixed_ids = residuals(initial)[3]                         # keep a step from jumping to a different line
    for _ in range(15):
        r, J, good, _ = residuals(pose)
        if good.sum() < 20:
            return None
        A, error = J[good], r[good]
        error = np.sign(error) * np.maximum(np.abs(error) - uncertainty, 0.)
        weight = np.minimum(1., .02 / np.maximum(np.abs(error), 1e-12))
        values, vectors = np.linalg.eigh(A.T @ (weight[:, None] * A))
        observed = values > max(values[-1] * .01, 1e-8)
        if observed.sum() < 1:
            return None
        V = vectors[:, observed]
        step = -V @ ((V.T @ (A.T @ (weight * error))) / values[observed])
        if not np.isfinite(step).all() or np.linalg.norm(step) > .2:
            return None
        candidate = initial.copy()
        candidate[:2] += V @ (V.T @ (pose[:2] + step - initial[:2]))
        converged = np.max(np.abs(candidate - pose)) < 1e-5
        pose = candidate
        if converged:
            break
    r, J, good, ids = residuals(pose)
    inliers = good & (np.abs(r) < .04)
    if inliers.sum() < 20 or inliers.mean() < .55:
        return None
    median = float(np.median(np.abs(r[inliers])))
    Ji = J[inliers]
    values = np.linalg.eigvalsh(Ji.T @ Ji)
    rank = int(np.sum(values > max(values[-1] * .01, 1e-8)))   # 1: one wall direction, 2: both
    if median > .025 or rank < 1:
        return None
    matched = np.unique(ids[inliers])
    return pose, dict(rank=rank, inliers=int(inliers.sum()), ratio=float(inliers.mean()),
                      residual=median, lines=len(matched), length=float(length[matched].sum()))


# ---------- Visual odometry ----------
class PlanarStereoVO:
    """Planar stereo VO with keyframes and wall-based corrections. Tuning values are the module constants;
    pred_gate_m [m] turns on the prediction check (None: off)."""

    def __init__(self, cfg, initial_pose, base_z=0.0, *, ratio=0.75, threshold_m=0.04, min_inliers=12,
                 min_inlier_ratio=0.35, max_speed_mps=None, max_yaw_rate_deg_s=None, pred_gate_m=None, seed=0):
        self.K = camera_intrinsics(cfg)
        self.T_base_cam = left_camera_extrinsic(cfg)
        self.T_cam_base = np.linalg.inv(self.T_base_cam)
        self.min_depth, self.max_depth = cfg.z_min, cfg.max_range
        self.ratio, self.threshold_m = ratio, threshold_m
        self.min_inliers, self.min_inlier_ratio = min_inliers, min_inlier_ratio
        self.max_speed_mps, self.max_yaw_rate_deg_s = max_speed_mps, max_yaw_rate_deg_s
        self.pred_gate_m = pred_gate_m
        self.sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES, contrastThreshold=0.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.rng = np.random.default_rng(seed)
        self.base_z = float(base_z)
        self.T_world_base = pose_matrix(*initial_pose, self.base_z)
        self.reference = None
        self.lost_frames = 0
        self.last_time_s = None
        self.last_match = None                                 # for visualization (vo_eval.py)
        self._wall_cache = None                                # wall points of the current frame
        self._yaw_calls, self._yaw_large = 0, []               # large yaw corrections awaiting confirmation

    # ---- Pose ----
    def get_pose(self):
        return planar_pose(self.T_world_base)

    def set_pose(self, x, y, yaw):
        """Prediction before update(): kept if tracking fails, and checked against with pred_gate_m"""
        self.T_world_base = pose_matrix(x, y, yaw, self.base_z)

    def rotate_yaw(self, d_yaw):
        """Rotate pose and keyframe about the robot position (so the next tracked frame keeps it)"""
        x, y, yaw = self.get_pose()
        self.T_world_base = pose_matrix(x, y, yaw + d_yaw, self.base_z)
        if self.reference is not None:
            rx, ry, ryaw = planar_pose(self.reference["T_world_base"])
            c, s = math.cos(d_yaw), math.sin(d_yaw)
            dx, dy = rx - x, ry - y
            self.reference["T_world_base"] = pose_matrix(x + c * dx - s * dy, y + s * dx + c * dy,
                                                         ryaw + d_yaw, self.base_z)

    def translate(self, dx, dy):
        """Shift pose and keyframe by (dx, dy) (so the next tracked frame keeps it)"""
        x, y, yaw = self.get_pose()
        self.T_world_base = pose_matrix(x + dx, y + dy, yaw, self.base_z)
        if self.reference is not None:
            rx, ry, ryaw = planar_pose(self.reference["T_world_base"])
            self.reference["T_world_base"] = pose_matrix(rx + dx, ry + dy, ryaw, self.base_z)

    # ---- Tracking ----
    def update(self, left_rgb, depth, valid, time_s):
        """Returns (x, y, yaw), q (diagnostics; q['ok'] if tracked)"""
        time_s = float(time_s)
        if self.last_time_s is not None and time_s <= self.last_time_s:
            raise ValueError("time_s must be strictly increasing")
        self.last_time_s = time_s
        depth, valid = np.asarray(depth, np.float32), np.asarray(valid, bool)
        gray, kp, desc = self._features(left_rgb)
        frame = (gray, kp, desc, depth, valid, time_s)
        q = dict(ok=False, status="initialized", features=len(kp), matches=0, usable_3d=0, inliers=0,
                 inlier_ratio=0.0, residual_median_m=np.nan, step_m=0.0, step_yaw_deg=0.0, reference_dt_s=np.nan,
                 new_keyframe=False, motion_source="stereo", reprojection_median_px=np.nan, refined=False)
        self.last_match = None
        if self.reference is None:
            self._set_reference(*frame)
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
            if (self._track_stereo(ref, frame, P, C, pok & cok, puv, cuv, dt, q)
                    or self._track_one_sided(ref, frame, P, C, pok, cok, puv, cuv, dt, q)):
                self.lost_frames = 0
                return self.get_pose(), q

        self.lost_frames += 1
        if self.lost_frames >= MAX_LOST_FRAMES:          # keep the pose, restart the keyframe
            pts = np.array([k.pt for k in kp]).reshape(-1, 2)
            if backproject_to_base(pts, depth, valid, self.K, self.T_base_cam,
                                   self.min_depth, self.max_depth)[1].sum() >= self.min_inliers:
                self._set_reference(*frame)               # only a frame with depth can serve as keyframe
                self.lost_frames = 0
                q.update(status="reinitialized", new_keyframe=True)
        return self.get_pose(), q

    def _track_stereo(self, ref, frame, P, C, good, puv, cuv, dt, q):
        """Depth in both frames: ground-plane RANSAC + reprojection refinement"""
        gray = frame[0]
        P, C = P[good], C[good]
        p, c = P[:, :2], C[:, :2]                              # ground plane
        q.update(usable_3d=len(p), status="few_depth_pairs")
        if len(p) < self.min_inliers:
            return False
        q["status"] = "ransac_failed"
        fit = ransac_rigid_2d(p, c, self.threshold_m, RANSAC_ITERATIONS, self.min_inliers, rng=self.rng)
        if fit is None:
            return False
        R, t, mask = fit
        R2, t2 = self._refine_reprojection(P[mask], C[mask], puv[good][mask], cuv[good][mask], R, t)
        mask2 = np.linalg.norm(p @ R2.T + t2 - c, axis=1) <= self.threshold_m
        q["refined"] = bool((mask & mask2).sum() >= REFINE_MIN_SUPPORT * mask.sum())   # keeps the RANSAC inliers?
        if q["refined"]:
            R, t, mask = R2, t2, mask2
        res = np.linalg.norm(p @ R.T + t - c, axis=1)
        q.update(inliers=int(mask.sum()), inlier_ratio=float(mask.mean()),
                 residual_median_m=float(np.median(res[mask])))
        self.last_match = dict(ref_gray=ref["gray"], cur_gray=gray, ref_uv=puv[good], cur_uv=cuv[good], inliers=mask)
        T_cur_ref = np.eye(4)                                  # X_cur = T_cur_ref · X_ref
        T_cur_ref[:2, :2], T_cur_ref[:2, 3] = R, t
        x, y, yaw, step, dyaw = self._pose_from_motion(ref, T_cur_ref)
        q.update(step_m=step, step_yaw_deg=dyaw)
        max_step, max_yaw = self._motion_limits(dt)
        if q["inlier_ratio"] < self.min_inlier_ratio:
            q["status"] = "low_inlier_ratio"
            return False
        if step > max_step or dyaw > max_yaw:
            q["status"] = "implausible_motion"
            return False
        if self._disagrees_with_prediction(x, y, yaw, q):
            q["status"] = "rejected_vs_prediction"             # a failure: PnP may still succeed
            return False
        self.T_world_base = pose_matrix(x, y, yaw, self.base_z)
        new_kf = (step > KF_STEP_M or dyaw > KF_YAW_DEG
                  or mask.sum() < KF_MIN_INLIERS or q["inlier_ratio"] < KF_MIN_INLIER_RATIO)
        if new_kf:
            self._set_reference(*frame)
        q.update(ok=True, status="tracked", new_keyframe=new_kf)
        return True

    def _track_one_sided(self, ref, frame, P, C, pok, cok, puv, cuv, dt, q):
        """Fallback: one frame's depth + the other frame's pixels (PnP); most inliers wins"""
        candidates = []
        for name, points, source_uv, target_uv, usable, reverse in (
                ("reference_depth", P, puv, cuv, pok, False),
                ("current_depth", C, cuv, puv, cok, True)):
            fit = self._one_sided_motion(points[usable], source_uv[usable], target_uv[usable])
            if fit is None:
                continue
            T, mask, residual_px = fit
            if reverse:
                T = np.linalg.inv(T)                           # current-from-reference
            x, y, yaw, step, dyaw = self._pose_from_motion(ref, T)
            max_step, max_yaw = self._motion_limits(dt)
            if step > max_step or dyaw > max_yaw or self._disagrees_with_prediction(x, y, yaw, {}):
                continue
            candidates.append((int(mask.sum()), -residual_px, name, usable, mask, x, y, yaw, step, dyaw))
        if not candidates:
            return False
        count, neg_residual, name, usable, mask, x, y, yaw, step, dyaw = max(candidates, key=lambda c: c[:2])
        self.T_world_base = pose_matrix(x, y, yaw, self.base_z)
        self.last_match = dict(ref_gray=ref["gray"], cur_gray=frame[0], ref_uv=puv[usable], cur_uv=cuv[usable],
                               inliers=mask)
        new_kf = bool(cok.sum() >= self.min_inliers)           # only if the current frame has depth
        if new_kf:
            self._set_reference(*frame)
        q.update(ok=True, status="tracked", motion_source=name, usable_3d=int(usable.sum()),
                 inliers=count, inlier_ratio=float(mask.mean()), residual_median_m=np.nan,
                 reprojection_median_px=-neg_residual, step_m=step, step_yaw_deg=dyaw, new_keyframe=new_kf)
        return True

    def _one_sided_motion(self, points, source_uv, target_uv):
        """PnP + RANSAC → planar motion, re-checked in pixels. Returns (T, mask, median px error) or None"""
        if len(points) < self.min_inliers:
            return None
        if min(np.linalg.eigvalsh(np.cov(target_uv.T))) < 16.0:
            return None                                        # collinear features
        try:
            ok, rvec, tvec, indices = cv2.solvePnPRansac(
                np.ascontiguousarray(points, dtype=np.float64),
                np.ascontiguousarray(target_uv, dtype=np.float64), self.K, None,
                iterationsCount=RANSAC_ITERATIONS, reprojectionError=3.0,
                confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
            if not ok or indices is None or len(indices) < self.min_inliers:
                return None
            ids = indices.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(points[ids], target_uv[ids], self.K, None, rvec, tvec)
            camera_R, _ = cv2.Rodrigues(rvec)
        except cv2.error:
            return None
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = camera_R, tvec.ravel()
        T = self.T_base_cam @ T
        if not np.isfinite(T).all():
            return None
        tilt = math.acos(float(np.clip(T[2, 2], -1.0, 1.0)))
        if tilt > math.radians(10.0) or abs(T[2, 3]) > 0.06:
            return None
        T = pose_matrix(T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0]))
        transformed = points @ T[:3, :3].T + T[:3, 3]
        camera = transformed @ self.T_cam_base[:3, :3].T + self.T_cam_base[:3, 3]
        residual = np.linalg.norm(self._project(transformed) - target_uv, axis=1)
        mask = (camera[:, 2] > 1e-3) & np.isfinite(residual) & (residual <= 3.0)
        if mask.sum() < self.min_inliers or mask.mean() < self.min_inlier_ratio:
            return None
        if any(min(np.linalg.eigvalsh(np.cov(uv[mask].T))) < 16.0 for uv in (source_uv, target_uv)):
            return None                                        # inliers must span the image
        return T, mask, float(np.median(residual[mask]))

    def _disagrees_with_prediction(self, x, y, yaw, q):
        """True if (x, y, yaw) is far from the prediction (set_pose); off when pred_gate_m is None"""
        if self.pred_gate_m is None:
            return False
        px, py, pyaw = self.get_pose()
        d_pos, d_yaw = math.hypot(x - px, y - py), math.degrees(abs(wrap_angle(yaw - pyaw)))
        q.update(pred_diff_m=d_pos, pred_diff_deg=d_yaw)
        return d_pos > self.pred_gate_m or d_yaw > PRED_GATE_DEG

    def _pose_from_motion(self, ref, T_cur_ref):
        """World pose of the current frame and its step from the keyframe"""
        x, y, yaw = planar_pose(ref["T_world_base"] @ np.linalg.inv(T_cur_ref))
        px, py, pyaw = planar_pose(ref["T_world_base"])
        return x, y, yaw, math.hypot(x - px, y - py), math.degrees(abs(wrap_angle(yaw - pyaw)))

    def _features(self, rgb):
        gray = cv2.cvtColor(np.asarray(rgb)[:, :, :3], cv2.COLOR_RGB2GRAY)
        kp, desc = self.sift.detectAndCompute(gray, None)
        return gray, kp, desc

    def _match(self, desc_ref, desc_cur):
        """Lowe ratio test, one-to-one"""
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
        max_step, max_yaw = MAX_STEP_M, MAX_STEP_YAW_DEG
        if self.max_speed_mps is not None:
            max_step = min(max_step, self.max_speed_mps * dt + MOTION_MARGIN_M)
        if self.max_yaw_rate_deg_s is not None:
            max_yaw = min(max_yaw, self.max_yaw_rate_deg_s * dt + YAW_MARGIN_DEG)
        return max_step, max_yaw

    def _set_reference(self, gray, kp, desc, depth, valid, time_s):
        self.reference = dict(gray=gray, kp=kp, desc=desc, depth=depth, valid=valid,
                              time_s=time_s, T_world_base=self.T_world_base.copy())

    # ---- Reprojection refinement ----
    def _project(self, X_base):
        """Base-frame points → pixels"""
        c = X_base @ self.T_cam_base[:3, :3].T + self.T_cam_base[:3, 3]
        z = np.maximum(c[:, 2], 1e-3)
        return np.column_stack((self.K[0, 0] * c[:, 0] / z + self.K[0, 2],
                                self.K[1, 1] * c[:, 1] / z + self.K[1, 2]))

    def _reproj_residual(self, p, P, C, puv, cuv):
        """Symmetric reprojection residual [px] for motion p = (tx, ty, yaw)"""
        R, t = _rot_z(p[2]), np.array([p[0], p[1], 0.0])
        a = self._project(P @ R.T + t) - cuv
        b = self._project((C - t) @ R) - puv
        return np.concatenate([a.ravel(), b.ravel()])

    def _refine_reprojection(self, P, C, puv, cuv, R2, t2):
        """Gauss–Newton (Huber weights) from the RANSAC solution; returns refined (R, t)"""
        p = np.array([t2[0], t2[1], math.atan2(R2[1, 0], R2[0, 0])])
        eps = 1e-4
        for _ in range(REFINE_ITERS):
            r = self._reproj_residual(p, P, C, puv, cuv)
            J = np.empty((len(r), 3))
            for k in range(3):
                dp = np.zeros(3); dp[k] = eps
                J[:, k] = (self._reproj_residual(p + dp, P, C, puv, cuv) - r) / eps
            a = np.abs(r)
            w = np.where(a <= HUBER_PX, 1.0, HUBER_PX / np.maximum(a, 1e-12))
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

    # ---- Wall-based drift correction ----
    def _wall_xy(self, depth, valid):
        """Wall points of the current frame, computed once for both corrections"""
        key = (self.last_time_s, id(depth))
        if self._wall_cache is None or self._wall_cache[0] != key:
            xy = wall_points_xy(np.asarray(depth, np.float32), np.asarray(valid, bool), self.K, self.T_base_cam,
                                self.min_depth, self.max_depth, base_z=self.base_z)
            self._wall_cache = (key, xy)
        return self._wall_cache[1]

    def manhattan_yaw_correction(self, depth, valid):
        """Manhattan yaw: walls lie along the world axes, so yaw + wall angle must be a multiple of 90°.
        Large corrections must repeat; ambiguous ones (near 45°) are skipped. Returns an info dict"""
        self._yaw_calls += 1
        info = dict(yaw_ok=False, yaw_status="no_walls", yaw_segments=0, yaw_resid_deg=np.nan, yaw_corr_deg=0.0)
        ang, length = hough_wall_segments(self._wall_xy(depth, valid))
        info["yaw_segments"] = int(len(ang))
        if len(ang) == 0 or length.sum() < YAW_MIN_WALL_M:
            return info
        r = axis_residual(self.get_pose()[2] + ang)
        med = weighted_median(r, length)
        deg = math.degrees(med)
        info["yaw_resid_deg"] = deg
        if length[np.abs(axis_residual(r - med)) < math.radians(YAW_AGREE_DEG)].sum() / length.sum() < YAW_MIN_SUPPORT:
            info["yaw_status"] = "disagree"
            return info
        status = "corrected"
        if abs(deg) > YAW_MAX_CONFIRMED_DEG:
            info["yaw_status"] = "ambiguous"
            return info
        if abs(deg) > YAW_MAX_CORR_DEG:                        # large: apply only once it repeats
            self._yaw_large = [(k, v) for k, v in self._yaw_large if self._yaw_calls - k < YAW_CONFIRM_WINDOW]
            self._yaw_large.append((self._yaw_calls, deg))
            recent = [v for _, v in self._yaw_large[-YAW_CONFIRM_FRAMES:]]
            if len(recent) < YAW_CONFIRM_FRAMES or np.ptp(recent) > YAW_CONFIRM_SPREAD_DEG:
                info["yaw_status"] = "too_large"
                return info
            status = "corrected_confirmed"
        self._yaw_large = []
        self.rotate_yaw(-med)
        info.update(yaw_ok=True, yaw_status=status, yaw_corr_deg=-deg)
        return info

    def map_position_correction(self, depth, valid, map_lines, map_points, resolution):
        """Fit the current wall points to the map's wall lines at the current yaw (call before adding this frame
        to the map). Offsets up to MAP_MAX_CORR_M are applied with MAP_GAIN. Returns an info dict"""
        info = dict(map_ok=False, map_status="map_empty", map_lines=0, map_offset_m=np.nan, pos_dx_m=0.0, pos_dy_m=0.0)
        map_lines = np.asarray(map_lines, float).reshape(-1, 4)
        if not len(map_lines):
            return info
        reference = measured_map_lines(map_lines, map_points, resolution)
        points = downsample_xy(self._wall_xy(depth, valid))
        fit = match_map_walls(points, reference, self.get_pose(), uncertainty=resolution / 2)
        if fit is None:
            info["map_status"] = "map_alignment_failed"
            return info
        candidate, quality = fit
        x, y, _ = self.get_pose()
        dx, dy = candidate[0] - x, candidate[1] - y
        offset = math.hypot(dx, dy)
        info.update(map_lines=quality["lines"], map_offset_m=offset)
        if offset > MAP_MAX_CORR_M:
            info["map_status"] = "too_large"
            return info
        self.translate(MAP_GAIN * dx, MAP_GAIN * dy)
        info.update(map_ok=True, map_status="partial" if quality["rank"] < 2 else "map_matched",
                    pos_dx_m=float(MAP_GAIN * dx), pos_dy_m=float(MAP_GAIN * dy))
        return info

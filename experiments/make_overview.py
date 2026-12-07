"""Figure 1 images: one successful drive with the main setting (textured walls + projector, VO pose) (team member B)

    python -m experiments.make_overview              # first north-exit seed that meets all conditions
    python -m experiments.make_overview --seed 31 36    # try these seeds in order

The drive is the normal run_navigation.run(); its classes are wrapped only to record what happens (nothing changes).
Output (outputs/figure1/):
    hero.png                       oblique view (pitch 65°, plain floor, washed out) after the drive: VO trajectory with a
                                   halo, past poses every 7 s (faint), callout moments (solid), start, exit
    c1_pattern.png, c1_depth.png   band-pass pattern left image and our depth (TURBO, 0~3 m) with a near and a far wall
                                   in view (c1_raw.png: the same frame without the pattern)
    c2_vo.png                      raw left image with 25 of the SIFT inlier matches to the previous tracked frame
    c3_replan.png                  newly observed wall cells (orange) cut the previous A* path (gray dashed, X) → new path
    map_t25/50/100.png             occupancy map at 25/50/100% of the drive time
    anchors.json                   hero.png pixel positions of the robot at c1~c3, start and exit
"""
import argparse
import json
import os

import cv2
import numpy as np
import pybullet as p

import run_navigation as rn
from stereonav.config import Config
from stereonav.maze import cell_center

OUT = os.path.join("outputs", "figure1")
RED, BLUE, GRAY_WALL = (40, 40, 220), (200, 90, 20), (70, 70, 70)
REC = {}


# ---------------- Recording wrappers ----------------
class RecWorld(rn.SimWorld):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        REC["world"] = self

    def render_stereo(self, raw=False):
        res = super().render_stereo(raw)
        if raw:                                                # one call per perception cycle
            L, R, gt, cam, seg = res[:5]
            band, segb = gt[110:130, 40:280], seg[110:130, 40:280]
            wall = np.isin(segb, self.wall_ids).mean()
            wmask = np.isin(seg, self.wall_ids)
            near_frac = float((wmask & (gt < 1.0)).mean())          # near wall share of the image
            far_frac = float((wmask & (gt > 1.6) & (gt < 3.0)).mean())  # far wall (corridor / corner) share
            in_range = (gt > self.cfg.z_min) & (gt < 3.0)               # pixels the c1 depth panel can colour
            gpos, gyaw, _ = self.robot_pose()
            REC["renders"].append(dict(cam=tuple(np.array(c) for c in cam), gt_pose=(gpos[0], gpos[1], gyaw), L=L.copy(),
                                       wall=float(wall), band_mean=float(band.mean()), near=near_frac, far=far_frac, in_range=in_range,
                                       band_range=float(band.max() - band.min())))
        return res


class RecVO(rn.PlanarStereoVO):
    def update(self, left_rgb, depth, valid, time_s):
        pose, q = super().update(left_rgb, depth, valid, time_s)
        m = self.last_match
        REC["vo"].append(dict(raw=left_rgb.copy(), ok=q["ok"], depth=np.array(depth, np.float32), valid=np.array(valid),
                              match=None if m is None else {k: np.array(v) for k, v in m.items()}))
        return pose, q

    def get_pose(self):
        pose = super().get_pose()
        REC["last_pose"] = tuple(float(v) for v in pose)
        return pose


class RecMap(rn.OccupancyMap):
    def update(self, pts, cam):
        super().update(pts, cam)
        REC["frames"].append(dict(hits=self.hits.astype(np.int8), seen=self.seen.copy(),
                                  est=REC.get("last_pose"), path=None))
        REC["map"] = self


def rec_astar(blocked, cost, start, goal):
    res = _astar(blocked, cost, start, goal)
    if res is not None and REC["frames"]:
        REC["frames"][-1]["path"] = res
    return res


_astar = rn.astar
rn.SimWorld, rn.PlanarStereoVO, rn.OccupancyMap, rn.astar = RecWorld, RecVO, RecMap, rec_astar


def drive(seed, run_dir):
    REC.clear(); REC.update(renders=[], vo=[], frames=[])
    cfg = Config(seed=seed, wall_style="noise", projector=True, max_sim_sec=240)
    m = rn.run(cfg, record=False, out_dir=run_dir, verbose=False, pose_source="vo", pos_correct=True)
    return cfg, m


def path_len(path, res):
    if path is None or len(path) < 2:
        return None
    a = np.array(path, float)
    return float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum() * res)


def wall_cut_candidates(cfg, omap, crop=(4.8, 1.8), margin=0.35, min_new=3):
    """Moments where wall cells that became occupied this cycle lie on the previous cycle's A* path cells (exact, or
    within 1 cell) and the path changed — the old path is physically blocked by the new wall. Only moments where the
    robot and the cut fit in one c3 crop and at least min_new new wall cells are near the cut. Best first."""
    fr = REC["frames"]; cands = []
    for k in range(8, len(fr)):
        old, cur = fr[k - 1]["path"], fr[k]["path"]
        if old is None or cur is None or list(map(tuple, old)) == list(map(tuple, cur)):
            continue
        new_wall = (fr[k]["hits"] >= cfg.hit_thresh) & ~(fr[k - 1]["hits"] >= cfg.hit_thresh)
        if not new_wall.any():
            continue
        for tol in (0, 1):
            nw = cv2.dilate(new_wall.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 if tol else new_wall
            cut = [c for c in old if nw[c[0], c[1]]]
            if cut:
                break
        if not cut:
            continue
        xw, rxy = omap.to_world(cut[0]), np.array(fr[k]["est"][:2])
        fits = abs(xw[0] - rxy[0]) <= crop[0] - 2 * margin and abs(xw[1] - rxy[1]) <= crop[1] - 2 * margin
        r_, c_ = np.nonzero(new_wall)
        near = int((np.hypot(c_ - cut[0][1], r_ - cut[0][0]) * cfg.grid_res < 0.4).sum())
        if not fits or near < min_new:
            continue
        change = abs(path_len(cur, cfg.grid_res) - path_len(old, cfg.grid_res)) +             len(set(map(tuple, cur)) ^ set(map(tuple, old))) * cfg.grid_res
        cands.append(dict(k=k, new_wall=new_wall, cut=cut, near=near, change=change, tol=tol,
                          score=change + 0.3 * near - 2.0 * tol))
    return sorted(cands, key=lambda c: -c["score"])


def select_moments(cfg, min_density=0.5):
    """c1 < c2 < c3 in time. c3: a new wall blocks the previous path. c1 (before c3): a near and a far wall in view with
    the densest depth. c2 (between c1 and c3): the clearest VO matches. Returns dict or None"""
    renders, vos = REC["renders"], REC["vo"]

    def flow(k):
        mt = vos[k]["match"]
        if not vos[k]["ok"] or mt is None or mt["inliers"].sum() < 30:
            return -1
        return float(np.median(np.linalg.norm(mt["cur_uv"][mt["inliers"]] - mt["ref_uv"][mt["inliers"]], axis=1)))
    density = lambda k: float((vos[k]["valid"] & renders[k]["in_range"]).sum() / max(renders[k]["in_range"].sum(), 1))
    best = None
    for c3 in wall_cut_candidates(cfg, REC["map"]):
        k3 = c3["k"]
        c1s = [k for k in range(12, k3 - 1) if renders[k]["near"] > 0.04 and renders[k]["far"] > 0.04]   # after 3 s
        for k1 in sorted(c1s, key=lambda k: -density(k)):
            c2s = [k for k in range(k1 + 1, k3) if flow(k) >= 4]
            if not c2s:
                continue
            if best is None or density(k1) > best["density1"]:   # densest c1 over all c3 candidates
                good = [k for k in c2s if 5 <= flow(k) <= 15]     # readable arrows: median motion 5–15 px, most inliers
                k2 = max(good, key=lambda k: vos[k]["match"]["inliers"].sum()) if good else                     min(c2s, key=lambda k: abs(flow(k) - 10))
                best = dict(k1=k1, k2=k2, k3=k3, new_wall=c3["new_wall"], cut=c3["cut"], density1=density(k1),
                            flow=flow, tol=c3["tol"], near=c3["near"])
            break
    if best is not None and best["density1"] >= min_density:
        return best
    if best is not None:
        print("  densest c1 depth %.0f%% < %.0f%%" % (100 * best["density1"], 100 * min_density))
    return None


# ---------------- Hero render ----------------
def view_proj(eye, target, W, H, fov=38.0, near=0.1, far=40.0):
    V = p.computeViewMatrix(eye, target, [0, 0, 1])
    P = p.computeProjectionMatrixFOV(fov, W / H, near, far)
    return V, P, np.array(V).reshape(4, 4).T, np.array(P).reshape(4, 4).T, near, far


def project(X, Vm, Pm, W, H, near, far):
    """World points (N,3) → pixel (N,2), linear depth (N,)"""
    X = np.atleast_2d(np.asarray(X, float))
    clip = (Pm @ Vm @ np.c_[X, np.ones(len(X))].T).T
    ndc = clip[:, :3] / clip[:, 3:4]
    px = np.c_[(ndc[:, 0] + 1) / 2 * W, (1 - ndc[:, 1]) / 2 * H]
    zb = (ndc[:, 2] + 1) / 2
    return px, far * near / (far - (far - near) * zb)


def hero_view(cfg, goal_xy, W, H, pitch):
    """Camera looking from the south at `pitch`, as close as possible with the whole maze and the exit inside"""
    maze_w, maze_h = cfg.maze_w * cfg.cell, cfg.maze_h * cfg.cell
    pts = np.array([[x, y, z] for x in (0, maze_w) for y in (0, maze_h) for z in (0, cfg.wall_h)]
                   + [[goal_xy[0], goal_xy[1], 0], [goal_xy[0], goal_xy[1], 0.3]])
    center = np.array([maze_w / 2, maze_h / 2, 0.0])
    el = np.radians(pitch)
    for dist in np.arange(5.0, 20.0, 0.1):
        eye = center + dist * np.array([0, -np.cos(el), np.sin(el)])
        V, P, Vm, Pm, near, far = view_proj(eye, center, W, H)
        px, _ = project(pts, Vm, Pm, W, H, near, far)
        if px[:, 0].min() > 0.04 * W and px[:, 0].max() < 0.96 * W and px[:, 1].min() > 0.04 * H                 and px[:, 1].max() < 0.96 * H:
            return V, P, Vm, Pm, near, far


def densify(est, step=0.02):
    xy = np.array([e[:2] for e in est])
    dense = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(int(np.linalg.norm(b - a) / step), 1)
        dense += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(dense)


def wall_hidden(Xs, Vm, Pm, W, H, near, far, zbuf, seg, wall_ids):
    """Pixels of Xs and whether each point is hidden behind a wall (the robot body does not count)"""
    px, z = project(Xs, Vm, Pm, W, H, near, far)
    u = np.clip(px[:, 0].astype(int), 0, W - 1); v = np.clip(px[:, 1].astype(int), 0, H - 1)
    zlin = far * near / (far - (far - near) * zbuf[v, u])
    return px, (z > zlin + 0.03) & np.isin(seg[v, u], wall_ids)


def trajectory_occlusion(cfg, world, goal_xy, est, pitch=65.0, last_m=2.5):
    """Quick low-res hero render: share of the trajectory hidden by walls, overall and in the last `last_m` metres"""
    W, H = 750, 480
    V, P, Vm, Pm, near, far = hero_view(cfg, goal_xy, W, H, pitch)
    img = p.getCameraImage(W, H, V, P, renderer=p.ER_TINY_RENDERER)
    zbuf, seg = np.reshape(img[3], (H, W)), np.reshape(img[4], (H, W))
    dense = densify(est)
    _, hid = wall_hidden(np.c_[dense, np.full(len(dense), 0.02)], Vm, Pm, W, H, near, far, zbuf, seg, world.wall_ids)
    n_last = int(last_m / 0.02)
    return float(hid.mean()), float(hid[-n_last:].mean())


def hero(cfg, world, goal_xy, est, key_frames, W=1500, H=960, pitch=65.0, icon_every_s=7.0):
    V, P, Vm, Pm, near, far = hero_view(cfg, goal_xy, W, H, pitch)
    p.changeVisualShape(0, -1, textureUniqueId=-1, rgbaColor=[0.9, 0.9, 0.9, 1])   # figure only: plain floor (plane = body 0)
    img = p.getCameraImage(W, H, V, P, renderer=p.ER_TINY_RENDERER, shadow=1, lightDirection=[-2, -4, 8])
    rgb = cv2.cvtColor(np.reshape(img[2], (H, W, 4))[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
    zbuf = np.reshape(img[3], (H, W))
    seg = np.reshape(img[4], (H, W))
    proj = lambda X: project(X, Vm, Pm, W, H, near, far)

    def visible(X):
        px, hid = wall_hidden(X, Vm, Pm, W, H, near, far, zbuf, seg, world.wall_ids)
        return px, ~hid

    out = cv2.addWeighted(rgb, 0.6, np.full_like(rgb, 255), 0.4, 0)   # washed-out background for the overlays
    robot = seg == world.husky
    out[robot] = rgb[robot]                                    # the robot keeps its simulator look

    cam_z = 0.45 * cfg.robot_scale + 0.1
    def frustum(x, y, yaw):
        f, l = np.array([np.cos(yaw), np.sin(yaw), 0]), np.array([-np.sin(yaw), np.cos(yaw), 0])
        a = np.array([x, y, cam_z]); d, hw, hh = 0.22, 0.13, 0.09
        base = [a + d * f + s1 * hw * l + s2 * hh * np.array([0, 0, 1]) for s1, s2 in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        P2, _ = proj(np.array([a] + base))
        return P2.astype(int)
    def draw_icon(canvas, P2, color, th):
        for i in range(1, 5):
            cv2.line(canvas, tuple(P2[0]), tuple(P2[i]), color, th, cv2.LINE_AA)
        cv2.polylines(canvas, [P2[1:]], True, color, th, cv2.LINE_AA)

    # past poses every icon_every_s (faint)
    step = int(round(icon_every_s / cfg.perceive_dt))
    faint = out.copy()
    for k in range(step, len(est) - 1, step):
        if k not in key_frames and np.hypot(*(np.array(est[k][:2]) - goal_xy)) > 1.0:   # only the robot at the exit
            draw_icon(faint, frustum(*est[k]), (90, 60, 30), 2)
    out = cv2.addWeighted(faint, 0.5, out, 0.5, 0)

    # trajectory on the floor with a white halo, hidden where a wall is in front
    dense = densify(est)
    px, vis = visible(np.c_[dense, np.full(len(dense), 0.02)])
    segs = [(tuple(px[i].astype(int)), tuple(px[i + 1].astype(int))) for i in range(len(dense) - 1) if vis[i] and vis[i + 1]]
    for th, col in ((12, (255, 255, 255)), (5, RED)):
        for q0, q1 in segs:
            cv2.line(out, q0, q1, col, th, cv2.LINE_AA)

    # callout moments (solid icons)
    for k in sorted(set(key_frames)):
        P2 = frustum(*est[k])
        draw_icon(out, P2, (255, 255, 255), 6)
        draw_icon(out, P2, (90, 50, 10), 3)

    # start (blue square), exit (green star, on top of the robot)
    s = cell_center((0, 0), cfg.cell); h = 0.18
    sq, _ = proj(np.array([[s[0] - h, s[1] - h, 0.01], [s[0] + h, s[1] - h, 0.01], [s[0] + h, s[1] + h, 0.01],
                           [s[0] - h, s[1] + h, 0.01]]))
    cv2.fillPoly(out, [sq.astype(int)], (200, 110, 30)); cv2.polylines(out, [sq.astype(int)], True, (120, 50, 0), 2, cv2.LINE_AA)
    g, _ = proj(np.array([[goal_xy[0], goal_xy[1], 0.02]]))
    c = g[0]; R1, R2 = 26, 11
    star = np.array([[c[0] + (R1 if i % 2 == 0 else R2) * np.sin(i * np.pi / 5),
                      c[1] - (R1 if i % 2 == 0 else R2) * np.cos(i * np.pi / 5)] for i in range(10)], int)
    cv2.polylines(out, [star], True, (255, 255, 255), 6, cv2.LINE_AA)
    cv2.fillPoly(out, [star], (60, 180, 40)); cv2.polylines(out, [star], True, (20, 90, 10), 2, cv2.LINE_AA)
    return out, proj, s


# ---------------- Map drawing ----------------
def map_canvas(cfg, omap, hits, seen, xr, yr, s):
    """Occupancy map in the world window xr × yr [m] at s px/m (north up)"""
    W, H = int(round((xr[1] - xr[0]) * s)), int(round((yr[1] - yr[0]) * s))
    X = xr[0] + (np.arange(W) + 0.5) / s; Y = yr[1] - (np.arange(H) + 0.5) / s
    cols = ((X - omap.gx0) / cfg.grid_res).astype(int); rows = ((Y - omap.gy0) / cfg.grid_res).astype(int)
    img = np.full((H, W, 3), 255, np.uint8)
    cin = (cols >= 0) & (cols < omap.gn_x); rin = (rows >= 0) & (rows < omap.gn_y)
    rr, cc = np.meshgrid(np.where(rin, rows, 0), np.where(cin, cols, 0), indexing="ij")
    inside = rin[:, None] & cin[None, :]
    occ = (hits >= cfg.hit_thresh)[rr, cc] & inside
    unseen = (~seen)[rr, cc] & inside
    img[unseen] = 236
    img[occ] = GRAY_WALL
    to_px = lambda xy: np.c_[(np.asarray(xy)[:, 0] - xr[0]) * s, (yr[1] - np.asarray(xy)[:, 1]) * s]
    return img, to_px


def dashed(img, pts, color, th, on=14, off=9):
    pts = np.asarray(pts, float)
    draw, left = True, on
    for a, b in zip(pts[:-1], pts[1:]):
        seg = np.linalg.norm(b - a); pos = 0.0
        while pos < seg:
            l = min(left, seg - pos)
            q0, q1 = a + (b - a) * pos / seg, a + (b - a) * (pos + l) / seg
            if draw:
                cv2.line(img, tuple(q0.astype(int)), tuple(q1.astype(int)), color, th, cv2.LINE_AA)
            pos += l; left -= l
            if left <= 1e-6:
                draw = not draw; left = on if draw else off


def robot_marker(img, pxy, yaw, r):
    c = tuple(np.asarray(pxy).astype(int))
    cv2.circle(img, c, r, (30, 150, 250), -1, cv2.LINE_AA); cv2.circle(img, c, r, (20, 20, 20), 2, cv2.LINE_AA)
    tip = (int(c[0] + 1.8 * r * np.cos(yaw)), int(c[1] - 1.8 * r * np.sin(yaw)))
    cv2.line(img, c, tip, (20, 20, 20), 3, cv2.LINE_AA)


def cells_to_world(omap, path):
    return np.array([omap.to_world(c) for c in path]) if path is not None else None


# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="+", default=[7, 31, 36, 22, 26, 30, 43],
                    help="candidate seeds, tried in order (default: exits on the north wall, so start is at the bottom "
                         "and the exit at the top of the figure); the first that meets all conditions is used")
    ap.add_argument("--min-c1-density", type=float, default=0.5,
                    help="c1 depth must cover at least this share of the pixels within 3 m")
    ap.add_argument("--max-hidden", type=float, default=0.10,
                    help="max share of the hero trajectory hidden by walls (the last 2.5 m must be fully visible)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    run_dir = os.path.join(OUT, "_run")
    for seed in a.seed:
        cfg, m = drive(seed, run_dir)
        sel = select_moments(cfg, a.min_c1_density) if m["reached"] else None
        if sel:                                                # trajectory near the exit must not be hidden by walls
            g = rn.farthest_cell(rn.make_maze(cfg.maze_w, cfg.maze_h, seed), (0, 0))
            gxy = cell_center(g, cfg.cell) + np.array(rn.STEP[rn.maze_exit_side(
                rn.make_maze(cfg.maze_w, cfg.maze_h, seed), g)], float) * (0.5 * cfg.cell + rn.EXIT_OUT_M)
            hid_all, hid_last = trajectory_occlusion(cfg, REC["world"], gxy, [f["est"] for f in REC["frames"]])
            print("  trajectory hidden by walls: %.1f%% overall, %.1f%% of the last 2.5 m" % (100 * hid_all,
                                                                                            100 * hid_last))
            if hid_last > 0 or hid_all > a.max_hidden:
                sel = None
        print("seed %d: reached=%s t=%.1fs collisions=%d | %s" % (
            seed, m["reached"], m["sim_time_s"], m["collisions"],
            "c1 %.2fs (depth %.0f%% of in-range pixels) → c2 %.2fs → c3 %.2fs (overlap tol %d, %d new wall cells near cut)" % (
                sel["k1"] * cfg.perceive_dt, 100 * sel["density1"], sel["k2"] * cfg.perceive_dt,
                sel["k3"] * cfg.perceive_dt, sel["tol"], sel["near"]) if sel else "conditions not met"), flush=True)
        if sel:
            break
    else:
        raise SystemExit("no seed met the conditions")

    world, omap, frames, renders, vos = REC["world"], REC["map"], REC["frames"], REC["renders"], REC["vo"]
    N = len(frames); dt = cfg.perceive_dt
    est = [f["est"] for f in frames]
    goal = rn.farthest_cell(rn.make_maze(cfg.maze_w, cfg.maze_h, seed), (0, 0))
    side = rn.maze_exit_side(rn.make_maze(cfg.maze_w, cfg.maze_h, seed), goal)
    goal_xy = cell_center(goal, cfg.cell) + np.array(rn.STEP[side], float) * (0.5 * cfg.cell + rn.EXIT_OUT_M)

    k1, k2, k3, new_wall, cut, flow = sel["k1"], sel["k2"], sel["k3"], sel["new_wall"], sel["cut"], sel["flow"]

    # ---- c1: near + far wall in view, densest depth; band-pass pattern image + our depth ----
    cv2.imwrite(os.path.join(OUT, "c1_pattern.png"),
                cv2.resize(cv2.cvtColor(renders[k1]["L"], cv2.COLOR_RGB2BGR), (960, 720), interpolation=cv2.INTER_LINEAR))
    depth, valid = vos[k1]["depth"], vos[k1]["valid"]
    dvis = cv2.applyColorMap(np.clip(depth / 3.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dvis[~valid] = 0
    cv2.imwrite(os.path.join(OUT, "c1_depth.png"), cv2.resize(dvis, (960, 720), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(os.path.join(OUT, "c1_raw.png"),                # same frame without the pattern, for comparison
                cv2.resize(cv2.cvtColor(vos[k1]["raw"], cv2.COLOR_RGB2BGR), (960, 720), interpolation=cv2.INTER_LINEAR))

    # ---- c2: VO inlier matches between c1 and c3 ----
    mt = vos[k2]["match"]; inl = mt["inliers"]
    ru, cu = mt["ref_uv"][inl], mt["cur_uv"][inl]
    band_h = cfg.cam_w * 3 // 8                                # 8:3 crop of the 4:3 image
    y0 = max(range(0, cfg.cam_h - band_h + 1, 4), key=lambda y: ((cu[:, 1] >= y) & (cu[:, 1] < y + band_h)).sum())
    inb = np.where((cu[:, 1] >= y0 + 4) & (cu[:, 1] < y0 + band_h - 4))[0]
    pick = [inb[np.argmin(cu[inb, 0])]]                        # 25 spread-out matches (farthest point sampling)
    while len(pick) < min(25, len(inb)):
        d = np.min(np.linalg.norm(cu[inb][:, None] - cu[pick][None], axis=2), axis=1)
        pick.append(inb[int(np.argmax(d))])
    S = 3
    im2 = cv2.resize(cv2.cvtColor(vos[k2]["raw"], cv2.COLOR_RGB2BGR), None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR)
    for th, col in ((9, (255, 255, 255)), (5, (40, 200, 50))):
        for i in pick:
            a_, b_ = tuple((ru[i] * S).astype(int)), tuple((cu[i] * S).astype(int))
            cv2.arrowedLine(im2, a_, b_, col, th, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(im2, a_, th // 2 + 3, col, -1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, "c2_vo.png"), im2[y0 * S:(y0 + band_h) * S])

    # ---- c3: a newly observed wall cuts the previous A* path → new path ----
    f3, f3p = frames[k3], frames[k3 - 1]
    new_w, old_w = cells_to_world(omap, f3["path"]), cells_to_world(omap, f3p["path"])
    xw = omap.to_world(cut[0])                                 # first place along the old path where the new wall cuts it
    rx, ry, ryaw = f3["est"]
    print("c3 t=%.2fs robot (%.2f, %.2f) | cut at (%.2f, %.2f), %d new wall cells | old %.2f m → new %.2f m" % (
        k3 * dt, rx, ry, xw[0], xw[1], int(new_wall.sum()), path_len(f3p["path"], cfg.grid_res),
        path_len(f3["path"], cfg.grid_res)))
    ww, hh = 4.8, 1.8
    near_pts = [np.array([[rx, ry], xw])] + [w[np.linalg.norm(w - [rx, ry], axis=1) < 2.0] for w in (new_w, old_w)]
    cxy = np.vstack(near_pts).mean(0)
    lo = np.maximum([rx, ry], xw) - [ww / 2 - 0.35, hh / 2 - 0.35]   # keep the robot and the X inside
    hi = np.minimum([rx, ry], xw) + [ww / 2 - 0.35, hh / 2 - 0.35]
    cxy = np.clip(cxy, lo, hi) if np.all(lo <= hi) else (np.array([rx, ry]) + xw) / 2
    xr, yr = (cxy[0] - ww / 2, cxy[0] + ww / 2), (cxy[1] - hh / 2, cxy[1] + hh / 2)
    img3, to_px = map_canvas(cfg, omap, f3["hits"], f3["seen"], xr, yr, 200)
    nwr, nwc = np.nonzero(new_wall)                            # new wall cells in orange
    for r_, c_ in zip(nwr, nwc):
        q = to_px([omap.to_world((r_, c_))])[0]; h_ = cfg.grid_res * 200 / 2
        cv2.rectangle(img3, (int(q[0] - h_), int(q[1] - h_)), (int(q[0] + h_), int(q[1] + h_)), (0, 140, 255), -1)
    dashed(img3, to_px(old_w), (150, 150, 150), 4)
    cv2.polylines(img3, [to_px(new_w).astype(int)], False, BLUE, 5, cv2.LINE_AA)
    xp = to_px([xw])[0].astype(int); L_ = 13
    for th, col in ((9, (255, 255, 255)), (5, (30, 30, 30))):
        cv2.line(img3, (xp[0] - L_, xp[1] - L_), (xp[0] + L_, xp[1] + L_), col, th, cv2.LINE_AA)
        cv2.line(img3, (xp[0] - L_, xp[1] + L_), (xp[0] + L_, xp[1] - L_), col, th, cv2.LINE_AA)
    robot_marker(img3, to_px([[rx, ry]])[0], ryaw, 18)
    cv2.imwrite(os.path.join(OUT, "c3_replan.png"), img3)

    # ---- maps at 25/50/100% ----
    xr, yr = (-0.7, 5.7), (-0.5, 5.5)                          # 6.4 × 6.0 m = 16:15
    for pct in (25, 50, 100):
        k = int(round(pct / 100 * (N - 1)))
        f = frames[k]
        img, to_px = map_canvas(cfg, omap, f["hits"], f["seen"], xr, yr, 150)
        traj = np.array([e[:2] for e in est[:k + 1]])
        if len(traj) > 1:
            cv2.polylines(img, [to_px(traj).astype(int)], False, RED, 4, cv2.LINE_AA)
        if f["path"] is not None:
            dashed(img, to_px(cells_to_world(omap, f["path"])), BLUE, 4)
        robot_marker(img, to_px([est[k][:2]])[0], est[k][2], 13)
        cv2.imwrite(os.path.join(OUT, "map_t%d.png" % pct), img)

    # ---- hero + anchors ----
    img, proj, start_xy = hero(cfg, world, goal_xy, est, [k1, k2, k3])
    cv2.imwrite(os.path.join(OUT, "hero.png"), img)
    to_hero = lambda xy, z: [round(float(v), 1) for v in proj(np.array([[xy[0], xy[1], z]]))[0][0]]
    anchors = {"seed": seed, "image_size": [img.shape[1], img.shape[0]],
               "start": {"world": [float(start_xy[0]), float(start_xy[1])], "px": to_hero(start_xy, 0.0)},
               "exit": {"world": [float(goal_xy[0]), float(goal_xy[1])], "px": to_hero(goal_xy, 0.0)}}
    for name, k in (("c1", k1), ("c2", k2), ("c3", k3)):
        e = est[k]
        anchors[name] = {"time_s": k * dt, "world": [e[0], e[1]], "px": to_hero(e, 0.15)}
    anchors["c3"].update(cut_world=[float(xw[0]), float(xw[1])], cut_px=to_hero(xw, 0.0),
                         new_wall_cells=int(new_wall.sum()))
    json.dump(anchors, open(os.path.join(OUT, "anchors.json"), "w"), indent=2)
    print(json.dumps(anchors, indent=2))
    print("metrics: reached=%s sim_time=%.1fs collisions=%d vo_rmse=%.3f" % (m["reached"], m["sim_time_s"],
                                                                            m["collisions"], m["vo_pos_err_rmse_m"]))


if __name__ == "__main__":
    main()

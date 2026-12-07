"""Figure 2 images: every pipeline stage at one perception cycle of a successful drive (team member B)

    python -m experiments.make_pipeline                 # first candidate seed that meets all conditions
    python -m experiments.make_pipeline --seed 31 36    # try these seeds in order

Same setting as Figure 1 (textured walls + projector, VO pose with yaw/position correction), but a different seed.
The drive is the normal run_navigation.run(); the classes are wrapped only to record (see make_overview.py).
The cycle: a corridor end / corner in view — a near and a far wall, all walls within 0.3~2 m, some floor —
with stereo VO tracking and an A* path. Ground truth is used only to pick the cycle.

Output (outputs/figure2/), 4:3 images are 640×480 (camera 320×240 ×2)
    raw_L.png, raw_R.png    camera images before the pattern is projected
    patterned_L.png         left image with the band-pass pattern (stereo input)
    pyramid_ncc.png         coarse level (160×120) disparity as depth, TURBO 0~3 m like depth.png, nearest upscaling
    depth.png               final depth (TURBO, 0~3 m, invalid pixels black)
    sift.png                raw left image with the 150 strongest SIFT keypoints
    ransac.png (8:3)        previous tracked frame | current frame, inlier matches green, outliers red
    map.png (16:15)         occupancy map at this cycle + estimated pose, field of view (2 m) and A* path
    follow.png (16:10)      close-up: A* path, 0.35 m lookahead circle and point, robot heading
    chase.png (16:10)       simulator view from behind the robot (walls in view) with the A* path and lookahead point
                            on the floor ahead. The path is drawn relative to the robot (estimated pose → path), placed at
                            the true robot pose, so the VO error does not push it into a wall
    info.json               seed, time and numbers of the cycle
"""
import argparse
import json
import os

import cv2
import numpy as np

import experiments.make_overview as mo
from experiments.make_overview import REC, cells_to_world, dashed, map_canvas, robot_marker
from stereonav.config import Config
from stereonav.stereo import StereoMatcher

OUT = os.path.join("outputs", "figure2")
BLUE, GREEN, RED, ORANGE = (200, 90, 20), (40, 190, 50), (40, 40, 220), (0, 140, 255)
S = 2                                                          # 320×240 → 640×480


class RecWorld2(mo.RecWorld):
    """Also keeps both images before and after the pattern (the projector is applied left first, then right)"""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        apply = self.projector.apply

        def rec_apply(rgb, depth, side):
            out = apply(rgb, depth, side)
            REC.setdefault("_cur", {})["raw_L" if side > 0 else "raw_R"] = rgb.copy()
            REC["_cur"]["pat_L" if side > 0 else "pat_R"] = out.copy()
            return out
        self.projector.apply = rec_apply

    def render_stereo(self, raw=False):
        res = super().render_stereo(raw)
        if raw:
            REC["renders"][-1].update(REC.pop("_cur"), gt=res[2].copy(), seg=res[4].copy(),
                                      base=mo.p.getBasePositionAndOrientation(self.husky))   # for chase.png
        return res


mo.rn.SimWorld = RecWorld2


def drive(seed, run_dir):
    REC.clear(); REC.update(renders=[], vo=[], frames=[])
    cfg = Config(seed=seed, wall_style="noise", projector=True, max_sim_sec=240)
    m = mo.rn.run(cfg, record=False, out_dir=run_dir, verbose=False, pose_source="vo", pos_correct=True)
    return cfg, m


def pick_cycle(cfg, min_inliers=40):
    """Corridor end in view: near wall (< 0.9 m) and far wall (1.4~2 m) both large, almost no wall outside 0.3~2 m,
    floor visible; stereo VO tracked (inlier ratio ≥ 65%, median flow ≤ 20 px, turn ≤ 8° since the previous cycle,
    a few outliers); a path exists. Densest wall depth wins"""
    best = None
    world = REC["world"]
    for k, (r, v, f) in enumerate(zip(REC["renders"], REC["vo"], REC["frames"])):
        mt = v["match"]
        if k < 8 or not v["ok"] or mt is None or f["path"] is None:
            continue
        inl = mt["inliers"]
        if inl.sum() < min_inliers or (~inl).sum() < 3 or inl.mean() < 0.65:
            continue
        flow = np.median(np.linalg.norm(mt["cur_uv"][inl] - mt["ref_uv"][inl], axis=1))
        if flow > 20 or abs(np.degrees(np.angle(np.exp(1j * (f["est"][2] - REC["frames"][k - 1]["est"][2]))))) > 8:   # mostly forward motion: readable matches
            continue
        gt, seg = r["gt"], r["seg"]
        wall = np.isin(seg, world.wall_ids)
        floor = seg == 0                                       # plane.urdf is body 0
        if wall.mean() < 0.3:
            continue
        zw = gt[wall]
        outside = ((zw < 0.3) | (zw > 2.0)).mean()
        near = (wall & (gt < 0.9)).mean()
        far = (wall & (gt > 1.4) & (gt <= 2.0)).mean()
        if outside > 0.03 or near < 0.08 or far < 0.06 or floor.mean() < 0.08:
            continue
        dens = float((v["valid"] & wall).sum() / wall.sum())
        if best is None or dens > best["density"]:
            best = dict(k=k, density=dens, near=float(near), far=float(far), floor=float(floor.mean()),
                        outside=float(outside), inliers=int(inl.sum()), outliers=int((~inl).sum()))
    return best


def turbo_depth(depth, valid):
    vis = cv2.applyColorMap(np.clip(depth / 3.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~valid] = 0
    return vis


def coarse_depth(cfg, L_rgb, R_rgb):
    """Coarse level of StereoMatcher.depth_pyramid (steps 1–2): full NCC search + left-right check at 160×120.
    Disparity at that level ×2^levels = full-resolution disparity → depth"""
    sm = StereoMatcher(cfg)
    L, R = sm.to_gray(L_rgb), sm.to_gray(R_rgb)
    for _ in range(cfg.pyr_levels):
        L, R = sm.pyr_down(L), sm.pyr_down(R)
    s = 2 ** cfg.pyr_levels
    cost = sm.ncc_cost_volume(L, R, cfg.max_disp // s, cfg.coarse_win)
    d = np.argmax(cost, axis=0)
    c = np.take_along_axis(cost, d[None], 0)[0]
    valid = (c > cfg.ncc_min) & sm.lr_check(cost, d) & (d > 0)
    depth = np.where(valid, cfg.focal * cfg.baseline / np.maximum(s * d, 1e-3), 0.0)
    return depth, valid


def up(img):
    return cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)


def bgr(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def spread(uv, idx, n):
    """n of idx spread out over the image (farthest point sampling)"""
    idx = list(idx)
    if len(idx) <= n:
        return idx
    pick = [idx[int(np.argmin(uv[idx, 0]))]]
    while len(pick) < n:
        d = np.min(np.linalg.norm(uv[idx][:, None] - uv[pick][None], axis=2), axis=1)
        pick.append(idx[int(np.argmax(d))])
    return pick


def lookahead_target(cfg, path_world, pos):
    """Same rule as run_navigation: first path point beyond `lookahead` after the closest one"""
    dists = [np.linalg.norm(w - pos) for w in path_world]
    i0 = int(np.argmin(dists))
    return next((w for w in path_world[i0:] if np.linalg.norm(w - pos) > cfg.lookahead), path_world[-1])


def chase(cfg, world, r, est, path_w, tgt, W=1280, H=800, back=0.9, height=1.5, ahead=1.4, fov=55.0):
    """Third-person view from behind the robot at its true pose of this cycle"""
    p = mo.p
    pos, orn = r["base"]
    p.resetBasePositionAndOrientation(world.husky, pos, orn)
    p.changeVisualShape(0, -1, textureUniqueId=-1, rgbaColor=[0.9, 0.9, 0.9, 1])   # plain floor, as in Figure 1
    gx, gy, gyaw = r["gt_pose"]
    fwd = np.array([np.cos(gyaw), np.sin(gyaw), 0.0])
    eye = np.array([gx, gy, 0.0]) - back * fwd + [0, 0, height]
    target = np.array([gx, gy, 0.0]) + ahead * fwd
    V = p.computeViewMatrix(eye, target, [0, 0, 1])
    P = p.computeProjectionMatrixFOV(fov, W / H, 0.05, 30.0)
    img = p.getCameraImage(W, H, V, P, renderer=p.ER_TINY_RENDERER, shadow=1, lightDirection=[-2, -4, 8])
    out = cv2.cvtColor(np.reshape(img[2], (H, W, 4))[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
    zbuf = np.reshape(img[3], (H, W)); seg = np.reshape(img[4], (H, W))
    Vm, Pm = np.array(V).reshape(4, 4).T, np.array(P).reshape(4, 4).T

    ex, ey, eyaw = est                                         # path in the robot frame → at the true pose
    def place(xy):
        d = np.asarray(xy, float) - [ex, ey]
        c, s = np.cos(gyaw - eyaw), np.sin(gyaw - eyaw)
        return np.c_[gx + c * d[:, 0] - s * d[:, 1], gy + s * d[:, 0] + c * d[:, 1]]
    i0 = int(np.argmin(np.linalg.norm(path_w - [ex, ey], axis=1)))
    pts = place(np.vstack([[ex, ey], path_w[i0:]]))
    dense = mo.densify([tuple(q) for q in pts], step=0.01)
    X = np.c_[dense, np.full(len(dense), 0.02)]
    px, z = mo.project(X, Vm, Pm, W, H, 0.05, 30.0)
    u = np.clip(px[:, 0].astype(int), 0, W - 1); v = np.clip(px[:, 1].astype(int), 0, H - 1)
    zlin = 30.0 * 0.05 / (30.0 - (30.0 - 0.05) * zbuf[v, u])
    vis = (z <= zlin + 0.03) & (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    segs = [(tuple(px[i].astype(int)), tuple(px[i + 1].astype(int))) for i in range(len(dense) - 1) if vis[i] and vis[i + 1]]
    for th, col in ((14, (255, 255, 255)), (7, BLUE)):
        for a_, b_ in segs:
            cv2.line(out, a_, b_, col, th, cv2.LINE_AA)
    tp, tz = mo.project(np.c_[place([tgt]), [0.02]], Vm, Pm, W, H, 0.05, 30.0)
    T = tuple(tp[0].astype(int))
    if 0 <= T[0] < W and 0 <= T[1] < H and not (seg[T[1], T[0]] in world.wall_ids and
                                                tz[0] > 30.0 * 0.05 / (30.0 - 29.95 * zbuf[T[1], T[0]]) + 0.03):
        cv2.circle(out, T, 17, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, T, 13, ORANGE, -1, cv2.LINE_AA)
        cv2.circle(out, T, 13, (20, 20, 20), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="+", default=[7, 31, 36, 22, 3, 5, 9, 11],
                    help="candidate seeds, tried in order (Figure 1 uses 112)")
    ap.add_argument("--n-sift", type=int, default=150, help="keypoints drawn in sift.png")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for seed in a.seed:
        cfg, m = drive(seed, os.path.join(OUT, "_run"))
        sel = pick_cycle(cfg) if m["reached"] else None
        print("seed %d: reached=%s t=%.1fs collisions=%d vo_rmse=%.3f | %s" % (
            seed, m["reached"], m["sim_time_s"], m["collisions"], m["vo_pos_err_rmse_m"],
            "cycle t=%.2fs (wall depth %.0f%%)" % (sel["k"] * cfg.perceive_dt, 100 * sel["density"]) if sel
            else "conditions not met"), flush=True)
        if sel:
            break
    else:
        raise SystemExit("no seed met the conditions")

    k = sel["k"]; r, v, f = REC["renders"][k], REC["vo"][k], REC["frames"][k]
    omap = REC["map"]

    # ---- stereo ----
    cv2.imwrite(os.path.join(OUT, "raw_L.png"), up(bgr(r["raw_L"])))
    cv2.imwrite(os.path.join(OUT, "raw_R.png"), up(bgr(r["raw_R"])))
    cv2.imwrite(os.path.join(OUT, "patterned_L.png"), up(bgr(r["pat_L"])))
    cv2.imwrite(os.path.join(OUT, "patterned_R.png"), up(bgr(r["pat_R"])))
    dc, vc = coarse_depth(cfg, r["pat_L"], r["pat_R"])
    cv2.imwrite(os.path.join(OUT, "pyramid_ncc.png"),
                cv2.resize(turbo_depth(dc, vc), (cfg.cam_w * S, cfg.cam_h * S), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(os.path.join(OUT, "depth.png"), up(turbo_depth(v["depth"], v["valid"])))

    # ---- SIFT on the raw left image (what VO sees) ----
    gray = cv2.cvtColor(v["raw"], cv2.COLOR_RGB2GRAY)
    kps = cv2.SIFT_create(nfeatures=1600, contrastThreshold=0.02).detect(gray, None)
    kps = sorted(kps, key=lambda kp: -kp.response)[:a.n_sift]
    img = cv2.resize(bgr(v["raw"]), None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR)
    for th, col in ((5, (255, 255, 255)), (2, (0, 170, 255))):
        for kp in kps:
            c = (int(kp.pt[0] * S), int(kp.pt[1] * S))
            cv2.circle(img, c, int(np.clip(kp.size * S * 0.6, 6, 22)), col, th, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, "sift.png"), img)

    # ---- RANSAC: previous tracked frame | current frame (8:3) ----
    mt = v["match"]; inl = mt["inliers"]; ru, cu = mt["ref_uv"], mt["cur_uv"]
    W = cfg.cam_w * S
    canvas = np.hstack([cv2.resize(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), None, fx=S, fy=S,
                                   interpolation=cv2.INTER_LINEAR) for g in (mt["ref_gray"], mt["cur_gray"])])
    canvas = cv2.addWeighted(canvas, 0.75, np.full_like(canvas, 255), 0.25, 0)   # lighter so the lines read
    show_in = spread(cu, np.where(inl)[0], 28)
    show_out = spread(cu, np.where(~inl)[0], 8)
    for idx, col in ((show_out, RED), (show_in, GREEN)):
        for th, cc in ((6, (255, 255, 255)), (3, col)):
            for i in idx:
                a_ = (int(ru[i, 0] * S), int(ru[i, 1] * S)); b_ = (int(cu[i, 0] * S) + W, int(cu[i, 1] * S))
                cv2.line(canvas, a_, b_, cc, th, cv2.LINE_AA)
                cv2.circle(canvas, a_, th + 1, cc, -1, cv2.LINE_AA); cv2.circle(canvas, b_, th + 1, cc, -1, cv2.LINE_AA)
    cv2.line(canvas, (W, 0), (W, canvas.shape[0]), (255, 255, 255), 4)
    cv2.imwrite(os.path.join(OUT, "ransac.png"), canvas)

    # ---- map (16:15): occupancy at this cycle, pose, field of view, A* path ----
    ex, ey, eyaw = f["est"]
    path_w = cells_to_world(omap, f["path"])
    hfov = 2 * np.arctan((cfg.cam_w / 2) / cfg.focal)
    xr, yr, s = (-0.7, 5.7), (-0.5, 5.5), 150                  # 6.4 × 6.0 m = 960×900
    img, to_px = map_canvas(cfg, omap, f["hits"], f["seen"], xr, yr, s)
    ang = np.linspace(eyaw - hfov / 2, eyaw + hfov / 2, 40)
    fan = np.vstack([[ex, ey], np.c_[ex + cfg.max_range * np.cos(ang), ey + cfg.max_range * np.sin(ang)]])
    fan_px = to_px(fan).astype(int)
    over = img.copy(); cv2.fillPoly(over, [fan_px], (250, 200, 120))
    img = cv2.addWeighted(over, 0.4, img, 0.6, 0)
    cv2.polylines(img, [fan_px], True, (200, 140, 60), 2, cv2.LINE_AA)
    dashed(img, to_px(path_w), BLUE, 4)
    robot_marker(img, to_px([[ex, ey]])[0], eyaw, 13)
    cv2.imwrite(os.path.join(OUT, "map.png"), img)

    # ---- follow (16:10): close-up around the robot ----
    pos = np.array([ex, ey])
    tgt = lookahead_target(cfg, list(path_w), pos)
    ww, hh, s = 1.6, 1.0, 600                                  # 960×600
    cxy = pos + 0.35 * (tgt - pos)
    xr, yr = (cxy[0] - ww / 2, cxy[0] + ww / 2), (cxy[1] - hh / 2, cxy[1] + hh / 2)
    img, to_px = map_canvas(cfg, omap, f["hits"], f["seen"], xr, yr, s)
    P = to_px([pos])[0].astype(int)
    cv2.circle(img, tuple(P), int(cfg.lookahead * s), (150, 150, 150), 2, cv2.LINE_AA)   # lookahead radius
    pw = to_px(path_w)
    cv2.polylines(img, [pw.astype(int)], False, BLUE, 6, cv2.LINE_AA)
    for q in pw:                                               # path cells
        cv2.circle(img, tuple(q.astype(int)), 5, BLUE, -1, cv2.LINE_AA)
    T = to_px([tgt])[0].astype(int)
    dashed(img, np.array([P, T], float), (60, 60, 60), 3, on=12, off=8)
    cv2.circle(img, tuple(T), 15, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, tuple(T), 12, ORANGE, -1, cv2.LINE_AA)
    cv2.circle(img, tuple(T), 12, (20, 20, 20), 2, cv2.LINE_AA)
    robot_marker(img, P, eyaw, 26)
    cv2.imwrite(os.path.join(OUT, "follow.png"), img)
    cv2.imwrite(os.path.join(OUT, "chase.png"), chase(cfg, REC["world"], r, f["est"], path_w, tgt))

    d = tgt - pos
    err_yaw = (np.arctan2(d[1], d[0]) - eyaw + np.pi) % (2 * np.pi) - np.pi
    info = dict(seed=cfg.seed, time_s=k * cfg.perceive_dt, cycle=k,
                est_pose=[float(ex), float(ey), float(np.degrees(eyaw))], gt_pose=[float(x) for x in r["gt_pose"]],
                lookahead_point=[float(tgt[0]), float(tgt[1])], heading_error_deg=float(np.degrees(err_yaw)),
                path_length_m=mo.path_len(f["path"], cfg.grid_res),
                wall_depth_density=sel["density"], near_wall_frac=sel["near"], far_wall_frac=sel["far"],
                floor_frac=sel["floor"], ransac_inliers=sel["inliers"], ransac_outliers=sel["outliers"],
                ransac_shown=dict(inliers=len(show_in), outliers=len(show_out)), sift_shown=len(kps),
                coarse_valid=float(vc.mean()), final_valid=float(v["valid"].mean()),
                run=dict(reached=m["reached"], sim_time_s=m["sim_time_s"], collisions=m["collisions"],
                         vo_rmse_m=m["vo_pos_err_rmse_m"]))
    json.dump(info, open(os.path.join(OUT, "info.json"), "w"), indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

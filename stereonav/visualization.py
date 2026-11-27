"""Result video frame composition: actual world (top view) | map built by the robot | camera & depth"""
import cv2
import numpy as np
import pybullet as p

TOP = 360


def label(img, txt, x, y):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + 3), (0, 0, 0), -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def colorize(d, valid=None, dmax=3.0):
    d8 = (np.clip(d / dmax, 0, 1) * 255).astype(np.uint8)
    col = cv2.cvtColor(cv2.applyColorMap(255 - d8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    if valid is not None:
        col[~valid] = 0                                       # black: pixels without depth
    return col


class Visualizer:
    def __init__(self, cfg, omap, goal_xy):
        self.cfg, self.omap, self.goal_xy = cfg, omap, goal_xy
        mcx, mcy = cfg.maze_w * cfg.cell / 2, cfg.maze_h * cfg.cell / 2
        self.top_view_m = p.computeViewMatrix([mcx, mcy, 9.0], [mcx, mcy, 0], [0, 1, 0])
        fov = 2 * np.degrees(np.arctan(max(cfg.maze_w, cfg.maze_h) * cfg.cell * 0.56 / 9.0))
        self.top_proj_m = p.computeProjectionMatrixFOV(fov, 1.0, 0.1, 20)
        self._PV = np.array(self.top_proj_m).reshape(4, 4).T @ np.array(self.top_view_m).reshape(4, 4).T

    def world_to_top(self, xy):
        c = self._PV @ np.array([xy[0], xy[1], 0.0, 1.0]); c /= c[3]
        return int((c[0] + 1) / 2 * TOP), int((1 - c[1]) / 2 * TOP)

    def top_view(self, trail, path_world):
        img = p.getCameraImage(TOP, TOP, self.top_view_m, self.top_proj_m, renderer=p.ER_TINY_RENDERER)
        rgb = np.ascontiguousarray(np.reshape(img[2], (TOP, TOP, 4))[:, :, :3], dtype=np.uint8)
        if path_world is not None and len(path_world) > 1:
            cv2.polylines(rgb, [np.array([self.world_to_top(w) for w in path_world], np.int32)],
                          False, (255, 190, 0), 1, cv2.LINE_AA)          # yellow: current planned path
        if len(trail) > 1:
            cv2.polylines(rgb, [np.array([self.world_to_top(t) for t in trail], np.int32)],
                          False, (220, 30, 30), 2, cv2.LINE_AA)          # red: actual trajectory
        return rgb

    def map_view(self, occ, blocked, path_cells, robot_xy):
        om = self.omap
        img = np.full((om.gn_y, om.gn_x, 3), 120, np.uint8)  # gray: not yet observed
        img[om.seen] = (235, 235, 235)                       # white: observed
        img[blocked] = (250, 200, 200)                       # pink: inflated area
        img[occ] = (20, 20, 20)                              # black: obstacles detected by stereo
        if path_cells:
            for r, c in path_cells: img[r, c] = (255, 170, 0)
        r, c = om.to_cell(robot_xy); cv2.circle(img, (c, r), 3, (220, 30, 30), -1)
        gr, gc = om.to_cell(self.goal_xy); cv2.circle(img, (gc, gr), 4, (20, 160, 40), -1)
        img = cv2.flip(img, 0)                               # flip so that up is +y
        return cv2.resize(img, (TOP, TOP), interpolation=cv2.INTER_NEAREST)

    def compose(self, t, trail, path_world, occ, blocked, path_cells, robot_xy, left_img, est, valid, gt):
        cfg = self.cfg
        left_col = self.top_view(trail, path_world)
        mid_col = self.map_view(occ, blocked, path_cells, robot_xy)
        s = TOP // 3; w = int(s * cfg.cam_w / cfg.cam_h)
        rs = lambda im: cv2.resize(im, (w, s), interpolation=cv2.INTER_NEAREST)
        right_col = cv2.resize(np.vstack([rs(left_img), rs(colorize(est, valid)), rs(colorize(gt))]), (w, TOP))
        frame = np.hstack([left_col, mid_col, right_col])
        label(frame, "t=%.1fs  (world, for viewing only)" % t, 5, 15)
        label(frame, "Robot's map from stereo", TOP + 5, 15)
        for i, txt in enumerate(["Left camera", "Our stereo depth", "GT depth (eval only)"]):
            label(frame, txt, 2 * TOP + 5, i * s + 15)
        return frame

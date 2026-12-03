"""Occupancy map: depth → 3D points → obstacle/free-space votes, Canny + Hough wall line refinement, planning grid

- Only points at heights 8~45 cm are obstacle candidates; a cell gets one obstacle vote only when enough points land in it within one frame
- Cells crossed by the ray from the camera to a measured point are free space → obstacle votes decrease (removes spurious noise)
- Areas not yet observed are optimistically assumed to be free
"""
import cv2
import numpy as np


class OccupancyMap:
    def __init__(self, cfg):
        self.cfg = cfg
        m, r = cfg.map_margin, cfg.grid_res
        self.gx0, self.gy0 = -m, -m
        self.gn_x = int((cfg.maze_w * cfg.cell + 2 * m) / r)
        self.gn_y = int((cfg.maze_h * cfg.cell + 2 * m) / r)
        self.hits = np.zeros((self.gn_y, self.gn_x), np.int32)    # [row=y, col=x]
        self.seen = np.zeros((self.gn_y, self.gn_x), bool)

        # What the robot knows: only the outer boundary of the driving area and the goal coordinates. It does not know the interior walls
        ys, xs = np.mgrid[0:self.gn_y, 0:self.gn_x]
        wx, wy = self.gx0 + (xs + 0.5) * r, self.gy0 + (ys + 0.5) * r
        h = cfg.wall_t / 2
        self.inside = (wx > h) & (wx < cfg.maze_w * cfg.cell - h) & (wy > h) & (wy < cfg.maze_h * cfg.cell - h)
        self.infl_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(cfg.inflate / r) + 1,) * 2)
        self.infl_fallback_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(cfg.inflate_fallback / r) + 1,) * 2)
        self.escape_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(cfg.escape_clear / r) + 1,) * 2)

    def open_exit(self, c, side):
        """Exit maze: the known boundary gets a lane through the exit of cell c (cell width, out to the map edge)"""
        cfg, r, h, C = self.cfg, self.cfg.grid_res, self.cfg.wall_t / 2, self.cfg.cell
        ys, xs = np.mgrid[0:self.gn_y, 0:self.gn_x]
        wx, wy = self.gx0 + (xs + 0.5) * r, self.gy0 + (ys + 0.5) * r
        if side in "WE":
            lane = (wy > c[1] * C + h) & (wy < (c[1] + 1) * C - h)
            lane &= (wx < C) if side == "W" else (wx > (cfg.maze_w - 1) * C)
        else:
            lane = (wx > c[0] * C + h) & (wx < (c[0] + 1) * C - h)
            lane &= (wy < C) if side == "S" else (wy > (cfg.maze_h - 1) * C)
        self.inside |= lane

    # ---- Coordinate transforms ----
    def to_cell(self, xy):
        r = self.cfg.grid_res
        return int((xy[1] - self.gy0) / r), int((xy[0] - self.gx0) / r)

    def to_world(self, rc):
        r = self.cfg.grid_res
        return np.array([self.gx0 + (rc[1] + 0.5) * r, self.gy0 + (rc[0] + 0.5) * r])

    def _cells_of(self, pts):
        r = self.cfg.grid_res
        rows = ((pts[:, 1] - self.gy0) / r).astype(int); cols = ((pts[:, 0] - self.gx0) / r).astype(int)
        ok = (rows >= 0) & (rows < self.gn_y) & (cols >= 0) & (cols < self.gn_x)
        return rows[ok], cols[ok]

    def depth_to_points(self, depth, valid, cam):
        """Pinhole camera back-projection: depth pixels → world 3D points"""
        cfg = self.cfg
        origin, fwd, left, up = cam
        v, u = np.nonzero(valid & (depth < cfg.max_range))
        z = depth[v, u]
        x_right = (u - cfg.cx) * z / cfg.focal
        y_down = (v - cfg.cy) * z / cfg.focal
        return origin + np.outer(z, fwd) - np.outer(x_right, left) - np.outer(y_down, up)

    # ---- Map update ----
    def update(self, pts, cam):
        cfg = self.cfg
        origin, fwd, _, _ = cam
        oc = self.to_cell(origin[:2])                          # cell containing the camera
        # 1) Obstacle votes
        obst = pts[(pts[:, 2] > 0.08) & (pts[:, 2] < 0.45)]
        obst_mask = np.zeros((self.gn_y, self.gn_x), np.uint8)
        if len(obst):
            r, c = self._cells_of(obst)
            frame_cnt = np.zeros_like(self.hits)
            np.add.at(frame_cnt, (r, c), 1)
            self.hits[frame_cnt >= cfg.pts_per_cell] += 1
            obst_mask[r, c] = 1
        # 2) Free-space votes: cells crossed by the ray from the camera to each measured point (floor + obstacle points) are free
        ends = pts[pts[:, 2] < 0.45]
        if len(ends):
            er, ec = self._cells_of(ends)
            cells = np.unique(np.stack([er, ec], 1), axis=0)   # only one ray per destination cell
            free = np.zeros((self.gn_y, self.gn_x), np.uint8)
            for rr_, cc_ in cells:
                cv2.line(free, (oc[1], oc[0]), (int(cc_), int(rr_)), 1, 1)
            protect = cv2.dilate(obst_mask, np.ones((3, 3), np.uint8)) > 0   # protect cells hit by obstacles this frame and their neighbors
            clear = (free > 0) & ~protect
            self.hits[clear] = np.maximum(self.hits[clear] - 1, 0)
        np.minimum(self.hits, cfg.hit_max, out=self.hits)
        # 3) Mark the field of view (for visualization/evaluation): a fan in front of the camera
        yaw = np.arctan2(fwd[1], fwd[0]); hfov = np.arctan(cfg.cam_w / 2 / cfg.focal)
        poly = [self.to_cell(origin[:2])[::-1]] + [
            self.to_cell(origin[:2] + cfg.max_range * np.array([np.cos(a), np.sin(a)]))[::-1]
            for a in np.linspace(yaw - hfov, yaw + hfov, 9)]
        m = np.zeros((self.gn_y, self.gn_x), np.uint8); cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
        self.seen[m > 0] = True

    def raw_occupancy(self):
        return self.hits >= self.cfg.hit_thresh

    # ---- Wall line refinement ----
    def refine_walls(self, occ):
        """Treat the occupancy map as an image and restore broken walls as lines with Canny + Hough. Returns: wall mask, list of segments"""
        cfg, r = self.cfg, self.cfg.grid_res
        img = cv2.GaussianBlur((occ * 255).astype(np.uint8), (5, 5), 0)
        edges = cv2.Canny(img, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, cfg.hough_thresh,
                                minLineLength=int(cfg.min_line_len / r),
                                maxLineGap=int(cfg.max_line_gap / r))
        walls = np.zeros_like(img)
        kept = []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
                if min(ang, abs(ang - 90), 180 - ang) > cfg.angle_tol:   # maze walls are horizontal/vertical
                    continue
                cv2.line(walls, (int(x1), int(y1)), (int(x2), int(y2)), 255,
                         thickness=int(cfg.wall_t / r) + 1)
                kept.append((x1, y1, x2, y2))
        return walls > 0, kept

    def refined_occupancy(self):
        occ = self.raw_occupancy()
        if self.cfg.use_wall_refine:
            lines, _ = self.refine_walls(occ.astype(np.uint8))
            occ = occ | lines
        return occ

    # ---- Planning grid ----
    def planning_grid(self, robot_xy, goal_xy, fallback=False):
        """Returns: obstacles (bool), cells the robot center cannot enter (bool), per-cell travel cost
        fallback=True inflates by cfg.inflate_fallback instead of cfg.inflate (used only when no path was found)"""
        cfg = self.cfg
        occ = self.refined_occupancy().astype(np.uint8)
        occ_plan = occ | (~self.inside).astype(np.uint8)      # treat the outer boundary as a known wall too
        blocked = cv2.dilate(occ_plan, self.infl_fallback_k if fallback else self.infl_k) > 0
        r, c = self.to_cell(robot_xy)
        if 0 <= r < self.gn_y and 0 <= c < self.gn_x and blocked[r, c]:   # robot can be off the map past the exit
            # Escape: the robot is already inside the inflated zone (pose error, or pushed by a collision). Only the
            # cleared box below was reachable, so A* found no path and the robot spun in place for seconds.
            # Open the inflated cells within `inflate` of the robot, but keep cells within escape_clear of a wall blocked
            esc = np.zeros_like(occ_plan)
            cv2.circle(esc, (c, r), int(cfg.inflate / cfg.grid_res), 1, -1)
            near_wall = cv2.dilate(occ_plan, self.escape_k) > 0
            blocked[(esc > 0) & ~near_wall] = False
        rr = int(0.12 / cfg.grid_res)                          # treat the area right around the robot as unblocked
        blocked[max(r - rr, 0):r + rr + 1, max(c - rr, 0):c + rr + 1] = False
        gr, gc = self.to_cell(goal_xy)                         # treat the area around the goal as unblocked too
        gg = int(cfg.inflate / cfg.grid_res)
        blocked[max(gr - gg, 0):gr + gg + 1, max(gc - gg, 0):gc + gg + 1] = False
        dist = cv2.distanceTransform((1 - occ_plan).astype(np.uint8), cv2.DIST_L2, 5) * cfg.grid_res
        cost = 1.0 + 6.0 * np.clip(cfg.clearance - dist, 0, None) / cfg.clearance   # closer to a wall = more expensive
        return occ > 0, blocked, cost

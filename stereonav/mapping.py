"""점유 지도: depth → 3D 점 → 장애물/빈 공간 표, Canny + Hough 벽 직선 보정, 계획용 격자

- 높이 8~45cm 점만 장애물 후보, 한 프레임에서 한 칸에 점이 충분히 모일 때만 장애물 표 1개
- 카메라에서 측정점까지 광선이 지나간 칸은 빈 공간 → 장애물 표 감소 (잘못 찍힌 잡음 제거)
- 아직 보지 못한 곳은 비어 있다고 낙관적으로 가정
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

        # 로봇이 아는 정보: 주행 영역의 바깥 경계와 목적지 좌표뿐. 내부 벽 배치는 모름
        ys, xs = np.mgrid[0:self.gn_y, 0:self.gn_x]
        wx, wy = self.gx0 + (xs + 0.5) * r, self.gy0 + (ys + 0.5) * r
        h = cfg.wall_t / 2
        self.inside = (wx > h) & (wx < cfg.maze_w * cfg.cell - h) & (wy > h) & (wy < cfg.maze_h * cfg.cell - h)
        self.infl_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(cfg.inflate / r) + 1,) * 2)

    # ---- 좌표 변환 ----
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
        """핀홀 카메라 역투영: depth 픽셀 → 월드 3D 점"""
        cfg = self.cfg
        origin, fwd, left, up = cam
        v, u = np.nonzero(valid & (depth < cfg.max_range))
        z = depth[v, u]
        x_right = (u - cfg.cx) * z / cfg.focal
        y_down = (v - cfg.cy) * z / cfg.focal
        return origin + np.outer(z, fwd) - np.outer(x_right, left) - np.outer(y_down, up)

    # ---- 지도 갱신 ----
    def update(self, pts, cam):
        cfg = self.cfg
        origin, fwd, _, _ = cam
        oc = self.to_cell(origin[:2])                          # 카메라가 있는 칸
        # 1) 장애물 표
        obst = pts[(pts[:, 2] > 0.08) & (pts[:, 2] < 0.45)]
        obst_mask = np.zeros((self.gn_y, self.gn_x), np.uint8)
        if len(obst):
            r, c = self._cells_of(obst)
            frame_cnt = np.zeros_like(self.hits)
            np.add.at(frame_cnt, (r, c), 1)
            self.hits[frame_cnt >= cfg.pts_per_cell] += 1
            obst_mask[r, c] = 1
        # 2) 빈 공간 표: 카메라에서 각 측정점(바닥 점 + 장애물 점)까지 광선이 지나간 칸은 비어 있음
        ends = pts[pts[:, 2] < 0.45]
        if len(ends):
            er, ec = self._cells_of(ends)
            cells = np.unique(np.stack([er, ec], 1), axis=0)   # 같은 칸으로 가는 광선은 하나만
            free = np.zeros((self.gn_y, self.gn_x), np.uint8)
            for rr_, cc_ in cells:
                cv2.line(free, (oc[1], oc[0]), (int(cc_), int(rr_)), 1, 1)
            protect = cv2.dilate(obst_mask, np.ones((3, 3), np.uint8)) > 0   # 이번에 장애물이 찍힌 칸과 그 옆은 보호
            clear = (free > 0) & ~protect
            self.hits[clear] = np.maximum(self.hits[clear] - 1, 0)
        np.minimum(self.hits, cfg.hit_max, out=self.hits)
        # 3) 시야 표시 (시각화·평가용): 카메라 앞쪽 부채꼴
        yaw = np.arctan2(fwd[1], fwd[0]); hfov = np.arctan(cfg.cam_w / 2 / cfg.focal)
        poly = [self.to_cell(origin[:2])[::-1]] + [
            self.to_cell(origin[:2] + cfg.max_range * np.array([np.cos(a), np.sin(a)]))[::-1]
            for a in np.linspace(yaw - hfov, yaw + hfov, 9)]
        m = np.zeros((self.gn_y, self.gn_x), np.uint8); cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
        self.seen[m > 0] = True

    def raw_occupancy(self):
        return self.hits >= self.cfg.hit_thresh

    # ---- 벽 직선 보정 ----
    def refine_walls(self, occ):
        """점유 지도를 이미지로 보고 Canny + Hough로 끊긴 벽을 직선으로 복원. 반환: 벽 마스크, 선분 목록"""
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
                if min(ang, abs(ang - 90), 180 - ang) > cfg.angle_tol:   # 미로 벽은 수평·수직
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

    # ---- 계획용 격자 ----
    def planning_grid(self, robot_xy, goal_xy):
        """반환: 장애물 (bool), 로봇 중심이 못 가는 칸 (bool), 칸별 이동 비용"""
        cfg = self.cfg
        occ = self.refined_occupancy().astype(np.uint8)
        occ_plan = occ | (~self.inside).astype(np.uint8)      # 바깥 경계도 알고 있는 벽으로 취급
        blocked = cv2.dilate(occ_plan, self.infl_k) > 0
        r, c = self.to_cell(robot_xy)                          # 로봇 바로 주변은 막히지 않은 것으로 처리
        rr = int(0.12 / cfg.grid_res)
        blocked[max(r - rr, 0):r + rr + 1, max(c - rr, 0):c + rr + 1] = False
        gr, gc = self.to_cell(goal_xy)                         # 목적지 주변도 막히지 않은 것으로 처리
        gg = int(cfg.inflate / cfg.grid_res)
        blocked[max(gr - gg, 0):gr + gg + 1, max(gc - gg, 0):gc + gg + 1] = False
        dist = cv2.distanceTransform((1 - occ_plan).astype(np.uint8), cv2.DIST_L2, 5) * cfg.grid_res
        cost = 1.0 + 6.0 * np.clip(cfg.clearance - dist, 0, None) / cfg.clearance   # 벽에 가까울수록 비쌈
        return occ > 0, blocked, cost

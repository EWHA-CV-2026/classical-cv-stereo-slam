"""Evaluation metrics (use ground-truth information — never used for driving decisions)"""
import cv2
import numpy as np


def gt_wall_grid(omap, segments, wall_t):
    """Ground-truth walls drawn onto the map grid with their real thickness: every cell the wall box overlaps is a wall
    (wall centers lie exactly on cell boundaries, so a 6 cm wall covers 2 cells; drawing only the cell containing the
    center marked half of the wall and counted correct cells on the other side as false walls)"""
    r, eps = omap.cfg.grid_res, 1e-6
    g = np.zeros((omap.gn_y, omap.gn_x), bool)
    for x0, y0, x1, y1 in segments:
        # same box as SimWorld builds: segment extended by wall_t / 2 on every side
        xa, xb = min(x0, x1) - wall_t / 2, max(x0, x1) + wall_t / 2
        ya, yb = min(y0, y1) - wall_t / 2, max(y0, y1) + wall_t / 2
        c0, c1 = int(np.floor((xa - omap.gx0) / r + eps)), int(np.ceil((xb - omap.gx0) / r - eps))
        r0, r1 = int(np.floor((ya - omap.gy0) / r + eps)), int(np.ceil((yb - omap.gy0) / r - eps))
        g[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = True
    return g


def map_iou(omap, occ, gt):
    """IoU against ground-truth walls within the area the robot has seen. Allows a 1-cell error"""
    k = np.ones((3, 3), np.uint8)
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pred = cv2.dilate(occ.astype(np.uint8), k) > 0
    gt_d, pred = gt_d & omap.seen, pred & omap.seen
    return (gt_d & pred).sum() / max((gt_d | pred).sum(), 1)


def depth_error(est, valid, gt, z_min, max_range):
    """Median relative error and depth valid ratio within the measurable range (z_min~max_range)"""
    in_range = (gt > z_min) & (gt < max_range)
    m = valid & in_range
    err = float(np.median(np.abs(est[m] - gt[m]) / gt[m])) if m.sum() > 50 else None
    ratio = m.sum() / max(in_range.sum(), 1)
    return err, ratio


def wall_valid_ratio(valid, gt, seg, wall_ids, z_min, max_range, min_pixels=200):
    """Fraction of wall pixels in the measurable range (selected via segmentation) that got a depth. None if there are too few wall pixels"""
    wall_px = (gt > z_min) & (gt < max_range) & np.isin(seg, wall_ids)
    if wall_px.sum() <= min_pixels:
        return None
    return (valid & wall_px).sum() / wall_px.sum()

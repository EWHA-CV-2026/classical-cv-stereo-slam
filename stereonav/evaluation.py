"""Evaluation metrics (use ground-truth information — never used for driving decisions)"""
import cv2
import numpy as np


def gt_wall_grid(omap, segments, wall_t):
    """Ground-truth walls drawn onto the map grid"""
    g = np.zeros((omap.gn_y, omap.gn_x), np.uint8)
    for x0, y0, x1, y1 in segments:
        r0, c0 = omap.to_cell((x0, y0)); r1, c1 = omap.to_cell((x1, y1))
        cv2.line(g, (c0, r0), (c1, r1), 1, thickness=max(1, int(wall_t / omap.cfg.grid_res)))
    return g > 0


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

"""평가 지표 (정답 정보 사용 — 주행 판단에는 쓰지 않음)"""
import cv2
import numpy as np


def gt_wall_grid(omap, segments, wall_t):
    """정답 벽을 지도 격자에 그린 것"""
    g = np.zeros((omap.gn_y, omap.gn_x), np.uint8)
    for x0, y0, x1, y1 in segments:
        r0, c0 = omap.to_cell((x0, y0)); r1, c1 = omap.to_cell((x1, y1))
        cv2.line(g, (c0, r0), (c1, r1), 1, thickness=max(1, int(wall_t / omap.cfg.grid_res)))
    return g > 0


def map_iou(omap, occ, gt):
    """로봇이 본 영역에서 정답 벽 대비 IoU. 1칸 오차 허용"""
    k = np.ones((3, 3), np.uint8)
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pred = cv2.dilate(occ.astype(np.uint8), k) > 0
    gt_d, pred = gt_d & omap.seen, pred & omap.seen
    return (gt_d & pred).sum() / max((gt_d | pred).sum(), 1)


def depth_error(est, valid, gt, z_min, max_range):
    """측정 가능 범위(z_min~max_range) 안에서 상대 오차 중앙값과 depth 획득률"""
    in_range = (gt > z_min) & (gt < max_range)
    m = valid & in_range
    err = float(np.median(np.abs(est[m] - gt[m]) / gt[m])) if m.sum() > 50 else None
    ratio = m.sum() / max(in_range.sum(), 1)
    return err, ratio


def wall_valid_ratio(valid, gt, seg, wall_ids, z_min, max_range, min_pixels=200):
    """측정 범위 안의 벽 픽셀(segmentation으로 골라냄) 중 depth를 구한 비율. 벽 픽셀이 적으면 None"""
    wall_px = (gt > z_min) & (gt < max_range) & np.isin(seg, wall_ids)
    if wall_px.sum() <= min_pixels:
        return None
    return (valid & wall_px).sum() / wall_px.sum()

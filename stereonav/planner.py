"""A* 경로 계획 (8방향, 칸별 비용 반영)"""
import heapq

import numpy as np

MOVES = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
         (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]


def astar(blocked, cost, start, goal):
    """반환: 칸 목록 [(row, col), ...] 또는 경로가 없으면 None"""
    H, W = blocked.shape
    hfun = lambda a: np.hypot(a[0] - goal[0], a[1] - goal[1])
    g = {start: 0.0}; prev = {start: None}; pq = [(hfun(start), start)]
    while pq:
        _, cur = heapq.heappop(pq)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur); cur = prev[cur]
            return path[::-1]
        for dr, dc, w in MOVES:
            n = (cur[0] + dr, cur[1] + dc)
            if not (0 <= n[0] < H and 0 <= n[1] < W) or blocked[n]:
                continue
            ng = g[cur] + w * cost[n]
            if ng < g.get(n, 1e18):
                g[n] = ng; prev[n] = cur; heapq.heappush(pq, (ng + hfun(n), n))
    return None

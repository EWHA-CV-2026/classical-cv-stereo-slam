"""Maze generation. The robot does not know this — used only for building the world and for evaluation"""
from collections import deque

import numpy as np

STEP = {'N': (0, 1), 'S': (0, -1), 'E': (1, 0), 'W': (-1, 0)}
OPP = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}


def make_maze(w, h, seed):
    """Generate a maze with DFS. walls[x][y] = set of wall directions remaining in that cell"""
    rng = np.random.default_rng(seed)
    walls = [[{'N', 'S', 'E', 'W'} for _ in range(h)] for _ in range(w)]
    visited = np.zeros((w, h), bool); stack = [(0, 0)]; visited[0, 0] = True
    while stack:
        x, y = stack[-1]
        nbrs = [(d, x + dx, y + dy) for d, (dx, dy) in STEP.items()
                if 0 <= x + dx < w and 0 <= y + dy < h and not visited[x + dx, y + dy]]
        if not nbrs:
            stack.pop(); continue
        d, nx, ny = nbrs[rng.integers(len(nbrs))]
        walls[x][y].discard(d); walls[nx][ny].discard(OPP[d])
        visited[nx, ny] = True; stack.append((nx, ny))
    return walls


def farthest_cell(walls, start):
    """The cell farthest from the start along maze paths = the goal"""
    dist = {start: 0}; q = deque([start])
    while q:
        c = q.popleft()
        for d, (dx, dy) in STEP.items():
            n = (c[0] + dx, c[1] + dy)
            if d not in walls[c[0]][c[1]] and n not in dist:
                dist[n] = dist[c] + 1; q.append(n)
    return max(dist, key=dist.get)


def wall_segments(walls, w, h, cell):
    """Convert walls into a list of non-overlapping segments (x0, y0, x1, y1)"""
    segs = []
    for x in range(w):
        for y in range(h):
            if 'N' in walls[x][y]: segs.append((x * cell, (y + 1) * cell, (x + 1) * cell, (y + 1) * cell))
            if 'E' in walls[x][y]: segs.append(((x + 1) * cell, y * cell, (x + 1) * cell, (y + 1) * cell))
            if y == 0: segs.append((x * cell, 0, (x + 1) * cell, 0))
            if x == 0: segs.append((0, y * cell, 0, (y + 1) * cell))
    return segs


def cell_center(c, cell):
    return np.array([(c[0] + 0.5) * cell, (c[1] + 0.5) * cell])

"""Maze generation. The robot does not know this — used only for building the world and for evaluation

Every maze has an exit: the cell farthest from the start lies on the outer wall, and that outer wall is open.
"""
from collections import deque

import numpy as np

STEP = {'N': (0, 1), 'S': (0, -1), 'E': (1, 0), 'W': (-1, 0)}
OPP = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}


def _inside(c, w, h):
    return 0 <= c[0] < w and 0 <= c[1] < h


def make_maze(w, h, seed, start=(0, 0)):
    """Generate a maze with DFS (recursive backtracker). walls[x][y] = set of wall directions remaining in that cell

    The goal (= exit) is the cell farthest from the start along maze paths, and it must lie on the outer wall.
    If the DFS maze of `seed` does not satisfy this, DFS is run again with the sub-seeds [seed, 1], [seed, 2], ...
    (deterministic) — the maze itself is an ordinary DFS maze, so the difficulty stays the same.
    The outer wall of the exit cell is then opened.
    """
    for k in range(1000):
        rng = np.random.default_rng(seed if k == 0 else [seed, k])
        walls = [[{'N', 'S', 'E', 'W'} for _ in range(h)] for _ in range(w)]
        visited = np.zeros((w, h), bool); stack = [start]; visited[start] = True
        while stack:
            x, y = stack[-1]
            nbrs = [(d, x + dx, y + dy) for d, (dx, dy) in STEP.items()
                    if 0 <= x + dx < w and 0 <= y + dy < h and not visited[x + dx, y + dy]]
            if not nbrs:
                stack.pop(); continue
            d, nx, ny = nbrs[rng.integers(len(nbrs))]
            walls[x][y].discard(d); walls[nx][ny].discard(OPP[d])
            visited[nx, ny] = True; stack.append((nx, ny))
        gx, gy = farthest_cell(walls, start)
        side = next((d for d, ok in (("W", gx == 0), ("E", gx == w - 1), ("S", gy == 0), ("N", gy == h - 1)) if ok),
                    None)
        if side:
            walls[gx][gy].discard(side)                        # the exit
            return walls
    raise RuntimeError("no maze with the farthest cell on the outer wall for seed %d" % seed)


def exit_side(walls, c):
    """The open outer wall of cell c ('N'/'S'/'E'/'W'), or None"""
    w, h = len(walls), len(walls[0])
    for d, (dx, dy) in STEP.items():
        if d not in walls[c[0]][c[1]] and not _inside((c[0] + dx, c[1] + dy), w, h):
            return d
    return None


def farthest_cell(walls, start):
    """The cell farthest from the start along maze paths = the goal (= the exit cell)"""
    w, h = len(walls), len(walls[0])
    dist = {start: 0}; q = deque([start])
    while q:
        c = q.popleft()
        for d, (dx, dy) in STEP.items():
            n = (c[0] + dx, c[1] + dy)
            if d not in walls[c[0]][c[1]] and _inside(n, w, h) and n not in dist:
                dist[n] = dist[c] + 1; q.append(n)
    return max(dist, key=dist.get)


def wall_segments(walls, w, h, cell):
    """Convert walls into a list of non-overlapping segments (x0, y0, x1, y1)"""
    segs = []
    for x in range(w):
        for y in range(h):
            if 'N' in walls[x][y]: segs.append((x * cell, (y + 1) * cell, (x + 1) * cell, (y + 1) * cell))
            if 'E' in walls[x][y]: segs.append(((x + 1) * cell, y * cell, (x + 1) * cell, (y + 1) * cell))
            if y == 0 and 'S' in walls[x][y]: segs.append((x * cell, 0, (x + 1) * cell, 0))
            if x == 0 and 'W' in walls[x][y]: segs.append((0, y * cell, 0, (y + 1) * cell))
    return segs


def cell_center(c, cell):
    return np.array([(c[0] + 0.5) * cell, (c[1] + 0.5) * cell])

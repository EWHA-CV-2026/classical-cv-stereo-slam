"""PyBullet world: floor, maze walls, Husky robot, stereo camera rendering, wheel control"""
import os
import tempfile

import cv2
import numpy as np
import pybullet as p
import pybullet_data

from stereonav.projector import Projector


class SimWorld:
    LEFT_WHEELS, RIGHT_WHEELS = [2, 4], [3, 5]

    def __init__(self, cfg, segments, start_xy, goal_xy):
        self.cfg = cfg
        self.segments = segments
        if p.isConnected():
            p.disconnect()
        p.connect(p.DIRECT)                                   # DIRECT mode since Colab has no GUI
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81); p.setTimeStep(1 / 240)
        p.loadURDF("plane.urdf")

        # Wall texture: random pattern
        tex_dir = os.path.join(tempfile.gettempdir(), "stereonav_tex")
        os.makedirs(tex_dir, exist_ok=True)
        rng = np.random.default_rng(0)
        noise = rng.integers(40, 255, (64, 64, 1)).repeat(3, 2).astype(np.uint8)
        tex_path = os.path.join(tex_dir, "noise.png")
        cv2.imwrite(tex_path, cv2.resize(noise, (256, 256), interpolation=cv2.INTER_NEAREST))
        self.noise_tex = p.loadTexture(tex_path)
        self.wall_tex = self.noise_tex if cfg.wall_style == "noise" else None

        self.wall_ids = []
        for x0, y0, x1, y1 in segments:
            if y0 == y1: self._add_wall((x0 + x1) / 2, y0, abs(x1 - x0) + cfg.wall_t, cfg.wall_t)
            else:        self._add_wall(x0, (y0 + y1) / 2, cfg.wall_t, abs(y1 - y0) + cfg.wall_t)

        # Goal marker (no collision)
        gvis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.25 * cfg.cell, length=0.01, rgbaColor=[0.1, 0.8, 0.2, 1])
        p.createMultiBody(0, -1, gvis, basePosition=[goal_xy[0], goal_xy[1], 0.006])

        self.husky = p.loadURDF("husky/husky.urdf", [start_xy[0], start_xy[1], 0.1],
                                p.getQuaternionFromEuler([0, 0, np.pi / 2]), globalScaling=cfg.robot_scale)
        for _ in range(120):
            p.stepSimulation()

        self.cam_proj = p.computeProjectionMatrixFOV(cfg.cam_fov, cfg.cam_w / cfg.cam_h, cfg.cam_near, cfg.cam_far)
        self.projector = Projector(cfg)                        # used only when cfg.projector is True
        self.wheel_r = 0.165 * cfg.robot_scale
        self.track = 0.55 * cfg.robot_scale

    def _add_wall(self, cx, cy, lx, ly):
        cfg = self.cfg
        half = [lx / 2, ly / 2, cfg.wall_h / 2]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                  rgbaColor=[1, 1, 1, 1] if self.wall_tex is not None else [0.75, 0.72, 0.65, 1])
        b = p.createMultiBody(0, col, vis, basePosition=[cx, cy, cfg.wall_h / 2])
        if self.wall_tex is not None:
            p.changeVisualShape(b, -1, textureUniqueId=self.wall_tex)
        self.wall_ids.append(b)

    PLAIN_RGBA = [0.75, 0.72, 0.65, 1]

    def set_wall_style(self, style):
        """Change only the wall appearance (no need to rebuild the world). Also reused for the passive/active 2×2 experiment"""
        for b in self.wall_ids:
            if style == "noise":
                p.changeVisualShape(b, -1, textureUniqueId=self.noise_tex, rgbaColor=[1, 1, 1, 1])
            else:
                p.changeVisualShape(b, -1, textureUniqueId=-1, rgbaColor=self.PLAIN_RGBA)

    # ---- Robot state ----
    def robot_pose(self):
        """Ground-truth pose from the simulation (used in place of pose estimation until VO is implemented)"""
        pos, orn = p.getBasePositionAndOrientation(self.husky)
        return np.array(pos), p.getEulerFromQuaternion(orn)[2], np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)

    def camera_frame(self):
        pos, _, R = self.robot_pose()
        fwd, left, up = R[:, 0], R[:, 1], R[:, 2]
        center = pos + 0.30 * self.cfg.robot_scale * fwd + 0.45 * self.cfg.robot_scale * up
        return center, fwd, left, up

    # ---- Stereo camera ----
    def render_stereo(self, raw=False):
        """The two cameras are parallel (rectified stereo): a left point (u, v) appears at (u − d, v) on the right
        Returns: left RGB, right RGB, left ground-truth depth (evaluation only), left camera (position, forward, left, up),
                 left segmentation (per-pixel object id, evaluation only)
        raw=True also returns, as a 6th value, the left RGB *without* the projected pattern.
            The projected pattern moves with the robot, so feature-based VO must not see it. A real D435i works the same
            way: its projector is infrared, so the RGB camera sees a clean image. Without the projector this image is
            identical to the left RGB. Same rendering, no extra cost."""
        cfg = self.cfg
        center, fwd, left, up = self.camera_frame()
        out = []
        left_raw = None
        for s in (+0.5, -0.5):                                # left, right
            c = center + s * cfg.baseline * left
            img = p.getCameraImage(cfg.cam_w, cfg.cam_h, p.computeViewMatrix(c, c + fwd, up), self.cam_proj,
                                   renderer=p.ER_TINY_RENDERER)
            rgb = np.ascontiguousarray(np.reshape(img[2], (cfg.cam_h, cfg.cam_w, 4))[:, :, :3], dtype=np.uint8)
            zbuf = np.reshape(img[3], (cfg.cam_h, cfg.cam_w))
            depth = cfg.cam_far * cfg.cam_near / (cfg.cam_far - (cfg.cam_far - cfg.cam_near) * zbuf)
            seg = np.reshape(img[4], (cfg.cam_h, cfg.cam_w))   # per-pixel object id (evaluation only)
            if s > 0:
                left_raw = rgb                                 # before the pattern is added (apply returns a new array)
            if cfg.projector:                                  # active stereo: add the projected pattern (light physics only;
                rgb = self.projector.apply(rgb, depth, +1 if s > 0 else -1)   # the GT depth is not given to the matcher)
            out.append((rgb, depth, seg))
        res = (out[0][0], out[1][0], out[0][1], (center + 0.5 * cfg.baseline * left, fwd, left, up), out[0][2])
        return res + (left_raw,) if raw else res

    # ---- Drive ----
    def set_wheels(self, v, w):
        """Differential drive: (forward speed v, turning speed w) → left/right wheel angular velocities"""
        wl = (v - w * self.track / 2) / self.wheel_r
        wr = (v + w * self.track / 2) / self.wheel_r
        for j in self.LEFT_WHEELS:
            p.setJointMotorControl2(self.husky, j, p.VELOCITY_CONTROL, targetVelocity=wl, force=60)
        for j in self.RIGHT_WHEELS:
            p.setJointMotorControl2(self.husky, j, p.VELOCITY_CONTROL, targetVelocity=wr, force=60)

    def step(self):
        p.stepSimulation()

    def touching_wall(self):
        return any(len(p.getContactPoints(self.husky, w)) > 0 for w in self.wall_ids)

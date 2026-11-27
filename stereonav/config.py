"""모든 설정값. 실험할 때는 run_navigation.py의 명령줄 옵션으로 바꾸거나 이 파일의 기본값을 수정"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Config:
    # ---- 미로 ----
    seed: int = 1
    maze_w: int = 5
    maze_h: int = 5
    cell: float = 1.0            # 미로 한 칸 [m]
    wall_h: float = 0.5          # 벽 높이 [m]
    wall_t: float = 0.06         # 벽 두께 [m]
    wall_style: str = "noise"    # "noise"(무늬 벽) / "plain"(단색 벽: 패시브 스테레오가 실패하는 조건)
    robot_scale: float = 0.5     # Husky 크기 배율

    # ---- 스테레오 카메라 ----
    cam_w: int = 320
    cam_h: int = 240
    cam_fov: float = 70.0        # 세로 화각 [deg] (가로 약 86°)
    cam_near: float = 0.05
    cam_far: float = 15.0
    baseline: float = 0.15       # 카메라 간격 [m]
    max_disp: int = 128          # 탐색할 최대 disparity [px] → 최소 측정 거리 = f·B / max_disp
    ncc_win: int = 9             # 매칭 윈도우 크기 [px]
    ncc_min: float = 0.75        # 이보다 낮은 매칭 점수는 버림
    tex_min: float = 60.0        # 윈도우 내 가로 방향 밝기 변화(Ix² 평균)가 이보다 작으면 버림
    lr_tol: float = 1.0          # 좌우 일관성 검사 허용 오차 [px]
    max_range: float = 2.0       # 이 거리까지만 지도에 반영 [m]

    # ---- 매칭 방식 (팀원 A, 11/26) ----
    # stereo_mode   "single": 원본 해상도에서 disparity 0~max_disp 전체 탐색 (기존, 느림)
    #               "pyramid": Gaussian pyramid coarse-to-fine (약 6배 빠름, 정확도 비슷)
    # pyr_levels    영상을 몇 번 절반으로 줄일지. 1이면 160×120에서 대략 탐색 (2 이상은 미검증)
    # coarse_win    저해상도 매칭 윈도우 [px]. 영상이 작아졌으므로 원본(9)보다 작게
    # coarse_fill   저해상도에서 실패한 픽셀을 주변 값으로 채우는 범위 [px] (0이면 끔)
    #               끄면 벽 0.3m 거리에서 depth 획득률이 절반으로 떨어짐 (14% → 7%)
    # search_r      원본 해상도에서 다시 확인할 범위: 2·d_coarse ± search_r [px]
    #               크게 하면 느려지고, 작게 하면 놓치는 픽셀이 늘어남
    # smooth_sigma  매칭 전 Gaussian smoothing σ [px] (0이면 끔). 노이즈 실험 때 0.8~1.0
    # noise_std     (실험용) 영상에 더할 가우시안 잡음 σ [밝기값] (0이면 끔)
    #               시뮬레이션 영상이 너무 깨끗하므로 D435i 비교의 "노이즈 영상" 조건으로 사용
    stereo_mode: str = "pyramid"
    pyr_levels: int = 1
    coarse_win: int = 5
    coarse_fill: int = 7
    search_r: int = 3
    smooth_sigma: float = 0.0
    noise_std: float = 0.0

    # ---- 지도 ----
    grid_res: float = 0.05       # 지도 한 칸 [m]
    map_margin: float = 0.5      # 미로 바깥 여백 [m]
    pts_per_cell: int = 15       # 한 프레임에서 한 칸에 점이 이만큼 모여야 장애물 표 1개
    hit_thresh: int = 2          # 장애물 표가 이만큼 쌓여야 장애물로 판단
    hit_max: int = 4             # 장애물 표 상한 (빈 공간 관찰로 지울 수 있게)

    # ---- 벽 직선 보정 (Canny + Hough) ----
    use_wall_refine: bool = True
    hough_thresh: int = 15       # Hough 투표 임계값
    min_line_len: float = 0.30   # 이보다 짧은 선분은 무시 [m]
    max_line_gap: float = 0.25   # 이보다 짧은 끊김은 이어 붙임 [m]
    angle_tol: float = 10.0      # 수평·수직에서 이 각도 이내인 선만 벽으로 인정 [deg]

    # ---- 경로 계획 ----
    inflate: float = 0.28        # 장애물 팽창 반경 [m]
    clearance: float = 0.55      # 벽에서 이 거리 안쪽은 경로 비용을 높임 [m]

    # ---- 주행 ----
    perceive_dt: float = 0.25    # 인식·재계획 주기 [s]
    max_sim_sec: float = 240.0   # 최대 주행 시간 (시뮬레이션 시간)
    v_max: float = 0.45          # 최대 전진 속도 [m/s]
    w_max: float = 1.5           # 최대 회전 속도 [rad/s]
    lookahead: float = 0.35      # 경로 추종 전방 거리 [m]
    goal_tol: float = 0.2        # 목적지 도착 판정 거리 [m]

    # ---- 카메라 내부 파라미터 (자동 계산) ----
    @property
    def focal(self):
        return (self.cam_h / 2) / np.tan(np.radians(self.cam_fov) / 2)

    @property
    def cx(self):
        return (self.cam_w - 1) / 2

    @property
    def cy(self):
        return (self.cam_h - 1) / 2

    @property
    def z_min(self):
        return self.focal * self.baseline / self.max_disp

"""Visual odometry (팀원 C 담당 예정)

현재 주행 루프는 시뮬레이션 정답 위치(SimWorld.robot_pose)를 사용
구현 후 run_navigation.py에서 정답 위치 대신 이 모듈의 추정 위치를 쓰도록 교체

계획: 연속 프레임 왼쪽 영상에서 SIFT 매칭 → 스테레오 depth로 3D 좌표 → 바닥 평면 투영 →
      RANSAC으로 2D 강체 변환(회전 + 이동) 추정 → 누적
"""


def estimate_motion(prev_left, prev_depth, cur_left, cur_depth, cfg):
    """반환: 로봇 좌표계 기준 이동량 (dx [m], dy [m], dyaw [rad])"""
    raise NotImplementedError("visual odometry 구현 예정")

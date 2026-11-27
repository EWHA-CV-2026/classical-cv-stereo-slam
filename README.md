# 고전 CV 기법을 활용한 Depth Camera & SLAM

카메라 두 대와 고전 컴퓨터비전 기법만으로 스테레오 Depth 카메라를 직접 구현하고,
PyBullet 미로에서 LiDAR 없이 지도를 만들며 목적지까지 자율주행

로봇은 미로 지도를 모르고 목적지 좌표만 앎. 0.25초마다 좌/우 카메라 영상으로 depth를 직접 계산하고,
그 depth로 점유 지도를 채운 뒤 A*로 경로를 다시 계획하면서 주행. 정답 depth와 정답 벽은 평가에만 사용

## 파이프라인과 수업 기법

| 단계 | 수업 기법 | 파일 |
| --- | --- | --- |
| 매칭 전 잡음 억제 | Gaussian smoothing | `stereo.py` |
| 좌/우 영상 대응점 찾기 | cross-correlation(정규화 NCC), 이웃 연산(box filter) | `stereo.py` |
| 빠른 대응점 탐색 | image sampling, Gaussian pyramid(coarse-to-fine), image warping(remap) | `stereo.py` |
| depth 잡음 제거 | median filter | `stereo.py` |
| depth → 3D 점 → 지도 | 투영 변환(카메라 행렬), 좌표 변환 | `mapping.py` |
| 끊긴 벽 직선 복원 | Canny edge detector, Hough transform | `mapping.py` |
| 장애물 팽창 | 이웃 연산(dilation) | `mapping.py` |
| 로봇 위치 추정 (예정) | SIFT, RANSAC, 변환 추정 | `vo.py` |

## 구조

| 파일 | 역할 | 담당 |
| --- | --- | --- |
| `run_navigation.py` | 공용 실행 파일: 미로 생성 → 주행 루프 → 평가 → 영상·지표 저장 | 공통 |
| `stereonav/config.py` | 모든 설정값과 설명 | 공통 |
| `stereonav/maze.py` | 미로 생성 (월드 생성·평가에만 사용) | 공통 |
| `stereonav/world.py` | PyBullet 월드, Husky 로봇, 스테레오 카메라, 벽 스타일 전환, 바퀴 제어 | 공통 |
| `stereonav/stereo.py` | 스테레오 Depth 계산 (single / Gaussian pyramid) | A |
| `stereonav/mapping.py` | 점유 지도 (장애물·빈 공간 표, Canny + Hough 벽 보정, 계획용 격자) | B |
| `stereonav/planner.py` | A* 경로 계획 | B |
| `stereonav/vo.py` | Visual odometry (구현 예정) | C |
| `stereonav/evaluation.py` | 평가 지표 (depth 오차, 획득률, 벽 획득률, 지도 IoU) | 공통 |
| `stereonav/visualization.py` | 결과 영상 프레임 합성 | 공통 |
| `experiments/depth_check.py` | 한 프레임에서 single/pyramid × 무늬/단색 벽 depth 비교 | A |
| `experiments/batch_eval.py` | 여러 미로를 영상 없이 돌려 지표를 CSV로 모으기 | B |

## 실행

```bash
pip install -r requirements.txt

# 주행 1회 (영상 + 지표 저장 → outputs/)
python run_navigation.py --seed 1
python run_navigation.py --seed 1 --stereo-mode single     # 전체 탐색 매칭 (느림)
python run_navigation.py --seed 1 --wall-style plain       # 단색 벽
python run_navigation.py --seed 1 --no-wall-refine         # Hough 벽 보정 끄기
python run_navigation.py --seed 3 --no-video               # 지표만 (빠름)

# 실험
python -m experiments.depth_check --seed 1                 # depth 점검 표 + depth_check.png
python -m experiments.batch_eval --seeds 1 2 3 7           # 여러 미로 → batch_*.csv
```

나머지 설정은 `stereonav/config.py`의 기본값을 바꿔서 실행

### Google Colab

```python
!git clone https://github.com/<organization>/<repository>.git
%cd <repository>
!pip install -q -r requirements.txt
!python run_navigation.py --seed 1

from base64 import b64encode
from IPython.display import HTML
mp4 = open("outputs/stereo_nav_seed1_noise_pyramid.mp4", "rb").read()
HTML('<video width=900 controls loop><source src="data:video/mp4;base64,%s" type="video/mp4"></video>' % b64encode(mp4).decode())
```

## 출력

- `outputs/metrics_seed<N>_<벽>_<매칭>.json`: 주행 1회 지표
- `outputs/stereo_nav_seed<N>_<벽>_<매칭>.mp4`: 결과 영상
  - 왼쪽: 실제 월드(보기용), 노란 선은 현재 계획 경로, 빨간 선은 실제 궤적
  - 가운데: 로봇이 스테레오로 만든 지도 (회색 미관찰, 흰색 관찰, 검정 감지된 벽, 분홍 팽창 영역)
  - 오른쪽: 왼쪽 카메라 / 직접 계산한 depth (검정은 못 구한 픽셀) / 정답 depth (평가 전용)

| 지표 | 의미 |
| --- | --- |
| `reached` / `sim_time_s` / `collisions` | 도착 여부 / 시뮬레이션 시간 [s] / 벽 충돌 횟수 |
| `no_path` | A*가 경로를 못 찾은 재계획 횟수 |
| `depth_rel_err_median` | 주행 중 depth 상대오차 중앙값 |
| `depth_valid_ratio` / `wall_valid_ratio` | 0.2~2m 픽셀의 depth 획득률 / 벽 픽셀만의 획득률 |
| `map_iou_raw` / `map_iou_refined` | 정답 벽 대비 지도 IoU (Hough 보정 전 / 후) |
| `stereo_s_per_frame` | 프레임당 depth 계산 시간 |

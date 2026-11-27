"""직접 만든 스테레오 Depth 계산 (NCC 블록 매칭) — 팀원 A 담당

외부에서 부르는 함수는 StereoMatcher.compute_depth(left_rgb, right_rgb) -> (depth, valid) 하나
cfg.stereo_mode에 따라 아래 두 방식 중 하나를 사용

수업 기법: Gaussian smoothing, cross-correlation(정규화 NCC), 이웃 연산(box filter),
          image sampling, Gaussian pyramid(coarse-to-fine), image warping(remap), median filter

[공통 단계]
1. disparity d마다 오른쪽 영상을 d만큼 밀고, 윈도우 단위 정규화 상호상관(NCC) 계산
2. 픽셀마다 NCC가 가장 큰 d 선택 → 주변 값에 포물선을 맞춰 서브픽셀 보정
3. 무효 처리
   - 매칭 점수 낮음
   - 가로 방향 질감 부족 (가로 경계선은 좌우로 밀어도 똑같아 보이는 aperture 문제)
   - 좌우 일관성 검사 실패 (오른쪽 영상 기준으로 다시 찾은 disparity와 다름)
   → median filter
4. depth z = f · B / d

[함수 구조]
compute_depth(왼쪽, 오른쪽)
 ├─ "single"  → depth_single()
 │     to_gray → ncc_cost_volume(전체 disparity) → argmax → 서브픽셀
 │     → 검사(NCC 점수, 가로 질감, 좌우 일관성) → finish(median filter → depth)
 └─ "pyramid" → depth_pyramid()
       ① to_gray → pyr_down (Gaussian blur 후 짝수 행·열만 남김: 320×240 → 160×120)
       ② 160×120에서 ncc_cost_volume(disparity 0~64 전체) + 좌우 일관성 검사
       ③ 실패한 픽셀은 주변 유효 disparity 중 최댓값으로 채움 (coarse_fill)
       ④ disparity × 2 해서 320×240으로 올리고, ±search_r 후보만 ncc_at_disparity로 다시 비교
       ⑤ 후보 범위 끝에서 최댓값이면 버림 → 서브픽셀 → 질감 검사 → finish

[pyramid가 빠른 이유]
single은 320×240 영상 전체에 대해 disparity 128개를 모두 비교
pyramid는 픽셀 수 1/4인 영상에서 disparity 64개를 비교하고(= 계산량 1/8), 원본에서는 후보 7개만 확인
측정값(seed 1 출발 위치): single 0.22s → pyramid 0.03s, 상대오차 2.5% → 2.6% (실행 환경에 따라 다름)
"""
import cv2
import numpy as np


class StereoMatcher:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)            # noise_std 실험용 (재현 가능하도록 seed 고정)

    # ---------- 공통 도구 ----------
    def box(self, img, win=None):
        win = win or self.cfg.ncc_win
        return cv2.blur(img, (win, win), borderType=cv2.BORDER_REFLECT)

    def to_gray(self, rgb):
        """회색조 변환 + (실험용) 센서 잡음 + 매칭 전 Gaussian smoothing"""
        cfg = self.cfg
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if cfg.noise_std > 0:                                  # 센서 잡음 흉내
            g = g + self.rng.normal(0, cfg.noise_std, g.shape).astype(np.float32)
        if cfg.smooth_sigma > 0:                               # 매칭 전 잡음 억제
            g = cv2.GaussianBlur(g, (0, 0), cfg.smooth_sigma)
        return g

    @staticmethod
    def pyr_down(img):
        """Gaussian pyramid 한 단계: 앨리어싱 방지를 위해 σ=1 Gaussian으로 고주파를 없앤 뒤 짝수 행·열만 남김"""
        return cv2.GaussianBlur(img, (5, 5), 1.0)[::2, ::2].copy()

    def ncc_cost_volume(self, L, R, max_disp, win):
        """전체 탐색 NCC: disparity 0~max_disp 각각의 NCC (D+1, H, W)"""
        box = self.box
        H, W = L.shape
        mL = box(L, win); varL = box(L * L, win) - mL ** 2
        cost = np.full((max_disp + 1, H, W), -1.0, np.float32)
        for d in range(1, max_disp + 1):
            Rs = np.empty_like(R); Rs[:, d:] = R[:, :-d]; Rs[:, :d] = R[:, :1]
            mR = box(Rs, win); varR = box(Rs * Rs, win) - mR ** 2
            ncc = (box(L * Rs, win) - mL * mR) / np.sqrt(np.maximum(varL * varR, 1e-6))
            ncc[:, :d] = -1.0                                  # 오른쪽 영상 밖
            cost[d] = ncc
        return cost

    def lr_check(self, cost, d_best):
        """오른쪽 영상 기준으로 다시 찾은 disparity가 왼쪽 기준과 같은지 검사"""
        D, H, W = cost.shape
        costR = np.full_like(cost, -1.0)
        for d in range(1, D):
            costR[d][:, :W - d] = cost[d][:, d:]              # 오른쪽 픽셀 x ↔ 왼쪽 픽셀 x+d
        dR = np.argmax(costR, axis=0)
        xs = np.arange(W)[None, :] - d_best
        dR_at = np.take_along_axis(dR, np.clip(xs, 0, W - 1), 1)
        return (np.abs(dR_at - d_best) <= self.cfg.lr_tol) & (xs >= 0)

    @staticmethod
    def subpixel(cm, c0, cp):
        """최고점과 양옆 세 점에 포물선을 맞춰 소수점 disparity 보정량 계산"""
        denom = cm - 2 * c0 + cp
        with np.errstate(divide="ignore", invalid="ignore"):
            sub = np.where(np.abs(denom) > 1e-6, 0.5 * (cm - cp) / denom, 0.0)
        return np.clip(np.nan_to_num(sub), -0.5, 0.5)

    def texture_ok(self, L, win):
        """가로 방향 질감 검사 (aperture 문제 픽셀 제거)"""
        gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
        return self.box(gx * gx, win) > self.cfg.tex_min

    def finish(self, disp, valid):
        """median filter → depth"""
        cfg = self.cfg
        disp = np.where(valid, disp, 0).astype(np.float32)
        disp = cv2.medianBlur(disp, 5)
        valid = valid & (disp > 1.0)
        depth = np.where(valid, cfg.focal * cfg.baseline / np.maximum(disp, 1e-3), 0.0)
        return depth, valid

    # ---------- 방법 1: 단일 해상도 (기존) ----------
    def depth_single(self, left_rgb, right_rgb):
        cfg = self.cfg
        D = cfg.max_disp
        L, R = self.to_gray(left_rgb), self.to_gray(right_rgb)
        cost = self.ncc_cost_volume(L, R, D, cfg.ncc_win)
        d_best = np.argmax(cost, axis=0)
        c0 = np.take_along_axis(cost, d_best[None], 0)[0]
        cm = np.take_along_axis(cost, np.clip(d_best - 1, 0, D)[None], 0)[0]
        cp = np.take_along_axis(cost, np.clip(d_best + 1, 0, D)[None], 0)[0]
        disp = d_best + self.subpixel(cm, c0, cp)
        valid = (c0 > cfg.ncc_min) & self.texture_ok(L, cfg.ncc_win) & self.lr_check(cost, d_best) \
                & (d_best > 1) & (d_best < D)
        return self.finish(disp, valid)

    # ---------- 방법 2: Gaussian pyramid coarse-to-fine ----------
    def ncc_at_disparity(self, L, R, mL, varL, d, win):
        """픽셀마다 서로 다른 disparity d(y,x)로 오른쪽 영상을 당겨 온 뒤(image warping) 윈도우 NCC 계산

        원본 해상도에서는 픽셀마다 확인할 disparity가 다름. 픽셀마다 윈도우 81칸을 따로 모으면 너무 느려서
        (후보 하나에 0.03s), 오른쪽 영상을 픽셀별 disparity만큼 한 번에 당겨 온 뒤(cv2.remap) 기존처럼
        box filter로 NCC를 계산. 윈도우 안 이웃 픽셀은 각자의 d를 쓰므로 d가 매끄러운 곳에서는 일반 NCC와 같고,
        depth가 갑자기 바뀌는 경계에서만 약간의 근사가 생김
        """
        box = self.box
        H, W = L.shape
        map_x = (np.arange(W, dtype=np.float32)[None, :] - d.astype(np.float32))
        map_y = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, 1)
        Rw = cv2.remap(R, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        mR = box(Rw, win); varR = box(Rw * Rw, win) - mR ** 2
        ncc = (box(L * Rw, win) - mL * mR) / np.sqrt(np.maximum(varL * varR, 1e-6))
        return np.where(map_x >= 0, ncc, -1.0)

    def depth_pyramid(self, left_rgb, right_rgb):
        cfg, box = self.cfg, self.box
        L, R = self.to_gray(left_rgb), self.to_gray(right_rgb)
        # 1) pyramid 만들기 (level 0 = 원본)
        pyrL, pyrR = [L], [R]
        for _ in range(cfg.pyr_levels):
            pyrL.append(self.pyr_down(pyrL[-1])); pyrR.append(self.pyr_down(pyrR[-1]))
        # 2) 가장 낮은 해상도에서 전체 탐색 (탐색 범위도 2^k 배 줄어듦)
        s = 2 ** cfg.pyr_levels
        Lc, Rc = pyrL[-1], pyrR[-1]
        cost = self.ncc_cost_volume(Lc, Rc, cfg.max_disp // s, cfg.coarse_win)
        d_c = np.argmax(cost, axis=0)
        c_c = np.take_along_axis(cost, d_c[None], 0)[0]
        valid_c = (c_c > cfg.ncc_min) & self.lr_check(cost, d_c) & (d_c > 0)
        if cfg.coarse_fill:
            # 저해상도에서 실패한 픽셀은 주변 유효 disparity 중 최댓값(= 더 가까운 쪽)으로 채워
            # 원본 해상도에서 다시 판단할 기회를 줌. 최종 유효성은 원본 해상도의 검사가 결정
            # 벽에 가까이 가면 벽 무늬 블록 하나가 매칭 윈도우보다 커져서 블록 경계에서만 매칭되는데,
            # 이 단계가 없으면 벽 0.3m 거리에서 depth 획득률이 single의 절반(14% → 7%)으로 떨어짐 (채우면 12%로 회복)
            # 최댓값을 쓰는 이유: 가까운 장애물을 놓치는 쪽이 더 위험하기 때문
            k = np.ones((cfg.coarse_fill, cfg.coarse_fill), np.uint8)
            d_fill = cv2.dilate(np.where(valid_c, d_c, 0).astype(np.float32), k).astype(np.int64)
            d_c = np.where(valid_c, d_c, d_fill)
            valid_c = d_c > 0
        # 3) 한 단계씩 올라가며: disparity ×2 후 ±search_r 범위만 다시 탐색
        d_cur, valid_cur = d_c.astype(np.int32), valid_c
        offs = np.arange(-cfg.search_r, cfg.search_r + 1)
        for lvl in range(cfg.pyr_levels - 1, -1, -1):
            Ll, Rl = pyrL[lvl], pyrR[lvl]
            H, W = Ll.shape
            win = cfg.ncc_win if lvl == 0 else cfg.coarse_win
            d_init = 2 * cv2.resize(d_cur.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
            valid_up = cv2.resize(valid_cur.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            mL = box(Ll, win); varL = box(Ll * Ll, win) - mL ** 2
            local = np.stack([self.ncc_at_disparity(Ll, Rl, mL, varL, np.clip(d_init + k, 0, None), win)
                              for k in offs])                  # (2R+1, H, W)
            k_best = np.argmax(local, axis=0)
            c0 = np.take_along_axis(local, k_best[None], 0)[0]
            d_cur = np.clip(d_init + offs[k_best], 0, None)
            # 탐색 범위 끝에서 최대 → coarse 추정이 틀렸을 가능성이 크므로 버림
            inside = (k_best > 0) & (k_best < 2 * cfg.search_r)
            valid_cur = valid_up & inside & (c0 > cfg.ncc_min)
        # 4) level 0: 서브픽셀 + 질감 검사 + median
        kc = np.clip(k_best, 1, 2 * cfg.search_r - 1)
        cm = np.take_along_axis(local, (kc - 1)[None], 0)[0]
        cp = np.take_along_axis(local, (kc + 1)[None], 0)[0]
        disp = d_cur + self.subpixel(cm, c0, cp)
        valid = valid_cur & self.texture_ok(L, cfg.ncc_win) & (d_cur > 1) & (d_cur < cfg.max_disp)
        return self.finish(disp, valid)

    # ---------- 외부에서 부르는 함수 ----------
    def compute_depth(self, left_rgb, right_rgb):
        """반환: depth [m] (H, W), valid (H, W) bool"""
        if self.cfg.stereo_mode == "pyramid":
            return self.depth_pyramid(left_rgb, right_rgb)
        return self.depth_single(left_rgb, right_rgb)

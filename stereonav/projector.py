"""Active stereo: a pattern projector between the two cameras (like the IR projector of a RealSense D435i) — owned by team member A

Course techniques: Fourier transform (pattern spectrum, band-pass design), point operations (intensity addition,
                   inverse-square falloff), image warping (remap)

[Why]
On plain (textureless) walls, NCC has nothing to match and the depth valid ratio drops to ~1%.
A projector paints its own texture onto the scene, so any surface becomes matchable.

[Projection model]
The projector sits at the middle of the baseline, faces the same direction, and has the same focal length as the
cameras but a slightly wider field of view (so it also lights the image edges, as on the D435i).
A pixel (u, v) of a camera with ground-truth depth z sees the 3D point X = z·K⁻¹(u, v, 1).
Moving the origin by ±B/2 to the projector and projecting again gives the projector pixel
    left camera : u_p = u − f·B / (2z)        right camera : u_p = u + f·B / (2z)        v_p = v
i.e. each camera sees the pattern shifted by half the disparity, so the left/right images keep a consistent
disparity of f·B/z on the pattern. One cv2.remap per camera does the projection.
Since camera and projector share the same field of view, one pattern pixel always covers about one camera pixel
regardless of distance → the spectrum designed in projector pixels is the spectrum the matcher sees.

Brightness: I' = I + gain · P(u_p, v_p) · min(1, (ref_dist / z)²)   (inverse-square falloff of projected light)
Limitation: projector shadows (surfaces the projector cannot see but a camera can) are ignored. With B = 15 cm and
walls ≥ 0.2 m away these regions are thin bands at wall corners.

[Patterns] (kind name → make_pattern)
- "dots"      random dots (D435i style), sparse bright dots on black
- "noise"     white noise: every frequency equally (including ones the coarse pyramid level cannot see)
- "stripes"   vertical stripes with period 8 px: a single horizontal frequency → repeating NCC peaks
- "hstripes"  horizontal stripes: no horizontal variation → aperture problem
- "bandpass"  white noise filtered in the Fourier domain to the band the matcher can use (designed pattern, see below)

[Band-pass design (Fourier)]
Lower edge f_lo: the window must contain at least ~one full period, period ≤ ncc_win px → f ≥ 1/ncc_win
          (coarse level: window coarse_win at half resolution → period ≤ 2·coarse_win full-resolution px)
Upper edge f_hi: the pyramid level drops everything above the coarse Nyquist frequency (0.25 cycles/px at full resolution)
          after a σ=1 Gaussian blur, so energy above it is wasted at the coarse search
Random phase within the band → no periodicity → a single, sharp autocorrelation peak (no repeating NCC matches).
"""
import cv2
import numpy as np

PATTERNS = ["dots", "noise", "stripes", "hstripes", "bandpass"]


def bandpass_noise(h, w, f_lo, f_hi, rng):
    """White noise kept only in the annulus f_lo ≤ |f| ≤ f_hi [cycles/px] (Fourier filtering), normalized to [0, 1]"""
    spec = np.fft.fft2(rng.standard_normal((h, w)))
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    img = np.real(np.fft.ifft2(spec * ((r >= f_lo) & (r <= f_hi))))
    return np.clip(0.5 + img / (3 * img.std()), 0, 1)               # ±1.5σ → [0, 1] (contrast ≈ dots, ~0.3)


def make_pattern(kind, h, w, cfg, seed=0):
    """Pattern image P in [0, 1], shape (h, w) in projector pixels"""
    rng = np.random.default_rng(seed)
    if kind == "dots":
        p = (rng.random((h, w)) < cfg.proj_dot_density).astype(np.float32)
        return np.clip(cv2.GaussianBlur(p, (0, 0), 0.6) * 3, 0, 1)        # slightly blurred dots (optics)
    if kind == "noise":
        return rng.random((h, w)).astype(np.float32)
    if kind == "stripes":
        return np.tile(0.5 + 0.5 * np.sign(np.sin(2 * np.pi * np.arange(w) / 8)), (h, 1)).astype(np.float32)
    if kind == "hstripes":
        return np.tile((0.5 + 0.5 * np.sign(np.sin(2 * np.pi * np.arange(h) / 8)))[:, None], (1, w)).astype(np.float32)
    if kind == "bandpass":
        f_lo = 1.0 / min(cfg.ncc_win, 2 * cfg.coarse_win)                   # ≥ one period inside the matching window
        f_hi = 0.25                                                         # coarse-level Nyquist (full-resolution units)
        return bandpass_noise(h, w, f_lo, f_hi, rng).astype(np.float32)
    raise ValueError("unknown pattern: %s" % kind)


class Projector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.set_pattern(cfg.proj_pattern)

    def set_pattern(self, kind):
        """The projector has the same focal length but a wider field of view than the cameras (like the D435i):
        `margin` extra pattern pixels on the left/right so the half-disparity shift never runs off the pattern"""
        cfg = self.cfg
        self.kind = kind
        self.margin = cfg.max_disp // 2 + 2                                 # = f·B / (2·z_min) + slack
        self.pattern = make_pattern(kind, cfg.cam_h, cfg.cam_w + 2 * self.margin, cfg)

    def apply(self, rgb, depth, side):
        """Add the projected pattern to one camera image. side = +1 for the left camera, −1 for the right camera"""
        cfg = self.cfg
        H, W = depth.shape
        hit = depth < cfg.cam_far * 0.99                                    # pixels that see a surface (not the sky)
        z = np.maximum(depth, 1e-3)
        map_x = (self.margin + np.arange(W, dtype=np.float32)[None, :]
                 - side * cfg.focal * cfg.baseline / (2 * z)).astype(np.float32)
        map_y = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, 1)
        P = cv2.remap(self.pattern, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        light = cfg.proj_gain * P * np.minimum(1.0, (cfg.proj_ref_dist / z) ** 2) * hit
        return np.clip(rgb.astype(np.float32) + light[..., None], 0, 255).astype(np.uint8)

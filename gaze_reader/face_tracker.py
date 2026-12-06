"""
face_tracker.py
---------------
Per-frame face analysis for webcam gaze estimation.

    frame (BGR) --> MediaPipe Face Mesh (478 landmarks, iris refined)
                --> solvePnP head pose (rvec, tvec) against a rigid 6-point face model
                --> normalized iris offsets in each eye's own corner-aligned frame
                --> Eye Aspect Ratio (EAR) blink detection (freezes eye features)
                --> upper-eyelid height (tracks vertical gaze better than the iris)
                --> optional EMA smoothing (head pose by default; eyes raw)

The public entry point is `FaceTracker.process(frame) -> FaceFeatures`.
`FaceFeatures.feature_vector()` is what gaze_mapper.py regresses on:

    [ L_iris_x, L_iris_y, L_lid,  R_iris_x, R_iris_y, R_lid,  rvec(3),  tvec(3) ]   (12-D)

Conventions
-----------
* Frames are processed UN-MIRRORED (raw camera image). Mirror only for display.
  The 3D model below assumes landmark 33 (subject's right eye) appears on the
  image's left, which is only true for an un-mirrored frame.
* "Left"/"right" eye always means the SUBJECT's left/right.
* 3D model is in OpenCV camera convention (x right, y down, z away from camera),
  units in millimetres, nose tip at the origin. A face looking straight at the
  camera therefore gives rvec ~ (0, 0, 0), which keeps the regression features
  small and well-behaved (no 180-degree flips).

Run this file directly for a live debug view:  python face_tracker.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

# --------------------------------------------------------------------------- #
# MediaPipe Face Mesh landmark indices
# --------------------------------------------------------------------------- #
# Head-pose (PnP) landmarks
NOSE_TIP = 1
CHIN = 152
R_EYE_OUTER = 33     # subject's right eye, outer corner (image left)
L_EYE_OUTER = 263    # subject's left eye, outer corner (image right)
R_MOUTH = 61         # subject's right mouth corner (image left)
L_MOUTH = 291        # subject's left mouth corner (image right)
PNP_IDX = [NOSE_TIP, CHIN, R_EYE_OUTER, L_EYE_OUTER, R_MOUTH, L_MOUTH]

# Generic adult face model (mm), same order as PNP_IDX.
# OpenCV camera frame: +x image-right, +y image-down, +z into the scene.
FACE_MODEL_3D = np.array(
    [
        [0.0, 0.0, 0.0],        # nose tip
        [0.0, 66.0, 13.0],      # chin
        [-45.0, -34.0, 27.0],   # right eye outer corner
        [45.0, -34.0, 27.0],    # left eye outer corner
        [-30.0, 30.0, 25.0],    # right mouth corner
        [30.0, 30.0, 25.0],     # left mouth corner
    ],
    dtype=np.float64,
)

# Eye corners: (image-left corner, image-right corner) so the eye x-axis
# points image-right for BOTH eyes -> iris_x has the same sign meaning for both.
R_EYE_CORNERS = (33, 133)    # right eye: outer, inner
L_EYE_CORNERS = (362, 263)   # left eye: inner, outer

# Iris centers (available only with refine_landmarks=True)
R_IRIS_CENTER = 468
L_IRIS_CENTER = 473
R_IRIS_RING = [469, 470, 471, 472]
# Upper-eyelid midpoints. The upper lid rides on the eyeball and follows vertical
# gaze closely, while the iris's vertical motion is small and partly occluded.
R_UPPER_LID = 159
L_UPPER_LID = 386
L_IRIS_RING = [474, 475, 476, 477]

# 6-point EAR contours (p1..p6, Soukupova & Cech 2016 ordering)
#   p1/p4 = horizontal corners, (p2,p6) and (p3,p5) = vertical pairs
R_EYE_EAR = [33, 160, 158, 133, 153, 144]
L_EYE_EAR = [362, 385, 387, 263, 373, 380]


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
class EMAFilter:
    """Exponential moving average: y_t = a * x_t + (1 - a) * y_{t-1}.

    alpha in (0, 1]; higher = more responsive, lower = smoother.
    Works on scalars or numpy arrays. Reusable for screen-space smoothing in main.py.
    """

    def __init__(self, alpha: float = 0.4):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value: Optional[np.ndarray] = None

    def update(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.value is None or self.value.shape != x.shape:
            self.value = x.copy()
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value.copy()

    def reset(self) -> None:
        self.value = None


class OneEuroFilter:
    """One Euro filter (Casiez et al., CHI 2012) for the on-screen gaze dot.

    Adaptive low-pass: when the signal is still (fixation) the cutoff stays at
    `min_cutoff` Hz -> strong smoothing / low jitter; when it moves fast (saccade)
    the cutoff rises with speed (`beta` * |velocity|) -> low lag. Much better
    than a fixed EMA for gaze. Units: min_cutoff in Hz, beta in 1/(px/s).
    """

    def __init__(self, min_cutoff: float = 0.8, beta: float = 0.004, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: Optional[np.ndarray] = None
        self.dx: Optional[np.ndarray] = None
        self.t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def update(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.x is None or self.t is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()

    def reset(self) -> None:
        self.x = self.dx = self.t = None


def eye_aspect_ratio(pts: np.ndarray) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|). pts: (6, 2) in pixels."""
    p1, p2, p3, p4, p5, p6 = pts
    horiz = np.linalg.norm(p1 - p4)
    if horiz < 1e-6:
        return 0.0
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horiz))


def iris_offset(iris: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray) -> np.ndarray:
    """Iris position in an eye-local frame, normalized by eye width.

    Origin = midpoint of the two corners; x-axis = unit vector corner_a -> corner_b;
    y-axis = x rotated +90 deg (points image-down when the head is upright).
    Dividing by eye width makes the feature invariant to distance from the camera,
    and using the corner axis (not image axes) removes in-plane head roll.

    Returns (2,) array: roughly x in [-0.25, 0.25], y in [-0.1, 0.1].
    """
    axis = corner_b - corner_a
    width = np.linalg.norm(axis)
    if width < 1e-6:
        return np.zeros(2)
    u = axis / width
    v = np.array([-u[1], u[0]])
    d = iris - 0.5 * (corner_a + corner_b)
    return np.array([d @ u, d @ v]) / width


def lid_height(lid: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray) -> float:
    """Signed height of the upper-lid midpoint above the corner axis / eye width.
    Positive = lid raised (looking up); decreases as gaze goes down."""
    axis = corner_b - corner_a
    width = np.linalg.norm(axis)
    if width < 1e-6:
        return 0.0
    u = axis / width
    v = np.array([-u[1], u[0]])                 # image-down direction
    return float(-((lid - 0.5 * (corner_a + corner_b)) @ v) / width)


def rvec_to_euler(rvec: np.ndarray) -> np.ndarray:
    """Rodrigues vector -> (pitch, yaw, roll) in degrees (x-y-z, OpenCV frame)."""
    R, _ = cv2.Rodrigues(rvec)
    sy = np.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        pitch = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(-R[2, 0], sy)
        roll = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock (won't happen for a face facing a webcam)
        pitch = np.arctan2(-R[1, 2], R[1, 1])
        yaw = np.arctan2(-R[2, 0], sy)
        roll = 0.0
    return np.degrees([pitch, yaw, roll])


# --------------------------------------------------------------------------- #
# Per-frame result
# --------------------------------------------------------------------------- #
@dataclass
class FaceFeatures:
    face_found: bool = False
    is_blinking: bool = False
    # True when eye features come from the current frame (face found, not blinking,
    # not in the post-blink settle window). main.py should only update gaze /
    # accept calibration clicks when this is True.
    eyes_valid: bool = False

    landmarks_px: Optional[np.ndarray] = None   # (478, 2) pixel coords
    rvec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tvec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    euler_deg: np.ndarray = field(default_factory=lambda: np.zeros(3))  # pitch, yaw, roll

    left_iris: np.ndarray = field(default_factory=lambda: np.zeros(2))   # normalized offset
    right_iris: np.ndarray = field(default_factory=lambda: np.zeros(2))
    left_lid: float = 0.0                                               # normalized lid height
    right_lid: float = 0.0
    ear_left: float = 0.0
    ear_right: float = 0.0
    ear: float = 0.0

    @property
    def head_distance_mm(self) -> float:
        """Approximate camera-to-nose distance (needed for angular error)."""
        return float(np.linalg.norm(self.tvec))

    def eye_features(self) -> np.ndarray:
        return np.array([*self.left_iris, self.left_lid, *self.right_iris, self.right_lid])

    def head_features(self) -> np.ndarray:
        return np.concatenate([self.rvec, self.tvec])

    def feature_vector(self) -> np.ndarray:
        """12-D input to the gaze mapper: [L eye(3), R eye(3), rvec(3), tvec(3)]."""
        return np.concatenate([self.eye_features(), self.head_features()]).astype(np.float64)


FEATURE_NAMES = [
    "L_iris_x", "L_iris_y", "L_lid", "R_iris_x", "R_iris_y", "R_lid",
    "rvec_x", "rvec_y", "rvec_z", "tvec_x", "tvec_y", "tvec_z",
]


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #
class FaceTracker:
    """Wraps MediaPipe Face Mesh + PnP + iris features + blink gating.

    Args:
        ear_threshold:   EAR below this => eye considered closed.
        blink_settle_frames: after the eyes reopen, keep eye features frozen this
                         many frames (lids/iris landmarks jitter while reopening).
        eye_ema_alpha:   EMA factor for eye features (None = raw; default raw so
                         training data has no lag. Smooth the final dot instead).
        head_ema_alpha:  EMA factor for head pose (PnP jitters; the head moves slowly).
        camera_matrix:   3x3 intrinsics. If None, approximated from frame size
                         (focal = frame width, principal point = center).
    """

    def __init__(
        self,
        ear_threshold: float = 0.20,
        blink_settle_frames: int = 3,
        eye_ema_alpha: Optional[float] = None,
        head_ema_alpha: Optional[float] = 0.5,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.ear_threshold = ear_threshold
        self.blink_settle_frames = blink_settle_frames
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs if dist_coeffs is not None else np.zeros((4, 1))

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,          # adds the 10 iris landmarks (468-477)
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self._eye_ema = EMAFilter(eye_ema_alpha) if eye_ema_alpha and eye_ema_alpha < 1 else None
        self._head_ema = EMAFilter(head_ema_alpha) if head_ema_alpha and head_ema_alpha < 1 else None

        self._prev_rvec: Optional[np.ndarray] = None
        self._prev_tvec: Optional[np.ndarray] = None
        self._last_eye = np.zeros(6)        # last trusted [L_x, L_y, L_lid, R_x, R_y, R_lid]
        self._have_last_eye = False
        self._frames_since_open = 10**6     # frames since eyes last reopened

    # ---------------------------------------------------------------- setup
    def _ensure_camera_matrix(self, w: int, h: int) -> None:
        if self.camera_matrix is None:
            f = float(w)
            self.camera_matrix = np.array(
                [[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64
            )

    # ---------------------------------------------------------------- head pose
    def _solve_head_pose(self, lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        img_pts = lm[PNP_IDX].astype(np.float64)
        if self._prev_rvec is not None:
            # Warm start from last frame: faster and avoids flipping between
            # the two mirror-ambiguous PnP solutions.
            ok, rvec, tvec = cv2.solvePnP(
                FACE_MODEL_3D, img_pts, self.camera_matrix, self.dist_coeffs,
                rvec=self._prev_rvec.copy(), tvec=self._prev_tvec.copy(),
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
            )
        else:
            ok, rvec, tvec = cv2.solvePnP(
                FACE_MODEL_3D, img_pts, self.camera_matrix, self.dist_coeffs,
                flags=cv2.SOLVEPNP_SQPNP,
            )
        if not ok or tvec[2, 0] <= 0:      # face must be in front of the camera
            self._prev_rvec = self._prev_tvec = None
            return np.zeros(3), np.zeros(3)
        self._prev_rvec, self._prev_tvec = rvec, tvec
        return rvec.ravel(), tvec.ravel()

    # ---------------------------------------------------------------- main API
    def process(self, frame_bgr: np.ndarray) -> FaceFeatures:
        h, w = frame_bgr.shape[:2]
        self._ensure_camera_matrix(w, h)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)

        out = FaceFeatures()
        if not result.multi_face_landmarks:
            self._prev_rvec = self._prev_tvec = None
            return out

        raw = result.multi_face_landmarks[0].landmark
        lm = np.array([(p.x * w, p.y * h) for p in raw], dtype=np.float64)
        out.face_found = True
        out.landmarks_px = lm

        # --- head pose -------------------------------------------------------
        rvec, tvec = self._solve_head_pose(lm)
        if self._head_ema is not None:
            head = self._head_ema.update(np.concatenate([rvec, tvec]))
            rvec, tvec = head[:3], head[3:]
        out.rvec, out.tvec = rvec, tvec
        out.euler_deg = rvec_to_euler(rvec)

        # --- blink detection (EAR) ------------------------------------------
        out.ear_right = eye_aspect_ratio(lm[R_EYE_EAR])
        out.ear_left = eye_aspect_ratio(lm[L_EYE_EAR])
        out.ear = 0.5 * (out.ear_left + out.ear_right)
        out.is_blinking = out.ear < self.ear_threshold

        if out.is_blinking:
            self._frames_since_open = 0
        else:
            self._frames_since_open += 1
        settling = self._frames_since_open <= self.blink_settle_frames

        # --- iris features ---------------------------------------------------
        if out.is_blinking or settling:
            # Freeze: reuse last trusted eye features; do NOT feed the EMA so a
            # half-closed-lid outlier never leaks into the smoothed state.
            eye = self._last_eye
            out.eyes_valid = False
        else:
            r = iris_offset(lm[R_IRIS_CENTER], lm[R_EYE_CORNERS[0]], lm[R_EYE_CORNERS[1]])
            l = iris_offset(lm[L_IRIS_CENTER], lm[L_EYE_CORNERS[0]], lm[L_EYE_CORNERS[1]])
            l_lid = lid_height(lm[L_UPPER_LID], lm[L_EYE_CORNERS[0]], lm[L_EYE_CORNERS[1]])
            r_lid = lid_height(lm[R_UPPER_LID], lm[R_EYE_CORNERS[0]], lm[R_EYE_CORNERS[1]])
            eye = np.array([*l, l_lid, *r, r_lid])
            if self._eye_ema is not None:
                eye = self._eye_ema.update(eye)
            self._last_eye = eye
            self._have_last_eye = True
            out.eyes_valid = True

        out.left_iris, out.right_iris = eye[0:2].copy(), eye[3:5].copy()
        out.left_lid, out.right_lid = float(eye[2]), float(eye[5])
        return out

    def reset_filters(self) -> None:
        for f in (self._eye_ema, self._head_ema):
            if f is not None:
                f.reset()
        self._prev_rvec = self._prev_tvec = None

    def close(self) -> None:
        self._mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------------------------------------------------------------- debug draw
    def draw_debug(self, frame: np.ndarray, f: FaceFeatures) -> np.ndarray:
        """Overlay landmarks, iris, head-pose axes and EAR on a copy of `frame`.
        Draws on the un-mirrored frame; flip the result afterwards for display."""
        img = frame.copy()
        if not f.face_found:
            cv2.putText(img, "NO FACE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return img

        lm = f.landmarks_px
        for i in R_EYE_EAR + L_EYE_EAR:
            cv2.circle(img, tuple(lm[i].astype(int)), 1, (0, 255, 0), -1)
        for i in PNP_IDX:
            cv2.circle(img, tuple(lm[i].astype(int)), 3, (255, 0, 255), -1)
        for c, ring in ((R_IRIS_CENTER, R_IRIS_RING), (L_IRIS_CENTER, L_IRIS_RING)):
            center = lm[c]
            radius = np.mean(np.linalg.norm(lm[ring] - center, axis=1))
            color = (0, 0, 255) if f.is_blinking else (0, 255, 255)
            cv2.circle(img, tuple(center.astype(int)), max(1, int(radius)), color, 1)
            cv2.circle(img, tuple(center.astype(int)), 1, color, -1)

        # Head-pose axes (50 mm) projected from the nose tip
        if np.any(f.tvec):
            axes = np.float64([[0, 0, 0], [50, 0, 0], [0, 50, 0], [0, 0, -50]])
            pts, _ = cv2.projectPoints(axes, f.rvec, f.tvec, self.camera_matrix, self.dist_coeffs)
            pts = pts.reshape(-1, 2).astype(int)
            o = tuple(pts[0])
            cv2.line(img, o, tuple(pts[1]), (0, 0, 255), 2)   # x red
            cv2.line(img, o, tuple(pts[2]), (0, 255, 0), 2)   # y green
            cv2.line(img, o, tuple(pts[3]), (255, 0, 0), 2)   # z blue (toward camera)
        return img


def draw_hud(img: np.ndarray, f: FaceFeatures) -> None:
    """Text readout (draw AFTER mirroring so the text isn't reversed)."""
    if not f.face_found:
        return
    p, y, r = f.euler_deg
    lines = [
        f"pitch {p:+6.1f}  yaw {y:+6.1f}  roll {r:+6.1f} deg",
        f"t = ({f.tvec[0]:+.0f}, {f.tvec[1]:+.0f}, {f.tvec[2]:.0f}) mm",
        f"EAR L {f.ear_left:.3f}  R {f.ear_right:.3f}  {'BLINK' if f.is_blinking else ''}",
        f"iris L ({f.left_iris[0]:+.3f},{f.left_iris[1]:+.3f})  "
        f"R ({f.right_iris[0]:+.3f},{f.right_iris[1]:+.3f})  "
        f"lid {0.5 * (f.left_lid + f.right_lid):+.3f}  "
        f"{'valid' if f.eyes_valid else 'FROZEN'}",
    ]
    for k, s in enumerate(lines):
        cv2.putText(img, s, (10, 25 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, s, (10, 25 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


# --------------------------------------------------------------------------- #
# Standalone test:  python face_tracker.py [camera_index]
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    import time

    cam_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {cam_idx}")

    t_prev, fps = time.time(), 0.0
    with FaceTracker() as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            feats = tracker.process(frame)
            vis = cv2.flip(tracker.draw_debug(frame, feats), 1)   # mirror for display
            draw_hud(vis, feats)

            t_now = time.time()
            fps = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            cv2.putText(vis, f"{fps:5.1f} FPS", (vis.shape[1] - 130, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("face_tracker debug (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()

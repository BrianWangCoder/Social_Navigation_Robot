"""
Real-time eye-contact detector for a webcam.

Decides whether the person in front of the camera is looking straight into it
by combining two cues from MediaPipe Face Landmarker (478 landmarks incl. iris):

  * head pose  - where the face is pointing (nose tip vs. face outline)
  * eye gaze   - where the iris sits between the eye corners

The two are converted to approximate angles and summed, so turning your head
away while keeping your eyes on the lens still counts as eye contact.

Usage:
    python eye_contact.py                 # default webcam
    python eye_contact.py --camera 1      # a different camera
    python eye_contact.py --yaw-threshold 8 --pitch-threshold 8

Keys in the video window:
    c        calibrate: look straight into the camera lens, then press c
    r        reset calibration
    q / Esc  quit

The detector is also usable from other code:

    detector = EyeContactDetector()
    result = detector.process(bgr_frame)
    if result.eye_contact: ...
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

HERE = Path(__file__).resolve().parent
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = HERE / "models" / "face_landmarker.task"
CALIBRATION_PATH = HERE / "eye_contact_calibration.json"

# Landmark indices in the 478-point MediaPipe face mesh.
EYES = (
    {"corners": (33, 133), "lids": (159, 145), "iris": 468},   # subject's right eye
    {"corners": (362, 263), "lids": (386, 374), "iris": 473},  # subject's left eye
)
NOSE_TIP = 1
FACE_SIDES = (234, 454)
FOREHEAD, CHIN = 10, 152

# Approximate "landmark offset ratio per sin(angle)" from typical face geometry.
# Eye: eyeball radius (~12 mm) / eye-corner width (~30 mm).
# Head yaw: nose depth in front of the face sides (~8.5 cm) / face width (~14 cm).
# Head pitch: nose depth in front of forehead-chin line (~3.3 cm) / face height (~18 cm).
EYE_GAIN = 0.38
HEAD_YAW_GAIN = 0.60
HEAD_PITCH_GAIN = 0.18

# Lid gap / eye width below this counts as a blink (eyes closed).
BLINK_THRESHOLD = 0.12
# Eyes closed for longer than this many frames means "no eye contact".
MAX_BLINK_FRAMES = 8


@dataclass
class Features:
    """Raw, unitless geometric measurements for one frame."""

    eye_h: float = 0.0   # + = irises toward image right
    eye_v: float = 0.0   # + = irises toward image bottom
    head_h: float = 0.0  # + = face turned toward image right
    head_v: float = 0.0  # + = face tilted down

    def __sub__(self, other: "Features") -> "Features":
        return Features(*(a - b for a, b in zip(asdict(self).values(), asdict(other).values())))


@dataclass
class Result:
    face_found: bool = False
    eye_contact: bool = False
    blinking: bool = False
    gaze_yaw: float = 0.0     # degrees, + = toward image right
    gaze_pitch: float = 0.0   # degrees, + = downward
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    eye_yaw: float = 0.0
    eye_pitch: float = 0.0
    calibrating: float | None = None  # progress 0..1 while calibrating
    points: dict[str, np.ndarray] = field(default_factory=dict)  # pixel coords for drawing


def _ratio_to_deg(ratio: float, gain: float) -> float:
    return math.degrees(math.asin(max(-1.0, min(1.0, ratio / gain))))


def _sorted_by_x(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (a, b) if a[0] <= b[0] else (b, a)


def _eye_measure(p: np.ndarray, eye: dict) -> tuple[float, float, float] | None:
    """Iris offset from the eye centre (in eye widths) plus eye openness."""
    a, b = _sorted_by_x(p[eye["corners"][0]], p[eye["corners"][1]])
    axis = b - a
    width = float(np.linalg.norm(axis))
    if width < 1e-6:
        return None
    u = axis / width
    n = np.array([-u[1], u[0]])  # perpendicular, pointing down in the image
    d = p[eye["iris"]] - (a + b) / 2
    openness = float(np.linalg.norm(p[eye["lids"][1]] - p[eye["lids"][0]])) / width
    return float(d @ u) / width, float(d @ n) / width, openness


def _head_measure(p: np.ndarray) -> tuple[float, float] | None:
    """Nose-tip offset from the face centre (in face widths / heights)."""
    left, right = _sorted_by_x(p[FACE_SIDES[0]], p[FACE_SIDES[1]])
    h_axis = right - left
    width = float(np.linalg.norm(h_axis))
    v_axis = p[CHIN] - p[FOREHEAD]
    height = float(np.linalg.norm(v_axis))
    if width < 1e-6 or height < 1e-6:
        return None
    nose = p[NOSE_TIP]
    head_h = float((nose - (left + right) / 2) @ (h_axis / width)) / width
    head_v = float((nose - (p[FOREHEAD] + p[CHIN]) / 2) @ (v_axis / height)) / height
    return head_h, head_v


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face landmark model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class EyeContactDetector:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        yaw_threshold: float = 10.0,
        pitch_threshold: float = 10.0,
        smoothing: float = 0.5,
        debounce_frames: int = 3,
        calibration_path: Path | None = CALIBRATION_PATH,
    ):
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self.smoothing = smoothing  # EMA weight of the newest frame (1 = no smoothing)
        self.debounce_frames = debounce_frames

        self.calibration_path = calibration_path
        self.calibration = Features()
        self.calibrated = False
        self._load_calibration()
        self._calib_samples: list[Features] | None = None
        self._calib_target = 0

        self._last_ts = -1
        self._smoothed: tuple[float, float] | None = None
        self._state = False
        self._pending = 0
        self._closed_frames = 0

    # ---------------------------------------------------------------- calibration
    def start_calibration(self, frames: int = 30) -> None:
        """Average the next `frames` open-eye frames as the 'looking at camera' pose."""
        self._calib_samples = []
        self._calib_target = frames

    def reset_calibration(self) -> None:
        self.calibration = Features()
        self.calibrated = False
        if self.calibration_path and self.calibration_path.exists():
            self.calibration_path.unlink()

    def _load_calibration(self) -> None:
        if self.calibration_path and self.calibration_path.exists():
            try:
                self.calibration = Features(**json.loads(self.calibration_path.read_text()))
                self.calibrated = True
            except (ValueError, TypeError):
                pass

    def _finish_calibration(self) -> None:
        samples = self._calib_samples or []
        self._calib_samples = None
        if not samples:
            return
        self.calibration = Features(
            *np.mean([list(asdict(s).values()) for s in samples], axis=0).tolist()
        )
        self.calibrated = True
        self._smoothed = None
        if self.calibration_path:
            self.calibration_path.write_text(json.dumps(asdict(self.calibration), indent=2))

    # ------------------------------------------------------------------ main step
    def process(self, frame_bgr: np.ndarray) -> Result:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
        self._last_ts = ts
        detection = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
        )

        result = Result(calibrating=self._calib_progress())
        if not detection.face_landmarks:
            self._reset_tracking()
            return result

        p = np.array([(lm.x * w, lm.y * h) for lm in detection.face_landmarks[0]])
        eyes = [_eye_measure(p, e) for e in EYES]
        head = _head_measure(p)
        if any(e is None for e in eyes) or head is None or len(p) < 478:
            self._reset_tracking()
            return result

        result.face_found = True
        result.points = {
            "irises": p[[e["iris"] for e in EYES]],
            "corners": p[[i for e in EYES for i in e["corners"]]],
            "nose": p[NOSE_TIP],
        }

        openness = float(np.mean([e[2] for e in eyes]))
        result.blinking = openness < BLINK_THRESHOLD
        if result.blinking:
            # Iris position is meaningless with closed eyes: hold the last decision
            # for a short blink, then give up.
            self._closed_frames += 1
            if self._closed_frames > MAX_BLINK_FRAMES:
                self._state = False
            result.eye_contact = self._state
            if self._smoothed:
                result.gaze_yaw, result.gaze_pitch = self._smoothed
            return result
        self._closed_frames = 0

        raw = Features(
            eye_h=float(np.mean([e[0] for e in eyes])),
            eye_v=float(np.mean([e[1] for e in eyes])),
            head_h=head[0],
            head_v=head[1],
        )
        if self._calib_samples is not None:
            self._calib_samples.append(raw)
            result.calibrating = self._calib_progress()
            if len(self._calib_samples) >= self._calib_target:
                self._finish_calibration()
                result.calibrating = None

        f = raw - self.calibration
        result.eye_yaw = _ratio_to_deg(f.eye_h, EYE_GAIN)
        result.eye_pitch = _ratio_to_deg(f.eye_v, EYE_GAIN)
        result.head_yaw = _ratio_to_deg(f.head_h, HEAD_YAW_GAIN)
        result.head_pitch = _ratio_to_deg(f.head_v, HEAD_PITCH_GAIN)

        # Gaze direction = head direction + eye-in-head direction.
        yaw = result.head_yaw + result.eye_yaw
        pitch = result.head_pitch + result.eye_pitch
        if self._smoothed is None:
            self._smoothed = (yaw, pitch)
        else:
            a = self.smoothing
            sy, sp = self._smoothed
            self._smoothed = (a * yaw + (1 - a) * sy, a * pitch + (1 - a) * sp)
        result.gaze_yaw, result.gaze_pitch = self._smoothed

        result.eye_contact = self._update_state(*self._smoothed)
        return result

    def _update_state(self, yaw: float, pitch: float) -> bool:
        # Elliptical acceptance region; slightly larger once in contact (hysteresis).
        dist = math.hypot(yaw / self.yaw_threshold, pitch / self.pitch_threshold)
        looking = dist <= (1.2 if self._state else 1.0)
        if looking != self._state:
            self._pending += 1
            if self._pending >= self.debounce_frames:
                self._state = looking
                self._pending = 0
        else:
            self._pending = 0
        return self._state

    def _reset_tracking(self) -> None:
        self._smoothed = None
        self._state = False
        self._pending = 0
        self._closed_frames = 0

    def _calib_progress(self) -> float | None:
        if self._calib_samples is None:
            return None
        return len(self._calib_samples) / max(1, self._calib_target)

    def close(self) -> None:
        self._landmarker.close()


# ---------------------------------------------------------------------- demo app
GREEN, RED, GRAY, WHITE, YELLOW = (60, 200, 60), (50, 50, 230), (140, 140, 140), (255, 255, 255), (0, 220, 255)


def _text(img, text, org, color=WHITE, scale=0.6, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(frame, result: Result, detector: EyeContactDetector, fps: float, mirror: bool):
    h, w = frame.shape[:2]
    if mirror:
        frame = cv2.flip(frame, 1)

    def pt(xy):
        x, y = xy
        return int(w - x if mirror else x), int(y)

    if result.face_found:
        for c in result.points["corners"]:
            cv2.circle(frame, pt(c), 2, YELLOW, -1, cv2.LINE_AA)
        for c in result.points["irises"]:
            cv2.circle(frame, pt(c), 4, (255, 255, 0), -1, cv2.LINE_AA)

    if not result.face_found:
        label, color = "NO FACE", GRAY
    elif result.eye_contact:
        label, color = "EYE CONTACT", GREEN
    else:
        label, color = "NO EYE CONTACT", RED
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 8)
    _text(frame, label, (20, 45), color, 1.1, 2)

    if result.face_found:
        # Report yaw in the displayed (possibly mirrored) direction.
        yaw = -result.gaze_yaw if mirror else result.gaze_yaw
        _text(frame, f"gaze  yaw {yaw:+5.1f}  pitch {result.gaze_pitch:+5.1f} deg", (20, 80))
        _text(frame, f"head  {result.head_yaw:+5.1f} / {result.head_pitch:+5.1f}   "
                     f"eyes {result.eye_yaw:+5.1f} / {result.eye_pitch:+5.1f}", (20, 105), GRAY, 0.5)
        if result.blinking:
            _text(frame, "blink", (20, 130), YELLOW, 0.5)

    if result.calibrating is not None:
        _text(frame, f"CALIBRATING... look into the lens ({result.calibrating:.0%})",
              (20, h - 50), YELLOW, 0.65, 2)
    elif not detector.calibrated:
        _text(frame, "Uncalibrated: look into the camera lens and press C", (20, h - 50), YELLOW, 0.55)
    _text(frame, f"c: calibrate   r: reset   q: quit      {fps:4.1f} fps", (20, h - 20), GRAY, 0.5)
    return frame


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect eye contact with the webcam.")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--yaw-threshold", type=float, default=10.0,
                        help="max left/right gaze angle in degrees that counts as eye contact")
    parser.add_argument("--pitch-threshold", type=float, default=10.0,
                        help="max up/down gaze angle in degrees that counts as eye contact")
    parser.add_argument("--no-mirror", action="store_true", help="don't mirror the preview")
    args = parser.parse_args()

    detector = EyeContactDetector(yaw_threshold=args.yaw_threshold, pitch_threshold=args.pitch_threshold)
    cap = open_camera(args.camera)
    window = "Eye contact"
    last_state = None
    fps, t_prev = 0.0, time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame grab failed.")
                break

            result = detector.process(frame)

            state = "no face" if not result.face_found else ("EYE CONTACT" if result.eye_contact else "no eye contact")
            if state != last_state:
                print(f"[{time.strftime('%H:%M:%S')}] {state}")
                last_state = state

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now

            cv2.imshow(window, draw_overlay(frame, result, detector, fps, not args.no_mirror))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                detector.start_calibration()
            elif key == ord("r"):
                detector.reset_calibration()
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()

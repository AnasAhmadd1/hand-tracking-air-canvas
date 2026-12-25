from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

APP_DIR = Path(__file__).parent
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = APP_DIR / "hand_landmarker.task"
OUTPUT_PATH = APP_DIR / "painting.png"
WINDOW_NAME = "Hand Tracker (MediaPipe Tasks)"

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
FINGER_TIPS = frozenset({4, 8, 12, 16, 20})
WRIST_IDX = 0
INDEX_PIP_IDX, INDEX_TIP_IDX = 6, 8
MIDDLE_PIP_IDX, MIDDLE_TIP_IDX = 10, 12

COLORS: Dict[str, Tuple[int, int, int]] = {
    "r": (0, 0, 255),
    "g": (0, 255, 0),
    "b": (255, 0, 0),
    "w": (255, 255, 255),
    "k": (0, 0, 0),
}
COLOR_NAMES: Dict[str, str] = {
    "r": "Red",
    "g": "Green",
    "b": "Blue",
    "w": "White",
    "k": "Eraser",
}

DEFAULT_COLOR_KEY = "g"
DEFAULT_THICKNESS = 4
MIN_THICKNESS = 1
MAX_THICKNESS = 40
FRAME_BLEND_ALPHA = 0.6
CANVAS_BLEND_ALPHA = 0.4


def download_model(model_path: Path = MODEL_PATH) -> Path:
    if model_path.exists():
        return model_path

    print(f"Downloading hand_landmarker.task to {model_path} ...")
    tmp_path = model_path.with_suffix(f"{model_path.suffix}.part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path)
        tmp_path.replace(model_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    print("Model download complete.")
    return model_path


def create_landmarker(model_path: Path) -> vision.HandLandmarker:
    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def swap_handedness_label(name: str) -> str:
    if name == "Left":
        return "Right"
    if name == "Right":
        return "Left"
    return name


def is_finger_up(landmarks, tip_idx: int, pip_idx: int) -> bool:
    return landmarks[tip_idx].y < landmarks[pip_idx].y


def render_whiteboard(
    canvas: np.ndarray,
    cursor_points: list[Tuple[int, int]],
    pen_color: Tuple[int, int, int],
    pen_thickness: int,
) -> np.ndarray:
    board = np.full_like(canvas, 255)
    canvas_mask = np.any(canvas != 0, axis=2)
    board[canvas_mask] = canvas[canvas_mask]
    for point in cursor_points:
        cv2.circle(board, point, pen_thickness + 2, pen_color, -1)
    return board


def draw_hand_landmarks(
    frame: np.ndarray,
    hand_landmarks,
    handedness,
    width: int,
    height: int,
) -> str:
    raw_label = handedness[0].category_name if handedness else "Hand"
    label = swap_handedness_label(raw_label)

    for idx, lm in enumerate(hand_landmarks):
        x, y = int(lm.x * width), int(lm.y * height)
        dot_color = (0, 0, 255) if idx in FINGER_TIPS else (0, 255, 0)
        cv2.circle(frame, (x, y), 4, dot_color, -1)

    for start, end in HAND_CONNECTIONS:
        x1, y1 = int(hand_landmarks[start].x * width), int(hand_landmarks[start].y * height)
        x2, y2 = int(hand_landmarks[end].x * width), int(hand_landmarks[end].y * height)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

    wrist = hand_landmarks[WRIST_IDX]
    cv2.putText(
        frame,
        label,
        (int(wrist.x * width) - 10, int(wrist.y * height) - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2,
    )
    return label


def draw_hud(
    frame: np.ndarray,
    fps: float,
    mode: str,
    brush_on: bool,
    color_key: str,
    thickness: int,
    whiteboard_mode: bool,
) -> None:
    height = frame.shape[0]
    cv2.putText(
        frame, f"FPS: {fps:5.1f}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
    )
    cv2.putText(
        frame, f"MODE: {mode.upper()}", (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
    )

    if mode == "paint":
        label_color = (220, 220, 220) if color_key == "k" else COLORS[color_key]
        cv2.putText(
            frame, f"Brush: {'ON' if brush_on else 'OFF'}", (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
        )
        cv2.putText(
            frame, f"Color: {COLOR_NAMES[color_key]}", (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2,
        )
        cv2.putText(
            frame, f"Thickness: {thickness}", (10, 150),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )
        if whiteboard_mode:
            cv2.putText(
                frame, "WHITEBOARD: ON", (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )
        cv2.putText(
            frame, "Index up = draw | Middle up = lift", (10, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1,
        )

    cv2.putText(
        frame,
        "m=mode p=brush r/g/b/v/k=color w=board (paint) c=clear +/-=size l=landmarks s=save q=quit",
        (10, height - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (180, 180, 180),
        1,
    )


def print_controls() -> None:
    print("Controls:")
    print("  m = toggle mode (DETECT / PAINT)")
    print("  p = toggle brush on/off (PAINT mode)")
    print("  r/g/b/v = color (v = white), k = eraser, c = clear, +/- = thickness")
    print("  w = toggle whiteboard (PAINT mode)")
    print("  l = toggle landmarks, s = save painting, q = quit")


def main() -> int:
    model_path = download_model()
    landmarker = create_landmarker(model_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        landmarker.close()
        print("Error: Could not open webcam (device 0).")
        return 1

    prev_ts_ms = 0
    fps = 0.0
    prev_time = time.time()

    canvas: np.ndarray | None = None
    prev_points: Dict[str, Tuple[int, int]] = {}
    pen_color_key = DEFAULT_COLOR_KEY
    pen_thickness = DEFAULT_THICKNESS
    show_landmarks = True
    mode = "detect"
    brush_on = True
    whiteboard_mode = False

    print_controls()
    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            if canvas is None or canvas.shape != frame.shape:
                canvas = np.zeros_like(frame)
                prev_points.clear()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            now = time.time()
            ts_ms = int(now * 1000)
            if ts_ms <= prev_ts_ms:
                ts_ms = prev_ts_ms + 1
            prev_ts_ms = ts_ms

            result = landmarker.detect_for_video(mp_image, ts_ms)
            pen_color = COLORS[pen_color_key]
            active_hands = set()
            cursor_points = []

            if result and result.hand_landmarks:
                for lms, handed in zip(result.hand_landmarks, result.handedness):
                    raw_label = handed[0].category_name if handed else "Hand"
                    label = swap_handedness_label(raw_label)

                    if show_landmarks and not whiteboard_mode:
                        draw_hand_landmarks(frame, lms, handed, width, height)

                    if mode == "paint" and brush_on:
                        index_up = is_finger_up(lms, INDEX_TIP_IDX, INDEX_PIP_IDX)
                        middle_up = is_finger_up(lms, MIDDLE_TIP_IDX, MIDDLE_PIP_IDX)
                        if index_up and not middle_up:
                            tip = lms[INDEX_TIP_IDX]
                            point = (int(tip.x * width), int(tip.y * height))
                            active_hands.add(label)

                            prev_point = prev_points.get(label)
                            if prev_point is not None:
                                cv2.line(canvas, prev_point, point, pen_color, pen_thickness)
                            prev_points[label] = point
                            cursor_points.append(point)
                            if not whiteboard_mode:
                                cv2.circle(frame, point, pen_thickness + 2, pen_color, -1)

            for label in list(prev_points):
                if label not in active_hands:
                    del prev_points[label]

            if mode == "paint" and whiteboard_mode:
                display_frame = render_whiteboard(
                    canvas, cursor_points, pen_color, pen_thickness
                )
            elif mode == "paint":
                display_frame = cv2.addWeighted(
                    frame, FRAME_BLEND_ALPHA, canvas, CANVAS_BLEND_ALPHA, 0
                )
            else:
                display_frame = frame

            dt = now - prev_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_time = now

            draw_hud(
                display_frame, fps, mode, brush_on, pen_color_key,
                pen_thickness, whiteboard_mode,
            )
            cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue

            if key == ord("q"):
                break
            elif key == ord("m"):
                mode = "paint" if mode == "detect" else "detect"
                whiteboard_mode = False
                prev_points.clear()
                print(f"Mode -> {mode.upper()}")
            elif key == ord("w") and mode == "paint":
                whiteboard_mode = not whiteboard_mode
                prev_points.clear()
                print(f"Whiteboard -> {'ON' if whiteboard_mode else 'OFF'}")
            elif key == ord("p"):
                brush_on = not brush_on
                prev_points.clear()
                print(f"Brush -> {'ON' if brush_on else 'OFF'}")
            elif key == ord("c"):
                canvas.fill(0)
                prev_points.clear()
                print("Canvas cleared.")
            elif key == ord("s"):
                if cv2.imwrite(str(OUTPUT_PATH), canvas):
                    print(f"Saved {OUTPUT_PATH.name}")
                else:
                    print(f"Error: Failed to save {OUTPUT_PATH.name}")
            elif key == ord("l"):
                show_landmarks = not show_landmarks
            elif key in (ord("+"), ord("=")):
                pen_thickness = min(MAX_THICKNESS, pen_thickness + 1)
            elif key == ord("-"):
                pen_thickness = max(MIN_THICKNESS, pen_thickness - 1)
            elif key == ord("v"):
                pen_color_key = "w"
            elif chr(key) in COLORS:
                pen_color_key = chr(key)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())

# Hand-Tracking Air Canvas

A real-time computer vision application that turns a standard webcam into a touchless drawing canvas using **OpenCV** and **MediaPipe Tasks (`HandLandmarker`)**. Track up to two hands simultaneously, switch between detection and paint modes, draw in the air using finger gestures, and export your artwork as a PNG.

## Features

- **Real-time dual-hand tracking** with 21 hand landmarks, skeleton overlay, and mirrored handedness labels (`Left` / `Right`) using MediaPipe's `VIDEO` running mode.
- **Per-hand stroke tracking** so raising both hands won't connect stray lines across the screen.
- **Gesture-based brush control** — raise your **index finger** to draw and raise your **middle finger** to lift the pen.
- **Toggleable modes** — switch cleanly between `DETECT` (tracking preview) and `PAINT` (live-video alpha-blended canvas), with an optional fullscreen whiteboard view.
- **Live HUD** displaying FPS, active mode, brush state, selected color, stroke thickness, and key hints.
- **Customizable brush & export** — 4 colors (Red, Green, Blue, White), eraser, adjustable stroke thickness (`1–40 px`), canvas clear, landmark toggle, and PNG export (`painting.png`).
- **Automatic model setup** — downloads `hand_landmarker.task` automatically on first launch if missing.
- **One-click Windows launcher** (`run.bat`) that handles virtual environment creation and dependency installation.

## Tech Stack

- **Python 3.10+**
- **OpenCV** (`opencv-python>=4.10.0`)
- **MediaPipe Tasks Vision** (`mediapipe>=0.10.14`)
- **NumPy** (`numpy>=1.26.0`)

## Project Structure

```text
hand-tracking-air-canvas/
├── hand.py            # Main application (tracking, gestures, canvas, HUD)
├── requirements.txt   # Python dependencies
├── run.bat            # Windows launcher (auto-creates venv & runs app)
├── .gitignore         # Excludes venv, caches, IDE files, model & output PNG
└── README.md          # Project documentation
```

## Getting Started

### Option 1: One-Click Launcher (Windows)

Double-click **`run.bat`** (or run `.\run.bat` in PowerShell). On the first run, it will create a `venv/`, install dependencies from `requirements.txt`, download `hand_landmarker.task`, and start the app.

### Option 2: Manual Setup (Windows / macOS / Linux)

1. Clone the repository:
   ```bash
   git clone https://github.com/AnasAhmadd1/hand-tracking-air-canvas.git
   cd hand-tracking-air-canvas
   ```
2. Create and activate a virtual environment:
   ```bash
   # Windows (PowerShell)
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the application:
   ```bash
   python hand.py
   ```

> **Note:** On first launch, `hand.py` automatically downloads MediaPipe's `hand_landmarker.task` (float16) model (~7.8 MB) into the project folder. An active internet connection is only needed the first time.

## Controls

### Gestures (`PAINT` mode with brush ON)

| Gesture | Action |
| --- | --- |
| Index finger up, middle finger down | Draw on the canvas |
| Middle finger up (or fist / hand removed) | Lift the pen |

### Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `m` | Toggle mode (`DETECT` / `PAINT`) |
| `p` | Toggle brush `ON` / `OFF` (in `PAINT` mode) |
| `r` / `g` / `b` / `v` | Select brush color (Red / Green / Blue / White) |
| `w` | Toggle whiteboard view (in `PAINT` mode; shows only the drawing fingertip) |
| `k` | Select Eraser |
| `+` or `=` / `-` | Increase / decrease stroke thickness (`1–40 px`) |
| `c` | Clear the canvas |
| `l` | Show / hide hand landmarks and skeleton |
| `s` | Save canvas as `painting.png` |
| `q` | Quit |

## How It Works

1. **Frame Capture & Mirroring:** Reads live frames from webcam `0` via OpenCV and flips them horizontally for natural mirror-style interaction.
2. **Hand Landmark Detection:** Converts each frame to RGB and runs MediaPipe's `HandLandmarker` (`RunningMode.VIDEO`) with monotonically increasing timestamps to detect up to 2 hands and their 21 normalized landmarks.
3. **Gesture Classification & Stroke Tracking:** Checks whether the index fingertip (`8`) and middle fingertip (`12`) sit above their PIP joints (`6` and `10`), tracking previous coordinates per handedness label so strokes stay smooth and separate across hands.
4. **Compositing & Display:** Blends the persistent NumPy drawing canvas over the live webcam feed (`cv2.addWeighted`) in `PAINT` mode, or shows it on a white fullscreen board with only the active index fingertip visible. The HUD is overlaid and `painting.png` is written on demand.

## Troubleshooting

- **`Could not open webcam (device 0)`:** Close any other app using your camera and verify camera permissions are enabled for your terminal/Python.
- **Model download fails:** Ensure you have internet access on the first run so `hand_landmarker.task` can be downloaded, or manually place it beside `hand.py`.
- **Jittery tracking:** Use good front lighting and keep your hand clearly visible against the background.

## Possible Future Improvements

- Pinch-to-draw or multi-finger gesture shortcuts for changing colors and clearing the canvas
- Stroke smoothing (moving average / spline interpolation) and undo/redo history
- On-screen clickable color palette toolbar and timestamped PNG exports

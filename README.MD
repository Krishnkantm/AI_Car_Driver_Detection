# Driver Drowsiness Detection System

<div align="center">

### Real-time AI-powered monitoring for safer driving

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://mediapipe.dev/)
[![Gradio](https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)

</div>

## Overview

**Astral** is a real-time driver monitoring application that uses facial landmark detection to identify signs of drowsiness and yawning. The app streams webcam video through MediaPipe, calculates eye and mouth aspect ratios with OpenCV, and raises an audible alert when a warning condition is detected.

> [!IMPORTANT]
> This project is an educational and portfolio demonstration. It is **not** a certified driver safety system and should never replace alert, attentive driving.

---

## Features

- Live webcam streaming in a responsive Gradio interface
- Real-time **Eye Aspect Ratio (EAR)** detection
- Real-time **Mouth Aspect Ratio (MAR)** detection
- Consecutive-frame filtering to reduce false alerts
- Automatic drowsiness, yawning, and missing-face status messages
- Browser audio alarm with a test-alarm control
- Detection metrics displayed directly over the video feed
- Responsive desktop and mobile layout
- Camera data processed locally on the running machine

---

## Detection Logic

| Condition | Threshold |
|---|---|
| Eye closure | EAR below `0.23` |
| Yawning | MAR above `0.45` |
| Drowsiness | 5 consecutive closed-eye frames |
| Yawning alert | 5 consecutive yawning frames |
| Face missing | No face landmarks detected |

The application averages the EAR values from both eyes. A drowsiness or yawning status persists for the configured consecutive-frame limit before being cleared.

---

## Application Preview

The interface contains:

1. **Live Webcam** - the original camera stream
2. **Detection Output** - landmarks metrics and alert overlays
3. **Detection Status** - normal or warning state
4. **Alert Sound** - the playable alarm output

---

## Installation

### Prerequisites

- Python 3.10 or newer
- A working webcam
- A modern browser with webcam permissions enabled
- An internet connection during package installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd astral
```

### 2. Create and activate a virtual environment

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Run the Application

```bash
python app.py
```

Open the URL displayed in the terminal, normally:

```text
http://127.0.0.1:7860
```

To use a different port:

```bash
PORT=7861 python app.py
```

On Windows PowerShell:

```powershell
$env:PORT=7861
python app.py
```

---

## Usage

1. Click **Test Alarm Sound** and confirm that audio is audible.
2. Allow the browser to access your webcam.
3. Start the webcam from the **Live Webcam** panel.
4. Keep your face centered and clearly visible in good lighting.
5. Monitor the status panel for normal or warning messages.
6. Stop the webcam when you finish testing.

---

## Project Structure

```text
astral/
├── app.py          # Detection logic and Gradio interface
├── alarm.wav       # Browser alert sound
├── requirements.txt
└── README.MD
```

---

## How It Works

```mermaid
flowchart LR
    A[Webcam Frame] --> B[MediaPipe Face Mesh]
    B --> C[Eye Landmarks]
    B --> D[Mouth Landmarks]
    C --> E[Calculate EAR]
    D --> F[Calculate MAR]
    E --> G[Frame Counters]
    F --> G
    G --> H{Warning Threshold?}
    H -->|Yes| I[Drowsiness or Yawning Alert]
    H -->|No| J[Normal Status]
    I --> K[Display Overlay and Alarm]
```

### Technologies

- **Python** - application and detection logic
- **Gradio** - responsive browser interface
- **MediaPipe** - facial landmark detection
- **OpenCV** - image processing and overlays
- **NumPy** - numerical calculations

---

## Troubleshooting

### Camera is not available

- Allow camera permission in the browser.
- Close applications that are already using the webcam.
- Confirm that the webcam works in another application.
- Use `127.0.0.1` or `localhost`; some browsers restrict camera access on remote HTTP pages.

### Alarm sound does not play

- Verify that `alarm.wav` exists in the project root.
- Click **Test Alarm Sound** first.
- Keep the browser tab active and check browser audio permissions.
- Confirm that your system volume is not muted.

### Face is not detected

- Improve room lighting.
- Move closer to the camera.
- Keep the face unobstructed and centered.
- Disable multiple-camera or virtual-camera conflicts.

### Package installation fails

- Upgrade Python and `pip`.
- Recreate the virtual environment and reinstall dependencies.
- On Apple Silicon or unsupported Python versions, use a compatible Python runtime before installing MediaPipe.

---

## Privacy

The application accesses a live webcam and processes frames locally while the app is running. It does not include a database, remote API, or user-authentication system, and it does not save webcam frames by default.

---

## License

No license has currently been added to this repository. Add a license file if you plan to distribute or share the project publicly.

---

<div align="center">

**Built with Python, OpenCV, MediaPipe, NumPy, and Gradio**

</div>
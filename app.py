
import os
import cv2
import gradio as gr
import mediapipe as mp
import numpy as np


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

EYE_THRESHOLD = 0.23
YAWN_THRESHOLD = 0.45

CLOSED_FRAME_LIMIT = 3
YAWN_FRAME_LIMIT = 3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALARM_FILE = os.path.join(BASE_DIR, "alarm.wav")

if not os.path.isfile(ALARM_FILE):
    raise FileNotFoundError(
        f"alarm.wav not found. Place it in: {BASE_DIR}"
    )


# -------------------------------------------------
# MEDIAPIPE FACE MESH
# -------------------------------------------------

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------

def euclidean(p1, p2):
    return float(
        np.linalg.norm(
            np.array(p1, dtype=np.float32)
            - np.array(p2, dtype=np.float32)
        )
    )


def get_point(landmark, width, height):
    return (
        int(landmark.x * width),
        int(landmark.y * height)
    )


def safe_ratio(numerator, denominator):
    if denominator <= 1e-6:
        return 0.0

    return numerator / denominator


def initial_state():
    return {
        "closed_frames": 0,
        "yawn_frames": 0,
        "alarm_on": False
    }


# -------------------------------------------------
# MAIN DETECTION FUNCTION
# -------------------------------------------------

def detect_frame(frame, state):

    if frame is None:
        return None, "Waiting for camera...", None, state

    if state is None:
        state = initial_state()

    state = dict(state)

    rgb_frame = np.asarray(
        frame,
        dtype=np.uint8
    ).copy()

    height, width, _ = rgb_frame.shape

    results = face_mesh.process(rgb_frame)

    alert_message = None
    ear = None
    mar = None

    # ---------------------------------------------
    # FACE DETECTED
    # ---------------------------------------------

    if results.multi_face_landmarks:

        face = results.multi_face_landmarks[0].landmark

        # LEFT EYE LANDMARKS
        l1 = get_point(face[33], width, height)
        l2 = get_point(face[160], width, height)
        l3 = get_point(face[158], width, height)
        l4 = get_point(face[133], width, height)
        l5 = get_point(face[153], width, height)
        l6 = get_point(face[144], width, height)

        # RIGHT EYE LANDMARKS
        r1 = get_point(face[362], width, height)
        r2 = get_point(face[385], width, height)
        r3 = get_point(face[387], width, height)
        r4 = get_point(face[263], width, height)
        r5 = get_point(face[373], width, height)
        r6 = get_point(face[380], width, height)

        # EYE ASPECT RATIO
        left_ear = safe_ratio(
            euclidean(l2, l6) + euclidean(l3, l5),
            2 * euclidean(l1, l4)
        )

        right_ear = safe_ratio(
            euclidean(r2, r6) + euclidean(r3, r5),
            2 * euclidean(r1, r4)
        )

        ear = (left_ear + right_ear) / 2

        # MOUTH LANDMARKS
        m1 = get_point(face[13], width, height)
        m2 = get_point(face[14], width, height)
        m3 = get_point(face[78], width, height)
        m4 = get_point(face[308], width, height)

        # MOUTH ASPECT RATIO
        mar = safe_ratio(
            euclidean(m1, m2),
            euclidean(m3, m4)
        )

        # DISPLAY EAR
        cv2.putText(
            rgb_frame,
            f"EAR: {ear:.3f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # DISPLAY MAR
        cv2.putText(
            rgb_frame,
            f"MAR: {mar:.3f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # EYE CLOSURE COUNT
        if ear < EYE_THRESHOLD:
            state["closed_frames"] += 1
        else:
            state["closed_frames"] = 0

        # YAWN COUNT
        if mar > YAWN_THRESHOLD:
            state["yawn_frames"] += 1
        else:
            state["yawn_frames"] = 0

        # DROWSINESS ALERT
        if state["closed_frames"] >= CLOSED_FRAME_LIMIT:
            alert_message = "DROWSINESS ALERT!"

        # YAWNING ALERT
        elif state["yawn_frames"] >= YAWN_FRAME_LIMIT:
            alert_message = "YAWNING ALERT!"

    # ---------------------------------------------
    # FACE NOT DETECTED
    # ---------------------------------------------

    else:

        state["closed_frames"] = 0
        state["yawn_frames"] = 0

        alert_message = "FACE NOT DETECTED!"

    # ---------------------------------------------
    # DISPLAY STATUS
    # ---------------------------------------------

    if alert_message:

        cv2.putText(
            rgb_frame,
            alert_message,
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        status = "WARNING: " + alert_message

    else:

        status = "NORMAL: Driver looks alert"

    if ear is not None and mar is not None:

        status += (
            f" | EAR: {ear:.3f}"
            f" | Closed Frames: {state['closed_frames']}"
            f" | MAR: {mar:.3f}"
            f" | Yawn Frames: {state['yawn_frames']}"
        )

    # ---------------------------------------------
    # ALARM CONTROL
    # ---------------------------------------------

    current_alarm = alert_message is not None
    previous_alarm = state.get("alarm_on", False)

    if current_alarm and not previous_alarm:

        # Start alarm when warning begins
        audio_output = ALARM_FILE

    elif not current_alarm and previous_alarm:

        # Stop alarm when driver becomes normal
        audio_output = None

    else:

        # Do not restart the audio on every frame
        audio_output = gr.skip()

    state["alarm_on"] = current_alarm

    return rgb_frame, status, audio_output, state


# -------------------------------------------------
# RESPONSIVE CSS
# -------------------------------------------------

custom_css = """

.gradio-container {
    width: 100% !important;
    max-width: 1150px !important;
    margin: auto !important;
    padding: 16px !important;
    box-sizing: border-box !important;
}

.main-title {
    text-align: center;
}

.camera-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    gap: 16px !important;
    width: 100% !important;
}

.camera-row > * {
    flex: 1 1 400px !important;
    min-width: 0 !important;
    width: 100% !important;
}

.camera-row img,
.camera-row video,
.camera-row canvas {
    max-width: 100% !important;
    object-fit: contain !important;
}

.camera-row .image-container,
.camera-row .wrap {
    max-width: 100% !important;
}

button {
    min-height: 44px !important;
}

textarea,
input {
    font-size: 15px !important;
}

@media screen and (max-width: 700px) {

    .gradio-container {
        padding: 10px !important;
    }

    .camera-row {
        flex-direction: column !important;
        gap: 12px !important;
    }

    .camera-row > * {
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 0 !important;
    }

    .camera-row img,
    .camera-row video,
    .camera-row canvas {
        width: 100% !important;
        max-height: 300px !important;
        object-fit: contain !important;
    }

    .main-title h1 {
        font-size: 25px !important;
    }

    .main-title h3 {
        font-size: 16px !important;
    }

    button {
        width: 100% !important;
    }
}

@media screen and (max-width: 380px) {

    .gradio-container {
        padding: 7px !important;
    }

    .main-title h1 {
        font-size: 21px !important;
    }
}

"""


# -------------------------------------------------
# JAVASCRIPT: KEEP ALARM PLAYING IN A LOOP
# -------------------------------------------------

alarm_loop_js = """
() => {

    function enableAlarmLoop() {

        const container = document.querySelector("#alarm-output");

        if (!container) return;

        const audioPlayers = container.querySelectorAll("audio");

        audioPlayers.forEach(audio => {

            // Repeat alarm until the audio output is cleared
            audio.loop = true;
            audio.setAttribute("loop", "");

        });
    }

    // Detect when Gradio creates or updates audio player
    const observer = new MutationObserver(() => {
        enableAlarmLoop();
    });

    observer.observe(document.body, {
        childList: true,
        subtree: true
    });

    // Also enable loop when playback starts
    document.addEventListener("play", event => {

        const audio = event.target;

        if (
            audio instanceof HTMLAudioElement &&
            audio.closest("#alarm-output")
        ) {
            audio.loop = true;
            audio.setAttribute("loop", "");
        }

    }, true);

    enableAlarmLoop();

    return [];
}
"""


# -------------------------------------------------
# GRADIO WEB APPLICATION
# -------------------------------------------------

with gr.Blocks(
    title="Driver Drowsiness Detection"
) as demo:

    gr.Markdown(
        """
        # 🚗 Driver Drowsiness Detection

        ### Real-Time AI-Based Driver Monitoring System

        Detects eye closure, yawning and missing face using
        **Python, OpenCV and MediaPipe**.
        """,
        elem_classes=["main-title"]
    )

    gr.Markdown(
        """
        **Instructions:**

        1. First click Test Alarm Sound.
        2. Allow camera permission.
        3. Start the webcam.
        4. Keep your face visible and browser tab active.
        """
    )

    # CAMERA AND OUTPUT
    with gr.Row(elem_classes=["camera-row"]):

        camera = gr.Image(
            sources=["webcam"],
            type="numpy",
            streaming=True,
            label="Live Webcam",
            height=320
        )

        output_image = gr.Image(
            type="numpy",
            label="Detection Output",
            height=320
        )

    # DETECTION STATUS
    status_box = gr.Textbox(
        label="Detection Status",
        value="Waiting for camera...",
        interactive=False,
        elem_id="detection-status"
    )

    # MAIN ALARM AUDIO
    alarm_audio = gr.Audio(
        label="Driver Alert Sound",
        autoplay=True,
        interactive=False,
        elem_id="alarm-output"
    )

    # SEPARATE TEST AUDIO
    test_audio = gr.Audio(
        label="Test Sound",
        autoplay=True,
        interactive=False
    )

    # TEST ALARM BUTTON
    test_alarm = gr.Button(
        "🔊 Test Alarm Sound",
        variant="primary"
    )

    test_alarm.click(
        fn=lambda: ALARM_FILE,
        inputs=None,
        outputs=test_audio
    )

    # STATE
    state = gr.State(initial_state())

    # CAMERA STREAMING
    camera.stream(
        fn=detect_frame,
        inputs=[camera, state],
        outputs=[
            output_image,
            status_box,
            alarm_audio,
            state
        ],
        stream_every=0.2,
        concurrency_limit=1
    )

    # PROJECT INFORMATION
    gr.Markdown(
        """
        ---

        ### Detection Thresholds

        - Eye Aspect Ratio (EAR): 0.23
        - Mouth Aspect Ratio (MAR): 0.45
        - Drowsiness: 3 consecutive closed-eye frames
        - Yawning: 3 consecutive yawning frames

        ---

        ### Technologies Used

        Python | OpenCV | MediaPipe | NumPy | Gradio

        **Disclaimer:** This is an educational and portfolio
        demonstration. It is not a certified driver safety
        system. Do not rely on it while driving.
        """
    )

    # ENABLE AUDIO LOOP
    demo.load(
        fn=None,
        js=alarm_loop_js
    )


# -------------------------------------------------
# START SERVER
# -------------------------------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 7860))

    demo.queue()

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        theme=gr.themes.Soft(),
        css=custom_css
    )

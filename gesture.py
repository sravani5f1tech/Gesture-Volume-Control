import cv2
import numpy as np
import mediapipe as mp
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# -------------------- PYCAW SETUP --------------------
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(
    IAudioEndpointVolume._iid_, CLSCTX_ALL, None
)
volume = cast(interface, POINTER(IAudioEndpointVolume))

min_vol, max_vol = 0.0, 1.0

# -------------------- MEDIAPIPE SETUP --------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# -------------------- OPENCV SETUP --------------------
cap = cv2.VideoCapture(0)

prev_vol = 0.0

# Graph data
vol_history = []
max_points = 50

# -------------------- MAIN LOOP --------------------
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    lmList = []

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, handLms, mp_hands.HAND_CONNECTIONS
            )

            for id, lm in enumerate(handLms.landmark):
                h, w, _ = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])

        if lmList:
            # Thumb tip & Index finger tip
            x1, y1 = lmList[4][1], lmList[4][2]
            x2, y2 = lmList[8][1], lmList[8][2]

            cv2.circle(frame, (x1, y1), 10, (255, 0, 0), -1)
            cv2.circle(frame, (x2, y2), 10, (255, 0, 0), -1)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 3)

            # Distance between fingers
            distance = np.hypot(x2 - x1, y2 - y1)

            # Map distance → volume
            vol = np.interp(distance, [30, 200], [min_vol, max_vol])

            # Smooth volume
            alpha = 0.15
            smooth_vol = prev_vol + (vol - prev_vol) * alpha
            prev_vol = smooth_vol

            # Set system volume
            volume.SetMasterVolumeLevelScalar(smooth_vol, None)

            # Save volume for graph
            vol_history.append(smooth_vol)
            if len(vol_history) > max_points:
                vol_history.pop(0)

            # -------------------- MUTE GESTURE --------------------
            finger_tips = [8, 12, 16, 20]
            folded = 0

            for tip in finger_tips:
                if lmList[tip][2] > lmList[tip - 2][2]:
                    folded += 1

            if folded == 4:
                volume.SetMute(1, None)
                cv2.putText(frame, "MUTED", (200, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 0, 255), 3)
            else:
                volume.SetMute(0, None)
                

    # -------------------- VOLUME BAR --------------------
    vol_bar = int(np.interp(prev_vol, [0.0, 1.0], [400, 150]))

    cv2.rectangle(frame, (50, 150), (85, 400), (0, 255, 0), 2)
    cv2.rectangle(frame, (50, vol_bar), (85, 400), (0, 255, 0), -1)

    vol_percent = int(prev_vol * 100)
    cv2.putText(frame, f'{vol_percent} %',
                (40, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2)

    # -------------------- VOLUME GRAPH --------------------
    h, w, _ = frame.shape
    graph_width = 300
    graph_height = 150
    graph_x = w - graph_width - 20
    graph_y = h - 20

    cv2.rectangle(frame,
                  (graph_x, graph_y - graph_height),
                  (graph_x + graph_width, graph_y),
                  (50, 50, 50), -1)

    cv2.rectangle(frame,
                  (graph_x, graph_y - graph_height),
                  (graph_x + graph_width, graph_y),
                  (0, 255, 0), 2)

    if len(vol_history) > 1:
        for i in range(1, len(vol_history)):
            x1 = graph_x + int((i - 1) * graph_width / max_points)
            y1 = graph_y - int(vol_history[i - 1] * graph_height)

            x2 = graph_x + int(i * graph_width / max_points)
            y2 = graph_y - int(vol_history[i] * graph_height)

            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(frame, "Volume Graph",
                (graph_x, graph_y - graph_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2)

    # -------------------- DISPLAY --------------------
    cv2.imshow("Gesture Volume Control", frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

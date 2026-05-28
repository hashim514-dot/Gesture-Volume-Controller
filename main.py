import cv2
import mediapipe as mp
import math
import numpy as np

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL

from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# =========================
# CAMERA
# =========================

cap = cv2.VideoCapture(0)

# =========================
# MEDIAPIPE
# =========================

mpHands = mp.solutions.hands

hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mpDraw = mp.solutions.drawing_utils

# =========================
# AUDIO
# =========================

devices = AudioUtilities.GetSpeakers()

interface = devices.Activate(
    IAudioEndpointVolume._iid_,
    CLSCTX_ALL,
    None
)

volume = cast(interface, POINTER(IAudioEndpointVolume))

volMin, volMax = volume.GetVolumeRange()[:2]

# =========================
# LOOP
# =========================

while True:

    success, img = cap.read()

    if not success:
        print("Camera not working")
        break

    img = cv2.flip(img, 1)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            h, w, c = img.shape

            thumb_x = 0
            thumb_y = 0

            index_x = 0
            index_y = 0

            for id, lm in enumerate(handLms.landmark):

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                if id == 4:
                    thumb_x, thumb_y = cx, cy

                if id == 8:
                    index_x, index_y = cx, cy

            # Draw points
            cv2.circle(img, (thumb_x, thumb_y), 12, (255, 0, 0), cv2.FILLED)

            cv2.circle(img, (index_x, index_y), 12, (255, 0, 0), cv2.FILLED)

            # Draw line
            cv2.line(
                img,
                (thumb_x, thumb_y),
                (index_x, index_y),
                (0, 255, 0),
                3
            )

            # Distance
            length = math.hypot(
                index_x - thumb_x,
                index_y - thumb_y
            )

            # Volume mapping
            vol = np.interp(
                length,
                [20, 200],
                [volMin, volMax]
            )

            volume.SetMasterVolumeLevel(vol, None)

            # Percentage
            volPercent = np.interp(
                length,
                [20, 200],
                [0, 100]
            )

            # Volume bar
            bar = np.interp(
                length,
                [20, 200],
                [400, 150]
            )

            cv2.rectangle(
                img,
                (50, 150),
                (85, 400),
                (0, 255, 0),
                3
            )

            cv2.rectangle(
                img,
                (50, int(bar)),
                (85, 400),
                (0, 255, 0),
                cv2.FILLED
            )

            # Percentage text
            cv2.putText(
                img,
                f'{int(volPercent)} %',
                (40, 450),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                3
            )

            # Hand landmarks
            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

    cv2.imshow("Gesture Volume Controller", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
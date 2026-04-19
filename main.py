import cv2
import mediapipe as mp
import time
from collections import deque

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.85,
    min_tracking_confidence=0.85
)

tip_ids = [4, 8, 12, 16, 20]

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

p_time = 0
gesture_history = deque(maxlen=7)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    lm_list = []
    fingers = []
    gesture = "No Hand"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0,255,255), thickness=2, circle_radius=3),
                mp_draw.DrawingSpec(color=(255,255,255), thickness=2)
            )

            for idx, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((idx, cx, cy))

        if len(lm_list) != 0:

            if abs(lm_list[4][1] - lm_list[2][1]) > 35:
                if lm_list[4][1] > lm_list[3][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)
            else:
                fingers.append(0)

            for i in range(1, 5):
                tip_y = lm_list[tip_ids[i]][2]
                pip_y = lm_list[tip_ids[i]-2][2]
                mid_y = lm_list[tip_ids[i]-1][2]

                if tip_y < pip_y and tip_y < mid_y:
                    fingers.append(1)
                else:
                    fingers.append(0)

            total = fingers.count(1)

            if total == 0:
                gesture = "FIST"
            elif total == 1:
                if fingers[0] == 1:
                    gesture = "THUMBS UP"
                else:
                    gesture = "ONE"
            elif total == 2:
                if fingers[1] == 1 and fingers[2] == 1:
                    gesture = "VICTORY"
                else:
                    gesture = "TWO"
            elif total == 3:
                gesture = "THREE"
            elif total == 4:
                gesture = "FOUR"
            elif total == 5:
                gesture = "OPEN HAND"

    gesture_history.append(gesture)
    final_gesture = max(set(gesture_history), key=gesture_history.count)

    c_time = time.time()
    fps = int(1 / (c_time - p_time)) if c_time != p_time else 0
    p_time = c_time

    overlay = frame.copy()

    cv2.rectangle(overlay, (0,0), (w,80), (15,15,15), -1)
    cv2.rectangle(overlay, (20,110), (360,330), (20,20,20), -1)
    cv2.rectangle(overlay, (w-220,110), (w-20,260), (20,20,20), -1)
    cv2.rectangle(overlay, (0,h-45), (w,h), (15,15,15), -1)

    alpha = 0.75
    frame = cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)

    cv2.putText(frame, "ULTIMATE HAND GESTURE AI",
                (25,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (0,255,255), 3)

    cv2.putText(frame, "Detected Gesture",
                (40,150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255,255,255), 2)

    cv2.putText(frame, final_gesture,
                (40,210),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (0,255,0), 3)

    cv2.putText(frame, f"Fingers: {fingers.count(1)}",
                (40,280),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255,255,0), 2)

    cv2.putText(frame, "PERFORMANCE",
                (w-205,150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255,255,255), 2)

    cv2.putText(frame, f"FPS : {fps}",
                (w-180,210),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0), 3)

    cv2.putText(frame, "ESC = Exit",
                (25,h-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255,255,255), 1)

    cv2.imshow("Ultimate Hand Gesture Recognition AI", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
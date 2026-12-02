import cv2
import mediapipe as mp
import math
import numpy as np
import screen_brightness_control as sbc
import time


cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

smoothBrightness = 0
bar = 400
pTime = 0
color = (255, 255, 255)
while True:
    success, img = cap.read()

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            for id, lm in enumerate(handLms.landmark):

                h, w, c = img.shape

                cx, cy = int(lm.x * w), int(lm.y * h)

                if id == 4:
                    thumbX, thumbY = cx, cy

                    cv2.circle(img, (cx, cy), 15,
                               (255, 0, 255), cv2.FILLED)

                if id == 8:
                    indexX, indexY = cx, cy

                    cv2.circle(img, (cx, cy), 15,
                               (0, 255, 0), cv2.FILLED)

                    cv2.line(img,
                             (thumbX, thumbY),
                             (indexX, indexY),
                             color, 3)
                    length = math.hypot(indexX - thumbX,
                                        indexY - thumbY)

                    brightness = np.interp(length, [20, 170], [0, 100])

                    if brightness < 33:
                        color = (0, 0, 255)

                    elif brightness < 66:
                        color = (0, 255, 255)

                    else:
                        color = (0, 255, 0)
                    smoothBrightness = (
                            0.2 * brightness +
                            0.8 * smoothBrightness
                    )


                    sbc.set_brightness(int(smoothBrightness))

                    bar = np.interp(smoothBrightness,
                                    [0, 100],
                                    [400, 150])
                    print(int(smoothBrightness))

            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

    cv2.putText(img,
                f'Brightness: {int(smoothBrightness)}%',
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3)

    cv2.rectangle(img,
                  (50, 150),
                  (85, 400),
                  color,
                  3)

    cv2.rectangle(img,
                  (50, int(bar)),
                  (85, 400),
                  color,
                  cv2.FILLED)

    cTime = time.time()

    fps = 1 / (cTime - pTime)

    pTime = cTime

    cv2.putText(img,
                f'FPS: {int(fps)}',
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                3)


    cv2.imshow("Hand Tracking", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

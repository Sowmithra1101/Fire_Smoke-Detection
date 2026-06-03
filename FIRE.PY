# FIRE / SMOKE DETECTION USING AI CAMERA
# Python + OpenCV

# Install:
# pip install opencv-python numpy

import cv2
import numpy as np

# Start Camera
cap = cv2.VideoCapture(0)

print("Fire/Smoke Detection Started...")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize Frame
    frame = cv2.resize(frame, (640, 480))

    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ---------------- FIRE DETECTION ----------------
    # Fire usually contains red/orange/yellow colors

    lower_fire = np.array([0, 120, 150])
    upper_fire = np.array([35, 255, 255])

    fire_mask = cv2.inRange(hsv, lower_fire, upper_fire)

    # Remove Noise
    kernel = np.ones((5,5), np.uint8)
    fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)

    # Find Fire Contours
    contours, _ = cv2.findContours(
        fire_mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    fire_detected = False

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area > 2000:

            fire_detected = True

            x, y, w, h = cv2.boundingRect(cnt)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,0,255), 3)

            cv2.putText(
                frame,
                "FIRE DETECTED!",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                2
            )

    # ---------------- SMOKE DETECTION ----------------
    # Smoke usually appears gray/white

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (21,21), 0)

    _, smoke_mask = cv2.threshold(
        blur,
        180,
        255,
        cv2.THRESH_BINARY
    )

    smoke_contours, _ = cv2.findContours(
        smoke_mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in smoke_contours:

        area = cv2.contourArea(cnt)

        if area > 5000:

            x, y, w, h = cv2.boundingRect(cnt)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255,255,255), 2)

            cv2.putText(
                frame,
                "SMOKE DETECTED!",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,255),
                2
            )

    # Show Output
    cv2.imshow("Fire and Smoke Detection", frame)

    cv2.imshow("Fire Mask", fire_mask)

    # Press Q to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release Camera
cap.release()
cv2.destroyAllWindows()
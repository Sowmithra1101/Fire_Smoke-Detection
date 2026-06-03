import cv2
import numpy as np
import time

cap = cv2.VideoCapture(0)

# ✅ FIX: Camera ready ஆகணும்னு wait பண்ணு
time.sleep(1)

# ✅ FIX: Camera open ஆச்சான்னு check பண்ணு
if not cap.isOpened():
    print("Camera not found! Check connection.")
    exit()

# ✅ FIX: try-except போட்டு safe-ஆ set பண்ணு
try:
    cap.set(cv2.CAP_PROP_BRIGHTNESS, 150)
    cap.set(cv2.CAP_PROP_CONTRAST, 50)
except:
    print("Camera property set failed - continuing anyway")

print("Mobile Detection Started")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame read failed!")
        break

    frame = cv2.resize(frame, (640, 480))
    frame_bright = cv2.convertScaleAbs(frame, alpha=1.8, beta=40)
    gray = cv2.cvtColor(frame_bright, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 15, 80)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    mobile_found = False

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 5000:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = h / float(w)

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0

            if (
                1.3 < aspect_ratio < 3.0
                and len(approx) >= 4
                and solidity > 0.65
                and w > 60 and h > 100
            ):
                mobile_found = True
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(
                    frame, "MOBILE DETECTED",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

    if not mobile_found:
        cv2.putText(
            frame, "NO MOBILE", (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
        )

    cv2.imshow("Edges (Debug)", edges)
    cv2.imshow("Mobile Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
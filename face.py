import cv2
from deepface import DeepFace
import time

# ==============================
# Emotion colors & emoji
# ==============================
EMOTION_STYLE = {
    "happy":     {"color": (0, 255, 100),   "emoji": "HAPPY :)"},
    "sad":       {"color": (255, 100, 50),   "emoji": "SAD :("},
    "angry":     {"color": (0, 0, 255),      "emoji": "ANGRY >:("},
    "surprise":  {"color": (0, 200, 255),    "emoji": "SURPRISED :O"},
    "fear":      {"color": (128, 0, 128),    "emoji": "FEAR :/"},
    "disgust":   {"color": (0, 140, 0),      "emoji": "DISGUST :/"},
    "neutral":   {"color": (180, 180, 180),  "emoji": "NEUTRAL :|"},
}

# ==============================
# Camera start
# ==============================
cap = cv2.VideoCapture(0)
time.sleep(1)

if not cap.isOpened():
    print("Camera not found!")
    exit()

print("Emotion Detector Started! Press Q to quit.")

# Analyse every 5 frames (performance)
frame_count = 0
last_emotion = "neutral"
last_color   = (180, 180, 180)
last_emoji   = "NEUTRAL :|"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    frame_count += 1

    # ==============================
    # Analyse every 5th frame
    # ==============================
    if frame_count % 5 == 0:
        try:
            result = DeepFace.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=False,  # No crash if no face
                silent=True
            )

            # Get dominant emotion
            emotion = result[0]["dominant_emotion"]
            style   = EMOTION_STYLE.get(emotion, EMOTION_STYLE["neutral"])

            last_emotion = emotion
            last_color   = style["color"]
            last_emoji   = style["emoji"]

            # Face box coordinates
            region = result[0]["region"]
            fx, fy = region["x"], region["y"]
            fw, fh = region["w"], region["h"]

            # Draw face box
            cv2.rectangle(
                frame,
                (fx, fy),
                (fx + fw, fy + fh),
                last_color, 2
            )

            # Emotion label above box
            cv2.rectangle(
                frame,
                (fx, fy - 36),
                (fx + fw, fy),
                last_color, -1
            )
            cv2.putText(
                frame,
                last_emoji,
                (fx + 5, fy - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 2
            )

            # Emotion scores bar chart
            scores = result[0]["emotion"]
            bar_x = 10
            bar_y = 80
            for emo, score in sorted(scores.items(),
                                     key=lambda x: x[1],
                                     reverse=True):
                bar_len = int(score * 1.5)
                emo_color = EMOTION_STYLE.get(
                    emo, EMOTION_STYLE["neutral"]
                )["color"]

                # Bar background
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + 150, bar_y + 18),
                    (50, 50, 50), -1
                )
                # Bar fill
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + bar_len, bar_y + 18),
                    emo_color, -1
                )
                # Label
                cv2.putText(
                    frame,
                    f"{emo[:7]}: {score:.0f}%",
                    (bar_x + 155, bar_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (220, 220, 220), 1
                )
                bar_y += 24

        except Exception as e:
            pass  # No face detected — skip silently

    # ==============================
    # Top status bar
    # ==============================
    cv2.rectangle(frame, (0, 0), (640, 50), (30, 30, 30), -1)
    cv2.putText(
        frame,
        f"Emotion: {last_emoji}",
        (15, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0, last_color, 2
    )

    # Bottom hint
    cv2.putText(
        frame, "Press Q to quit",
        (450, 470),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (150, 150, 150), 1
    )

    cv2.imshow("Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Emotion Detector Stopped.")
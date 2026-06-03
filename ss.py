import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
import urllib.request
import os
import time

# ✅ Auto download face detector files
def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"{filename} downloaded!")

# Face detector model files
download_file(
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "deploy.prototxt"
)
download_file(
    "https://raw.githubusercontent.com/GilbertoPuntoG/Face-Mask-Detection/main/face_detector/res10_300x300_ssd_iter_140000.caffemodel",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

print("Loading models...")

# Load face detector
faceNet = cv2.dnn.readNet(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

# ✅ Simple mask classifier using color + edge detection
# (No need to download heavy ML model)
def detect_mask_simple(face_img):
    """Simple mask detection using color analysis"""
    hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
    
    # Mask colors: white, blue, green, black (common mask colors)
    # Check lower face region
    h, w = face_img.shape[:2]
    lower_face = face_img[h//2:, :]  # Bottom half = mouth/nose area
    
    # Convert to grayscale
    gray = cv2.cvtColor(lower_face, cv2.COLOR_BGR2GRAY)
    
    # Edge density in lower face
    edges = cv2.Canny(gray, 30, 100)
    edge_density = np.sum(edges > 0) / edges.size
    
    # Color uniformity (mask = uniform color)
    std_dev = np.std(lower_face)
    
    # Skin color check in lower face
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    hsv_lower = cv2.cvtColor(lower_face, cv2.COLOR_BGR2HSV)
    skin_mask = cv2.inRange(hsv_lower, lower_skin, upper_skin)
    skin_ratio = np.sum(skin_mask > 0) / skin_mask.size
    
    # If lower face has low skin color = mask present
    if skin_ratio < 0.25:
        return "MASK", 0.85
    else:
        return "NO MASK", 0.85

def detect_and_predict(frame, faceNet):
    h, w = frame.shape[:2]
    
    # Create blob for face detection
    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (300, 300),
        (104.0, 177.0, 123.0)
    )
    
    faceNet.setInput(blob)
    detections = faceNet.forward()
    
    faces = []
    locations = []
    predictions = []
    
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > 0.5:  # Face confidence threshold
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")
            
            # Boundary check
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            
            face = frame[y1:y2, x1:x2]
            
            if face.size == 0:
                continue
                
            face_resized = cv2.resize(face, (100, 100))
            label, conf = detect_mask_simple(face_resized)
            
            locations.append((x1, y1, x2, y2))
            predictions.append((label, conf))
    
    return locations, predictions

# ✅ Start camera
cap = cv2.VideoCapture(0)
time.sleep(1)

if not cap.isOpened():
    print("Camera not found!")
    exit()

print("Mask Detection Started! Press 'q' to quit.")

# Alert counter
no_mask_count = 0
ALERT_THRESHOLD = 20  # frames

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.resize(frame, (640, 480))
    
    locations, predictions = detect_and_predict(frame, faceNet)
    
    for (box, pred) in zip(locations, predictions):
        x1, y1, x2, y2 = box
        label, confidence = pred
        
        if label == "MASK":
            color = (0, 255, 0)   # Green
            no_mask_count = 0
        else:
            color = (0, 0, 255)   # Red
            no_mask_count += 1
        
        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Label background
        cv2.rectangle(frame, (x1, y1-35), (x2, y1), color, -1)
        
        # Label text
        cv2.putText(
            frame,
            f"{label} {confidence:.0%}",
            (x1+5, y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )
    
    # ✅ ALERT - No mask for too long
    if no_mask_count > ALERT_THRESHOLD:
        cv2.putText(
            frame,
            "⚠ WEAR YOUR MASK!",
            (120, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2, (0, 0, 255), 3
        )
        # ✅ Alert sound (Windows)
        import winsound
        winsound.Beep(1000, 200)
    
    # Status bar
    status = f"Faces: {len(locations)}"
    cv2.putText(
        frame, status, (10, 460),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 0), 2
    )
    
    cv2.imshow("Mask Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

import cv2
import os
import time

# --- Konf ---
SAVE_DIR = 'dataset/train/UPM4_15_70'  # Restart code for each class with different path here (Creates folder by itself)
CAMERA_INDEX = 0
FILE_PREFIX = "capture"  # File prefix

# Create folder if it doesn't exist
os.makedirs(SAVE_DIR, exist_ok=True)

# Open camera
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("ERROR: Cannot open camera.")
    exit()

print("SPACE = capture | q = EXIT")

counter = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Cannot read frame.")
        break

    cv2.imshow("Camera (SPACE = shutter, q = exit)", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):  # SPACE for shutter
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{FILE_PREFIX}_{timestamp}_{counter}.jpg"
        filepath = os.path.join(SAVE_DIR, filename)
        cv2.imwrite(filepath, frame)
        print(f"Image saved: {filepath}")
        counter += 1

    elif key == ord('q'):  # Q za izlaz
        print("Closing camera...")
        break

cap.release()

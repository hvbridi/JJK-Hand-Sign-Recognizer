import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os


sign_name = "gojo"
save_path = "jjk_landmarks.csv"
target_frames = 300


count = 0
latest_result = None

def process_result(result, img, timestamp):
    global latest_result
    latest_result = result

def extract_landmarks(result):
    landmarks = [0.0] * 126
    if result and result.hand_landmarks:
        for i, hand in enumerate(result.hand_landmarks):
            if i > 1:
                break
            for j, lm in enumerate(hand):
                landmarks[i*63 + j*3]     = lm.x
                landmarks[i*63 + j*3 + 1] = lm.y
                landmarks[i*63 + j*3 + 2] = lm.z
    return landmarks


if not os.path.exists(save_path):
    with open(save_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['sign'] + [f'v{i}' for i in range(126)]
        writer.writerow(header)


base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.LIVE_STREAM,
    result_callback=process_result
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
timestamp = 0

print(f"Collecting '{sign_name}' — press SPACE to save, Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    timestamp += 1
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )
    detector.detect_async(mp_image, timestamp)


    if latest_result and latest_result.hand_landmarks:
        for hand in latest_result.hand_landmarks:
            for lm in hand:
                x = int(lm.x * frame.shape[1])
                y = int(lm.y * frame.shape[0])
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


    cv2.putText(frame, f"{sign_name}: {count}/{target_frames}",
               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Hand Landmark Collector", frame)

    key = cv2.waitKey(1)

    if key == ord(' '):
        if latest_result and latest_result.hand_landmarks:
            lms = extract_landmarks(latest_result)
            with open(save_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([sign_name] + lms)
            count += 1
            print(f"saved {count}/{target_frames}")
        else:
            print("no hand detected")

    elif key == ord('q') or count >= target_frames:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Done. Collected {count} frames for '{sign_name}'")
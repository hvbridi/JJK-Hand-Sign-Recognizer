import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(
    model_asset_path='hand_landmarker.task'
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.LIVE_STREAM,
    result_callback=lambda result, img, timestamp: process_result(result)
)

latest_result = None

def process_result(result):
    global latest_result
    latest_result = result

detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)
timestamp = 0

while True:
    ret, frame = cap.read()
    timestamp += 1
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )
    detector.detect_async(mp_image, timestamp)
    
    if latest_result and latest_result.hand_landmarks:
        for hand in latest_result.hand_landmarks:
            for landmark in hand:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
            print(hand[0].x, hand[0].y)
    
    cv2.imshow('MediaPipe Test', frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
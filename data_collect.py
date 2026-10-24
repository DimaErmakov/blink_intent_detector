import time
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Initialize MediaPipe Face Landmarker (New Tasks API)
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options, output_face_blendshapes=True, num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)


def calculate_ear(eye_landmarks, landmarks, image_width, image_height):
    pts = np.array(
        [
            [
                int(landmarks[pt].x * image_width),
                int(landmarks[pt].y * image_height),
            ]
            for pt in eye_landmarks
        ]
    )
    # Vertical distances
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    # Horizontal distance
    h = np.linalg.norm(pts[0] - pts[3])
    ear = (v1 + v2) / (2.0 * h)
    return ear


# Capture video from commercial webcam
cap = cv2.VideoCapture(0)
participant_id = "P001"
toi = "Task_01"

left_series, right_series = [], []
blinks = []
blink_active = False
blink_start_time = 0
blink_count = 0

print("==================================================")
print(" Recording eye openness & blink detection started.")
print(" Press 'q' on the video window or terminal to stop.")
print("==================================================")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Error: Failed to grab frame from camera.")
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert frame to MediaPipe Image format required by the new API
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    current_time = time.time()
    avg_ear = 0.0

    if detection_result.face_landmarks:
        # New API returns normalized landmarks directly as a list for the first face
        landmarks = detection_result.face_landmarks[0]

        # Landmark indices for left and right eyes using MediaPipe Face Mesh
        left_ear = calculate_ear([33, 159, 158, 133, 153, 145], landmarks, w, h)
        right_ear = calculate_ear([363, 386, 387, 263, 373, 374], landmarks, w, h)

        left_series.append(left_ear)
        right_series.append(right_ear)

        # Threshold-based blink detection (typical EAR threshold ~0.20)
        avg_ear = (left_ear + right_ear) / 2.0
        if avg_ear < 0.20 and not blink_active:
            blink_active = True
            blink_start_time = current_time
        elif avg_ear >= 0.20 and blink_active:
            blink_active = False
            blink_end_time = current_time
            duration = blink_end_time - blink_start_time
            blink_count += 1

            blink_data = {
                "Participant": participant_id,
                "TOI": toi,
                "blink_start": blink_start_time,
                "blink_end": blink_end_time,
                "blink_duration": duration,
                "blink_type": "spontaneous",
                "eye_openness_left_series": list(left_series),
                "eye_openness_right_series": list(right_series),
            }
            blinks.append(blink_data)
            print(
                f"[BLINK #{blink_count}] Duration: {duration:.3f}s | EAR: {avg_ear:.3f}"
            )

        # Draw visual indicators on the video frame
        # Draw eyes status text
        cv2.putText(
            frame,
            f"EAR: {avg_ear:.2f}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Blinks: {blink_count}",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 165, 0),
            2,
        )

        if blink_active:
            cv2.putText(
                frame,
                "BLINK DETECTED",
                (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
    else:
        cv2.putText(
            frame,
            "No Face Detected",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

    # Show the live camera feed
    cv2.imshow("Eye Openness & Blink Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Stop command received ('q' pressed). Saving data...")
        break

cap.release()
cv2.destroyAllWindows()

# Export data to CSV
df = pd.DataFrame(blinks)
df.to_csv("datasets/blink_data.csv", index=False)
print("==================================================")
print(f" Finished! Total blinks recorded: {len(blinks)}")
print(" Data successfully exported to 'blink_data.csv'.")
print("==================================================")

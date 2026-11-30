from pathlib import Path
import time

import cv2
import keras
import mediapipe as mp
import numpy as np
import pandas as pd
from keras import Model
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "best_model.keras"
FACE_LANDMARKER_PATH = ROOT_DIR / "face_landmarker.task"
OUTPUT_PATH = ROOT_DIR / "datasets" / "custom_blink_data.csv"
SEQUENCE_LENGTH = 128
CLASS_NAMES = ("Involuntary Blink", "Voluntary Blink")
EAR_THRESHOLD = 0.20


def load_model() -> Model:
    model = keras.models.load_model(MODEL_PATH)
    if not isinstance(model, Model):
        raise TypeError(f"Loaded artifact is not a Keras model: {MODEL_PATH}")
    if model.input_shape[1:] != (SEQUENCE_LENGTH, 2):
        raise ValueError(
            f"Expected model input shape (None, {SEQUENCE_LENGTH}, 2), "
            f"got {model.input_shape}"
        )
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} model classes, got {model.output_shape[-1]}"
        )
    return model


def calculate_eye_metrics(eye_landmarks, landmarks, image_width, image_height):
    points = np.array(
        [
            [
                landmarks[index].x * image_width,
                landmarks[index].y * image_height,
            ]
            for index in eye_landmarks
        ],
        dtype=np.float32,
    )
    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])
    eye_opening = (vertical_1 + vertical_2) / 2.0
    ear = eye_opening / horizontal if horizontal else 0.0
    return eye_opening, ear


def prepare_model_input(left_values, right_values):
    if len(left_values) != len(right_values) or not left_values:
        raise ValueError(
            "Both eye series must contain the same nonzero number of samples"
        )

    positions = np.arange(len(left_values))
    sample_positions = np.linspace(0, len(left_values) - 1, SEQUENCE_LENGTH)
    left = np.interp(sample_positions, positions, left_values)
    right = np.interp(sample_positions, positions, right_values)
    return np.stack((left, right), axis=-1).astype(np.float32)[np.newaxis, ...]


def main():
    model = load_model()
    if not FACE_LANDMARKER_PATH.is_file():
        raise FileNotFoundError(
            f"Face Landmarker model not found: {FACE_LANDMARKER_PATH}"
        )

    base_options = python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH))
    options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        detector.close()
        raise RuntimeError("Could not open camera 0")

    participant_id = "P001"
    toi = "Task_01"
    left_series = []
    right_series = []
    blinks = []
    blink_active = False
    blink_start_time = 0.0
    blink_count = 0
    latest_prediction = None
    latest_confidence = None

    print("Live blink classification started. Press 'q' in the video window to stop.")

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Error: Failed to grab frame from camera.")
                break

            height, width, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)
            current_time = time.time()

            if detection_result.face_landmarks:
                landmarks = detection_result.face_landmarks[0]
                left_opening, left_ear = calculate_eye_metrics(
                    [33, 159, 158, 133, 153, 145], landmarks, width, height
                )
                right_opening, right_ear = calculate_eye_metrics(
                    [363, 386, 387, 263, 373, 374], landmarks, width, height
                )
                left_series.append(left_opening)
                right_series.append(right_opening)

                average_ear = (left_ear + right_ear) / 2.0
                if average_ear < EAR_THRESHOLD and not blink_active:
                    blink_active = True
                    blink_start_time = current_time
                elif average_ear >= EAR_THRESHOLD and blink_active:
                    blink_active = False
                    duration = current_time - blink_start_time
                    blink_count += 1

                    model_input = prepare_model_input(left_series, right_series)
                    scores = np.asarray(model(model_input, training=False))[0]
                    formatted_scores = "".join(
                        f"{name}: {score * 100:5.1f}%\n"
                        for name, score in zip(CLASS_NAMES, scores)
                    )
                    print(formatted_scores)
                    predicted_index = int(np.argmax(scores))
                    latest_prediction = CLASS_NAMES[predicted_index]
                    latest_confidence = float(scores[predicted_index])

                    blinks.append(
                        {
                            "Participant": participant_id,
                            "TOI": toi,
                            "blink_start": blink_start_time,
                            "blink_end": current_time,
                            "blink_duration": duration,
                            "blink_type": latest_prediction,
                            "blink_confidence": latest_confidence,
                            "eye_openness_left_series": list(left_series),
                            "eye_openness_right_series": list(right_series),
                        }
                    )
                    print(
                        f"[BLINK #{blink_count}] {latest_prediction} "
                        f"({latest_confidence:.1%} confidence), "
                        f"duration {duration:.3f}s"
                    )

                cv2.putText(
                    frame,
                    f"EAR: {average_ear:.3f} | Blinks: {blink_count}",
                    (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                if blink_active:
                    cv2.putText(
                        frame,
                        "BLINK DETECTED",
                        (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
            else:
                cv2.putText(
                    frame,
                    "No Face Detected",
                    (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            prediction_text = (
                f"Model: {latest_prediction} ({latest_confidence:.1%})"
                if latest_prediction is not None and latest_confidence is not None
                else "Model: waiting for first blink"
            )
            cv2.putText(
                frame,
                prediction_text,
                (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 165, 0),
                2,
            )
            cv2.imshow("Live Blink Classifier", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(blinks).to_csv(OUTPUT_PATH, index=False)
    print(f"Finished. Classified {len(blinks)} blinks; results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

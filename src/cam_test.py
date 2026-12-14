# cam_test.py

import cv2
import numpy as np
from tensorflow.keras.models import load_model
import json
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_class_mapping(json_path):
    """Loads the index-to-class mapping from a JSON file."""
    with open(json_path, 'r') as f:
        class_mapping = json.load(f)
    return {int(k): int(v) for k, v in class_mapping.items()}


def preprocess_image(thresh, bbox, img_width=28, img_height=28):
    """Extracts, inverts, resizes and normalizes a single ROI for prediction."""
    x, y, w, h = bbox
    margin = 10
    y_start = max(y - margin, 0)
    y_end = min(y + h + margin, thresh.shape[0])
    x_start = max(x - margin, 0)
    x_end = min(x + w + margin, thresh.shape[1])
    roi = thresh[y_start:y_end, x_start:x_end]
    if roi.size == 0:
        return None
    roi = cv2.bitwise_not(roi)
    try:
        resized = cv2.resize(roi, (img_width, img_height))
    except Exception as e:
        print(f"Error resizing ROI: {e}")
        return None
    normalized = resized.astype('float32') / 255.0
    reshaped = np.expand_dims(normalized, axis=-1)
    reshaped = np.expand_dims(reshaped, axis=0)
    return reshaped


class NumberClassifier:
    def __init__(self, model_path, class_mapping_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        if not os.path.exists(class_mapping_path):
            raise FileNotFoundError(f"Class mapping not found at {class_mapping_path}")

        self.model = load_model(str(model_path))
        self.class_mapping = load_class_mapping(class_mapping_path)
        print("Model and class mapping loaded successfully.")

    def predict_number(self, prepared_img):
        prediction = self.model.predict(prepared_img, verbose=0)
        class_idx = np.argmax(prediction, axis=1)[0]
        number = self.class_mapping.get(class_idx, None)
        confidence = np.max(prediction, axis=1)[0]
        return number, confidence


def nothing(x):
    pass


def create_trackbars_roi():
    """Creates the trackbars to adjust the Global ROI parameters."""
    cv2.namedWindow("Global ROI Settings")

    # Global ROI parameters
    cv2.createTrackbar("GLOBAL_X", "Global ROI Settings", 260, 640, nothing)
    cv2.createTrackbar("GLOBAL_Y", "Global ROI Settings", 150, 480, nothing)
    cv2.createTrackbar("GLOBAL_W", "Global ROI Settings", 150, 640, nothing)
    cv2.createTrackbar("GLOBAL_H", "Global ROI Settings", 150, 480, nothing)


def create_trackbars_detection():
    """Creates the trackbars to adjust the Detection parameters."""
    cv2.namedWindow("Detection Settings")

    # Detection parameters
    cv2.createTrackbar("MIN_WIDTH", "Detection Settings", 5, 200, nothing)
    cv2.createTrackbar("MAX_WIDTH", "Detection Settings", 150, 500, nothing)
    cv2.createTrackbar("MIN_HEIGHT", "Detection Settings", 50, 200, nothing)
    cv2.createTrackbar("MAX_HEIGHT", "Detection Settings", 150, 500, nothing)
    cv2.createTrackbar("MIN_AREA", "Detection Settings", 200, 10000, nothing)
    cv2.createTrackbar("MAX_AREA", "Detection Settings", 4000, 20000, nothing)


def get_trackbar_values():
    """Gets the current trackbar values."""
    # ROI Global
    GLOBAL_X = cv2.getTrackbarPos("GLOBAL_X", "Global ROI Settings")
    GLOBAL_Y = cv2.getTrackbarPos("GLOBAL_Y", "Global ROI Settings")
    GLOBAL_W = cv2.getTrackbarPos("GLOBAL_W", "Global ROI Settings")
    GLOBAL_H = cv2.getTrackbarPos("GLOBAL_H", "Global ROI Settings")

    # Detection parameters
    MIN_WIDTH = cv2.getTrackbarPos("MIN_WIDTH", "Detection Settings")
    MAX_WIDTH = cv2.getTrackbarPos("MAX_WIDTH", "Detection Settings")
    MIN_HEIGHT = cv2.getTrackbarPos("MIN_HEIGHT", "Detection Settings")
    MAX_HEIGHT = cv2.getTrackbarPos("MAX_HEIGHT", "Detection Settings")
    MIN_AREA = cv2.getTrackbarPos("MIN_AREA", "Detection Settings")
    MAX_AREA = cv2.getTrackbarPos("MAX_AREA", "Detection Settings")

    # Sanity checks to avoid errors
    if MAX_WIDTH < MIN_WIDTH:
        MAX_WIDTH = MIN_WIDTH + 1
    if MAX_HEIGHT < MIN_HEIGHT:
        MAX_HEIGHT = MIN_HEIGHT + 1
    if MAX_AREA < MIN_AREA:
        MAX_AREA = MIN_AREA + 1

    roi_params = (GLOBAL_X, GLOBAL_Y, GLOBAL_W, GLOBAL_H)
    detection_params = (MIN_WIDTH, MAX_WIDTH, MIN_HEIGHT, MAX_HEIGHT, MIN_AREA, MAX_AREA)

    return roi_params, detection_params


def main():
    # Paths to the model and class mapping
    MODEL_PATH = ROOT_DIR / 'model' / 'cnn_best.keras'
    CLASS_MAPPING_PATH = ROOT_DIR / 'model' / 'classes.json'

    # Initialize the classifier
    try:
        classifier = NumberClassifier(model_path=MODEL_PATH, class_mapping_path=CLASS_MAPPING_PATH)
    except FileNotFoundError as e:
        print(e)
        return

    # Start video capture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open the webcam.")
        return

    # Camera settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Create trackbars to adjust parameters
    create_trackbars_roi()
    create_trackbars_detection()

    last_printed = None  # Print only when the detection changes
    print("Starting video capture. Press 'q' to quit.")
    print(
        "Adjust the sliders in the 'Global ROI Settings' and 'Detection Settings' windows to change the parameters.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read a frame from the webcam.")
            break

        # Get current slider values
        roi_params, detection_params = get_trackbar_values()
        GLOBAL_X, GLOBAL_Y, GLOBAL_W, GLOBAL_H = roi_params
        MIN_WIDTH, MAX_WIDTH, MIN_HEIGHT, MAX_HEIGHT, MIN_AREA, MAX_AREA = detection_params

        # Define the Global ROI
        frame_height, frame_width = frame.shape[:2]
        GLOBAL_X = min(GLOBAL_X, frame_width - 1)
        GLOBAL_Y = min(GLOBAL_Y, frame_height - 1)
        GLOBAL_W = min(GLOBAL_W, frame_width - GLOBAL_X)
        GLOBAL_H = min(GLOBAL_H, frame_height - GLOBAL_Y)

        roi_global = frame[GLOBAL_Y:GLOBAL_Y + GLOBAL_H, GLOBAL_X:GLOBAL_X + GLOBAL_W]

        # Draw the Global ROI on the raw frame
        annotated_frame = frame.copy()
        cv2.rectangle(annotated_frame, (GLOBAL_X, GLOBAL_Y), (GLOBAL_X + GLOBAL_W, GLOBAL_Y + GLOBAL_H), (255, 0, 0), 2)

        # Preprocess the Global ROI
        gray = cv2.cvtColor(roi_global, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Find contours
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rois = [cv2.boundingRect(cnt) for cnt in contours if (
                MIN_WIDTH < cv2.boundingRect(cnt)[2] < MAX_WIDTH and
                MIN_HEIGHT < cv2.boundingRect(cnt)[3] < MAX_HEIGHT and
                cv2.contourArea(cnt) > MIN_AREA and
                cv2.contourArea(cnt) < MAX_AREA)]
        rois = sorted(rois, key=lambda item: item[0])

        # List to store detected digits
        detected_numbers = []

        for bbox in rois:
            prepared_img = preprocess_image(thresh, bbox)
            if prepared_img is not None:
                number, confidence = classifier.predict_number(prepared_img)
                if number is not None and 0 <= number <= 9:
                    detected_numbers.append((number, confidence))
                    # Draw rectangle and detected digit on the Global ROI
                    x, y, w, h = bbox
                    cv2.rectangle(roi_global, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(roi_global, f"{number} ({confidence * 100:.1f}%)",
                                (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 0, 255),
                                2)

        # Print detected digits live to the terminal (only when they change)
        current = tuple(n for n, _ in detected_numbers)
        if current != last_printed:
            if detected_numbers:
                digits = ", ".join(f"{n} ({c * 100:.1f}%)" for n, c in detected_numbers)
                print(f"[LIVE] Digit detected: {digits}", flush=True)
            else:
                print("[LIVE] No digit detected", flush=True)
            last_printed = current

        # Show the predicted digit on the main window
        if detected_numbers:
            # If there are several digits you can decide how to handle them. Here we show the first one.
            predicted_number, pred_confidence = detected_numbers[0]
            cv2.putText(annotated_frame, f"Prediction: {predicted_number} ({pred_confidence * 100:.1f}%)",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)
        else:
            cv2.putText(annotated_frame, "Prediction: N/A",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2)

        # Show the processed Global ROI
        cv2.imshow("ROI Global", roi_global)

        # Show the annotated frame with predictions
        cv2.imshow("Digit Classification", annotated_frame)

        # Optional: show the thresholded image for debugging
        # cv2.imshow("Threshold", thresh)

        # Quit with the 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

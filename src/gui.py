# gui.py

import serial
import time
import tkinter as tk
from tkinter import ttk, messagebox
import threading
from classifier import NumberClassifier, get_number_from_frame, MODEL_PATH, CLASS_MAPPING_PATH
import cv2
from PIL import Image, ImageTk
import numpy as np

# Make sure `servo.py` and `classifier.py` are in the same directory or on the PYTHONPATH
from servo import ServoController, ServoGUI

class VideoStream:
    """Class that handles video capture and updates in the GUI."""
    def __init__(self, label_raw, label_processed, roi_params, detection_params, classifier):
        self.label_raw = label_raw
        self.label_processed = label_processed
        self.roi_params = roi_params
        self.detection_params = detection_params
        self.classifier = classifier
        self.last_printed = None  # Print only when the detection changes
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Cannot open webcam")
            messagebox.showerror("Error", "Cannot access the webcam.")
        # Camera settings
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # Start updating frames
        self.update_frame()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # Show raw frame
            raw_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_pil = Image.fromarray(raw_image)
            raw_tk = ImageTk.PhotoImage(image=raw_pil)
            self.label_raw.config(image=raw_tk)
            self.label_raw.image = raw_tk

            # Process frame
            processed = self.process_frame(frame)
            if processed is not None:
                processed_pil = Image.fromarray(processed)
                processed_tk = ImageTk.PhotoImage(image=processed_pil)
                self.label_processed.config(image=processed_tk)
                self.label_processed.image = processed_tk
        self.label_raw.after(15, self.update_frame)  # Update every 15 ms (~66 fps)

    def process_frame(self, frame):
        GLOBAL_X, GLOBAL_Y, GLOBAL_W, GLOBAL_H = self.roi_params
        MIN_WIDTH, MAX_WIDTH, MIN_HEIGHT, MAX_HEIGHT, MIN_AREA, MAX_AREA = self.detection_params

        # Check ROI bounds
        frame_height, frame_width = frame.shape[:2]
        GLOBAL_X = min(GLOBAL_X, frame_width - 1)
        GLOBAL_Y = min(GLOBAL_Y, frame_height - 1)
        GLOBAL_W = min(GLOBAL_W, frame_width - GLOBAL_X)
        GLOBAL_H = min(GLOBAL_H, frame_height - GLOBAL_Y)

        # Define the Global ROI
        roi_global = frame[GLOBAL_Y:GLOBAL_Y + GLOBAL_H, GLOBAL_X:GLOBAL_X + GLOBAL_W]

        # Draw the Global ROI on the raw frame
        cv2.rectangle(frame, (GLOBAL_X, GLOBAL_Y), (GLOBAL_X + GLOBAL_W, GLOBAL_Y + GLOBAL_H), (255, 0, 0), 2)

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
        numbers = []

        for bbox in rois:
            prepared_img = preprocess_image(thresh, bbox)
            if prepared_img is not None:
                number = self.classifier.predict_number(prepared_img)
                if number is not None and 0 <= number <= 9:
                    numbers.append(number)
                    # Draw rectangle and detected digit
                    x, y, w, h = bbox
                    cv2.rectangle(roi_global, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(roi_global, str(number), (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # Print detected digits live to the terminal (only when they change)
        current = tuple(numbers)
        if current != self.last_printed:
            if numbers:
                print(f"[LIVE] Digit detected: {', '.join(map(str, numbers))}", flush=True)
            else:
                print("[LIVE] No digit detected", flush=True)
            self.last_printed = current
        return thresh

def preprocess_image(thresh, bbox, img_width=28, img_height=28):
    """Extracts, inverts, resizes and normalizes a single ROI for prediction."""
    x, y, w, h = bbox
    margin = 5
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

class RobotController:
    def __init__(self, servo_controller: ServoController, classifier: NumberClassifier, video_stream: VideoStream, predicted_number_var):
        self.servo = servo_controller
        self.classifier = classifier
        self.video_stream = video_stream
        self.cap = video_stream.cap  # Use the same video capture
        self.predicted_number_var = predicted_number_var  # Variable to update the predicted digit in the GUI
        # Define the preset positions
        self.positions = {
            "initial": [180, 165, 90, 90, 90, 150],
            "object_safe": [150, 165, 100, 20, 90, 130],
            "object_pick": [150, 90, 130, 35, 90, 180],
            "object_pick_GC": [150, 90, 130, 35, 90, 130],
            "camera_safe": [180, 165, 100, 50, 90, 130],
            "camera_show": [180, 140, 100, 50, 90, 130],
            # Sorting positions: Safe (above the bin)
            "classification_A_safe": [100, 165, 100, 50, 90, 130],
            "classification_B_safe": [70, 165, 100, 50, 90, 130],
            "classification_C_safe": [40, 165, 100, 50, 90, 130],
            "classification_D_safe": [10, 165, 100, 50, 90, 130],
            # Sorting positions: Put (into the bin)
            "classification_A_put": [100, 120, 150, 50, 90, 130],
            "classification_B_put": [70, 120, 150, 50, 90, 130],
            "classification_C_put": [40, 120, 150, 50, 90, 130],
            "classification_D_put": [10, 120, 150, 50, 90, 130]
        }

        # Map digits to sorting positions
        self.number_to_classification = {
            0: "A",
            1: "A",
            2: "A",
            3: "B",
            4: "B",
            5: "B",
            6: "C",
            7: "C",
            8: "D",
            9: "D"
        }

        # ROI parameters for classification (adjust as needed)
        self.roi_params = (260, 150, 150, 150)  # (GLOBAL_X, GLOBAL_Y, GLOBAL_W, GLOBAL_H)
        self.detection_params = (5, 150, 50, 150, 200, 4000)  # (MIN_WIDTH, MAX_WIDTH, MIN_HEIGHT, MAX_HEIGHT, MIN_AREA, MAX_AREA)

        # Initialize current angles
        self.current_angles = self.positions["initial"].copy()
        self.servo.move_servos(self.current_angles)  # Make sure the robot starts at the initial position

    def smooth_move(self, target_angles, step=1, delay=0.02):
        """
        Performs a smooth movement from the current angles to the target angles.

        Args:
            target_angles (list): List of 6 target angles.
            step (int): Increment/decrement per step.
            delay (float): Time in seconds between steps.
        """
        max_steps = max(abs(t - c) for c, t in zip(self.current_angles, target_angles))
        steps = max_steps // step if step > 0 else 1

        if steps == 0:
            steps = 1

        new_angles = self.current_angles.copy()

        for _ in range(steps):
            for i in range(6):
                if new_angles[i] < target_angles[i]:
                    new_angles[i] = min(new_angles[i] + step, target_angles[i])
                elif new_angles[i] > target_angles[i]:
                    new_angles[i] = max(new_angles[i] - step, target_angles[i])
            self.servo.move_servos(new_angles)
            self.current_angles = new_angles.copy()
            time.sleep(delay)

        # Make sure the final angles are exactly the targets
        self.servo.move_servos(target_angles)
        self.current_angles = target_angles.copy()

    def execute_sequence(self):
        threading.Thread(target=self._sequence_thread, daemon=True).start()

    def _sequence_thread(self):
        try:
            # 1. Move to Initial Position
            print("Moving to Initial Position")
            self.smooth_move(self.positions["initial"])
            time.sleep(0.5)  # Wait for the movement to finish

            # 2. Move to Object Safe Position
            print("Moving to Object Safe Position")
            self.smooth_move(self.positions["object_safe"])
            time.sleep(0.5)

            # 3. Move to Pick Position to pick up the object
            print("Moving to Pick Position")
            self.smooth_move(self.positions["object_pick"])
            time.sleep(0.5)

            print("Moving to Pick Position GC")
            self.smooth_move(self.positions["object_pick_GC"])
            time.sleep(0.5)

            # # 4. Close the Gripper
            # print("Closing Gripper")
            # self.servo.grip_close()
            # time.sleep(1)  # Wait for the gripper to close

            # 5. Move back to Object Safe Position
            print("Moving back to Object Safe Position")
            self.smooth_move(self.positions["object_safe"])
            time.sleep(0.5)

            # 6. Move to Camera Safe Position
            print("Moving to Camera Safe Position")
            self.smooth_move(self.positions["camera_safe"])
            time.sleep(0.5)

            # 7. Move to Camera Show Position
            print("Moving to Camera Show Position")
            self.smooth_move(self.positions["camera_show"])
            time.sleep(1)  # Wait for the servo to settle

            # 8. Wait so the camera can be adjusted before capturing
            print("Adjust the camera. Detection will run in 5 seconds.")
            time.sleep(5)

            # 9. Capture and Classify the Digit
            print("Capturing image for classification")
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Could not capture the image.")
                messagebox.showerror("Error", "Could not capture the image.")
                return

            number = get_number_from_frame(frame, self.classifier, self.roi_params, self.detection_params)
            if not number:
                print("No valid digit was detected.")
                messagebox.showerror("Error", "No valid digit was detected.")
                self.predicted_number_var.set("No valid digit was detected.")
                return

            # We assume only one digit is detected per piece
            detected_number = number[0]
            print(f"Detected digit: {detected_number}")
            self.predicted_number_var.set(f"Detected digit: {detected_number}")

            # Get the matching sorting bin
            classification_label = self.number_to_classification.get(detected_number, None)
            if classification_label is None:
                print(f"Digit {detected_number} has no sorting location assigned.")
                messagebox.showerror("Error", f"Digit {detected_number} has no sorting location assigned.")
                return

            # Work out the position keys for sorting
            classification_safe_key = f"classification_{classification_label}_safe"
            classification_put_key = f"classification_{classification_label}_put"

            if classification_safe_key in self.positions and classification_put_key in self.positions:
                print(f"Moving to Safe Position for bin {classification_label}")
                self.smooth_move(self.positions[classification_safe_key])
                time.sleep(0.5)

                print(f"Moving to Put Position for bin {classification_label}")
                self.smooth_move(self.positions[classification_put_key])
                time.sleep(0.5)

                # Open the Gripper to release the piece
                print("Opening Gripper")
                self.servo.grip_open()
                time.sleep(1)  # Wait for the gripper to open

                # Return to the bin's Safe Position
                print(f"Returning to Safe Position for bin {classification_label}")
                self.smooth_move(self.positions[classification_safe_key])
                time.sleep(0.5)
            else:
                print(f"No position defined for bin {classification_label}.")
                messagebox.showerror("Error", f"No position defined for bin {classification_label}.")
                return

            # 10. Return to Initial Position
            print("Returning to Initial Position")
            self.smooth_move(self.positions["initial"])
            time.sleep(0.5)

            messagebox.showinfo("Success", f"Piece sorted and placed in bin {classification_label}.")

        except Exception as e:
            print(f"Error during the sequence: {e}")
            messagebox.showerror("Error", f"Error during the sequence: {e}")

class CustomServoGUI(tk.Frame):
    """Custom GUI class with the video feed and reorganized controls."""
    def __init__(self, root, controller: ServoController, classifier: NumberClassifier, roi_params, detection_params):
        super().__init__(root)
        self.root = root
        self.servo_controller = controller
        self.classifier = classifier
        self.roi_params = roi_params
        self.detection_params = detection_params

        # Variable to show the predicted digit
        self.predicted_number_var = tk.StringVar()
        self.predicted_number_var.set("Predicted digit: N/A")

        # Build the GUI layout
        self.create_widgets()

        # Create the VideoStream object
        self.video_stream = VideoStream(self.raw_video_label, self.processed_video_label, roi_params, detection_params, classifier)

        # Give the VideoStream object to the RobotController
        self.robot_controller = RobotController(controller, classifier, self.video_stream, self.predicted_number_var)

    def create_widgets(self):
        # Main frame
        self.pack(fill="both", expand=True)

        # Frame for the robot controls
        control_frame = ttk.LabelFrame(self, text="Robot Control")
        control_frame.pack(side="left", fill="both", expand=True, padx=10, pady=10)

        # Button to start the sequence
        start_button = ttk.Button(control_frame, text="Start Sorting Sequence", command=self.start_sequence)
        start_button.pack(pady=10)

        # Show the predicted digit
        predicted_number_label = ttk.Label(control_frame, textvariable=self.predicted_number_var, font=("Helvetica", 14))
        predicted_number_label.pack(pady=10)

        # Frame for the servo controls
        sliders_frame = ttk.LabelFrame(control_frame, text="Servo Control")
        sliders_frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.sliders = []
        self.slider_vars = []
        self.angle_labels = []

        for i in range(6):
            var = tk.IntVar(value=90)
            self.slider_vars.append(var)
            slider = ttk.Scale(
                sliders_frame,
                from_=0,
                to=180,
                orient='horizontal',
                variable=var,
                command=lambda val, idx=i: self.update_label(idx)
            )
            slider.grid(row=i, column=1, padx=5, pady=5, sticky="ew")
            sliders_frame.columnconfigure(1, weight=1)

            label = ttk.Label(sliders_frame, text=f"Servo {i + 1}:")
            label.grid(row=i, column=0, padx=5, pady=5, sticky="w")

            angle_label = ttk.Label(sliders_frame, text="90")
            angle_label.grid(row=i, column=2, padx=5, pady=5, sticky="w")
            self.sliders.append(slider)
            self.angle_labels.append(angle_label)

        # Button to move the servos
        move_button = ttk.Button(sliders_frame, text="Move Servos", command=self.move_servos_smooth)
        move_button.grid(row=6, column=0, columnspan=3, pady=10)

        # Buttons to open and close the gripper
        gripper_frame = ttk.Frame(sliders_frame)
        gripper_frame.grid(row=7, column=0, columnspan=3, pady=10)

        open_button = ttk.Button(gripper_frame, text="Open Gripper", command=self.open_gripper)
        open_button.grid(row=0, column=0, padx=5)

        close_button = ttk.Button(gripper_frame, text="Close Gripper", command=self.close_gripper)
        close_button.grid(row=0, column=1, padx=5)

        # Frame for the video
        video_frame = ttk.LabelFrame(self, text="Video")
        video_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        # Label for the webcam feed
        self.raw_video_label = ttk.Label(video_frame)
        self.raw_video_label.pack(side="left", padx=5, pady=5, expand=True)

        # Label for the processed image
        self.processed_video_label = ttk.Label(video_frame)
        self.processed_video_label.pack(side="right", padx=5, pady=5, expand=True)

    def update_label(self, idx):
        angle = self.slider_vars[idx].get()
        self.angle_labels[idx].config(text=str(int(angle)))

    def move_servos_smooth(self):
        target_angles = [int(var.get()) for var in self.slider_vars]
        print(f"Moving servos to: {target_angles}")
        threading.Thread(target=self.smooth_move, args=(target_angles,), daemon=True).start()

    def smooth_move(self, target_angles, step=1, delay=0.02):
        """
        Performs a smooth movement from the current angles to the target angles.

        Args:
            target_angles (list of int): Target angles.
            step (int): Increment/decrement per step.
            delay (float): Time in seconds between steps.
        """
        max_steps = max(abs(t - c) for c, t in zip(self.robot_controller.current_angles, target_angles))
        steps = max_steps // step if step > 0 else 1

        if steps == 0:
            steps = 1

        new_angles = self.robot_controller.current_angles.copy()

        for _ in range(steps):
            for i in range(6):
                if new_angles[i] < target_angles[i]:
                    new_angles[i] = min(new_angles[i] + step, target_angles[i])
                elif new_angles[i] > target_angles[i]:
                    new_angles[i] = max(new_angles[i] - step, target_angles[i])
            self.servo_controller.move_servos(new_angles)
            self.robot_controller.current_angles = new_angles.copy()
            time.sleep(delay)

        # Make sure the final angles are exactly the targets
        self.servo_controller.move_servos(target_angles)
        self.robot_controller.current_angles = target_angles.copy()

    def open_gripper(self):
        self.servo_controller.grip_open()

    def close_gripper(self):
        self.servo_controller.grip_close()

    def start_sequence(self):
        """Start the sorting sequence."""
        self.robot_controller.execute_sequence()

    def on_exit(self):
        """Handle exiting the application."""
        if messagebox.askokcancel("Exit", "Do you want to exit the application?"):
            if self.video_stream.cap.isOpened():
                self.video_stream.cap.release()
            self.servo_controller.close()
            self.root.destroy()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='/dev/cu.usbserial-1120', help='Arduino serial port')
    args = parser.parse_args()
    # Initialize the servo controller
    servo_controller = ServoController(port=args.port, baudrate=9600, timeout=1)
    if not servo_controller.ser:
        messagebox.showerror("Error", "Could not connect to the Arduino. Check the port and the connection.")
        return

    # Initialize the classifier
    classifier = NumberClassifier(model_path=MODEL_PATH,
                                  class_mapping_path=CLASS_MAPPING_PATH)

    # Initialize the GUI
    root = tk.Tk()
    root.title("Sorting Robot Control")

    # Define the ROI and detection parameters
    roi_params = (260, 150, 150, 150)  # (GLOBAL_X, GLOBAL_Y, GLOBAL_W, GLOBAL_H)
    detection_params = (5, 150, 50, 150, 200, 4000)  # (MIN_WIDTH, MAX_WIDTH, MIN_HEIGHT, MAX_HEIGHT, MIN_AREA, MAX_AREA)

    # Create the servo control and video interface
    gui = CustomServoGUI(root, servo_controller, classifier, roi_params, detection_params)

    root.protocol("WM_DELETE_WINDOW", gui.on_exit)
    root.mainloop()

if __name__ == "__main__":
    main()

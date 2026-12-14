# live.py
#
# Reads digits live from the USB webcam and signals the Arduino.
# The robot's HOME (relaxed) position is the PICK-UP location: the object is
# placed in the open gripper there. When a digit is detected (stable for a few
# frames) the arm GRABS the object, carries it to the bin for that digit
# (A: 0-2, B: 3-5, C: 6-7, D: 8-9), drops it, and returns home with the gripper open.
# Then it waits COOLDOWN_SECONDS (20 s) before looking for the next digit.
#
# Usage:
#   python src/live.py --port /dev/cu.usbserial-120
#   python src/live.py --dry-run          # no Arduino, just print
# Press 'q' in the video window to quit.

import argparse
import threading
import time

import cv2
import numpy as np

from classifier import NumberClassifier, preprocess_image, MODEL_PATH, CLASS_MAPPING_PATH
from servo import ServoController

# Same ROI / detection settings as gui.py (tune them with cam_test.py)
ROI_PARAMS = (260, 150, 150, 150)                 # X, Y, W, H
DETECTION_PARAMS = (5, 150, 50, 150, 200, 4000)   # MIN_W, MAX_W, MIN_H, MAX_H, MIN_AREA, MAX_AREA

STABLE_FRAMES = 5        # digit must be seen this many frames in a row before acting
MIN_CONFIDENCE = 0.80    # ignore low-confidence predictions
COOLDOWN_SECONDS = 20    # after a digit is sent, wait this long for the servos before detecting again

# Shoulder (servo 2, pin D5): home is 165. Small moves so it doesn't stall under the arm's weight.
SHOULDER_SAFE = 155      # above the bin:   lean 10 deg forward
SHOULDER_PUT = 140       # into the bin:    lean 25 deg forward (was 120 = 45 deg)

GRIP_OPEN = 180          # same as Arduino "GRIP OPEN"
GRIP_CLOSED = 130        # same as Arduino "GRIP CLOSE" (holding the object)

# Angles: [base, shoulder, elbow, wrist pitch, wrist roll, gripper]  (pins 3, 5, 6, 9, 10, 11)
POSITIONS = {
    "initial": [180, 165, 90, 90, 90, GRIP_OPEN],   # HOME = pick-up position, gripper open
    # "safe" = above the bin (arm raised)
    "A_safe": [100, SHOULDER_SAFE, 100, 90, 90, GRIP_CLOSED],
    "B_safe": [70, SHOULDER_SAFE, 100, 90, 90, GRIP_CLOSED],
    "C_safe": [40, SHOULDER_SAFE, 100, 90, 90, GRIP_CLOSED],
    "D_safe": [10, SHOULDER_SAFE, 100, 90, 90, GRIP_CLOSED],
    # "put" = lowered into the bin (shoulder 155->140, elbow 100->150)
    "A_put": [100, SHOULDER_PUT, 150, 90, 90, GRIP_CLOSED],
    "B_put": [70, SHOULDER_PUT, 150, 90, 90, GRIP_CLOSED],
    "C_put": [40, SHOULDER_PUT, 150, 90, 90, GRIP_CLOSED],
    "D_put": [10, SHOULDER_PUT, 150, 90, 90, GRIP_CLOSED],
}
DIGIT_TO_BIN = {0: "A", 1: "A", 2: "A", 3: "B", 4: "B", 5: "B", 6: "C", 7: "C", 8: "D", 9: "D"}


class Arm:
    """Moves the arm in a background thread so the video never freezes."""

    def __init__(self, servo):
        self.servo = servo  # None in dry-run mode
        self.current = POSITIONS["initial"].copy()
        self.busy = False
        if self.servo:
            self.servo.move_servos(self.current)

    def smooth_move(self, target, order=range(6), step=1, delay=0.02, pause=0.3):
        """Moves ONE servo at a time (in the given order), each one smoothly to its target."""
        for i in order:
            if self.current[i] == target[i]:
                continue
            print(f"  Servo {i + 1}: {self.current[i]} -> {target[i]}", flush=True)
            while self.current[i] != target[i]:
                if self.current[i] < target[i]:
                    self.current[i] = min(self.current[i] + step, target[i])
                else:
                    self.current[i] = max(self.current[i] - step, target[i])
                self.servo.move_servos(self.current)
                time.sleep(delay)
            time.sleep(pause)  # let this servo settle before starting the next one

    def go_to_bin(self, digit):
        bin_label = DIGIT_TO_BIN[digit]
        print(f"[ARDUINO] Digit {digit} -> bin {bin_label}", flush=True)
        if not self.servo:
            return
        self.busy = True
        threading.Thread(target=self._sequence, args=(bin_label,), daemon=True).start()

    def _sequence(self, bin_label):
        try:
            safe, put = POSITIONS[f"{bin_label}_safe"], POSITIONS[f"{bin_label}_put"]
            print("  -> grab object (close gripper)", flush=True)
            grabbed = self.current.copy()
            grabbed[5] = GRIP_CLOSED
            self.smooth_move(grabbed, order=[5])
            time.sleep(1)                                                 # firm grip before moving
            print("  -> carry to above bin", flush=True)
            self.smooth_move(safe, order=range(5))                        # base first, then the rest
            print("  -> lower into bin (shoulder + elbow)", flush=True)
            self.smooth_move(put, order=[1, 2])                           # shoulder, then elbow
            time.sleep(0.5)
            print("  -> open gripper", flush=True)
            self.servo.grip_open()
            self.current[5] = GRIP_OPEN                                   # GRIP OPEN sets servo 6 to 180
            time.sleep(1)
            print("  -> raise arm", flush=True)
            self.smooth_move(safe, order=[2, 1])                          # elbow, then shoulder
            print("  -> back home (gripper open, ready for next object)", flush=True)
            self.smooth_move(POSITIONS["initial"], order=reversed(range(6)))  # servo 6 -> 1
        finally:
            self.busy = False


def detect(frame, classifier):
    """Returns list of (digit, confidence, bbox) inside the ROI, left to right."""
    gx, gy, gw, gh = ROI_PARAMS
    min_w, max_w, min_h, max_h, min_a, max_a = DETECTION_PARAMS
    h_img, w_img = frame.shape[:2]
    gx, gy = min(gx, w_img - 1), min(gy, h_img - 1)
    gw, gh = min(gw, w_img - gx), min(gh, h_img - gy)

    roi = frame[gy:gy + gh, gx:gx + gw]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if not (min_w < w < max_w and min_h < h < max_h and min_a < area < max_a):
            continue
        img = preprocess_image(thresh, (x, y, w, h))
        if img is None:
            continue
        pred = classifier.model.predict(img, verbose=0)[0]
        idx = int(np.argmax(pred))
        digit = classifier.class_mapping.get(idx)
        if digit is not None and 0 <= digit <= 9:
            results.append((digit, float(pred[idx]), (gx + x, gy + y, w, h)))
    return sorted(results, key=lambda r: r[2][0]), (gx, gy, gw, gh)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='/dev/cu.usbserial-120', help='Arduino serial port')
    parser.add_argument('--camera', type=int, default=0, help="Camera index (try 1 for a USB webcam)")
    parser.add_argument('--dry-run', action='store_true', help='Do not connect to Arduino')
    args = parser.parse_args()

    servo = None
    if not args.dry_run:
        servo = ServoController(port=args.port, baudrate=9600, timeout=1)
        if not servo.ser:
            print("Could not connect to Arduino. Check --port, or use --dry-run.")
            return
    arm = Arm(servo)

    classifier = NumberClassifier(MODEL_PATH, CLASS_MAPPING_PATH)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Error: cannot open camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Running. Hold a digit inside the blue box. Press 'q' to quit.")
    candidate, count = None, 0
    last_printed = None
    cooldown_until = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: could not read frame.")
                break

            # Cooldown: give the servos time to finish, don't detect anything meanwhile
            remaining = cooldown_until - time.time()
            if remaining > 0 or arm.busy:
                gx, gy, gw, gh = ROI_PARAMS
                cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (0, 165, 255), 2)
                cv2.putText(frame, f"WAITING {max(remaining, 0):.0f}s (servos moving)", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
                cv2.imshow("Live -> Arduino", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            if cooldown_until:
                print("[READY] Looking for next digit...", flush=True)
                cooldown_until = 0.0
                candidate, count, last_printed = None, 0, None

            results, (gx, gy, gw, gh) = detect(frame, classifier)
            confident = [r for r in results if r[1] >= MIN_CONFIDENCE]
            digit = confident[0][0] if confident else None  # one digit per piece

            # Live print, only when it changes
            if digit != last_printed:
                if digit is None:
                    print("[LIVE] No digit detected", flush=True)
                else:
                    print(f"[LIVE] Digit detected: {digit} ({confident[0][1] * 100:.1f}%)", flush=True)
                last_printed = digit

            # Stability filter: same digit for STABLE_FRAMES frames in a row
            if digit == candidate:
                count += 1
            else:
                candidate, count = digit, 1

            if candidate is not None and count >= STABLE_FRAMES:
                arm.go_to_bin(candidate)
                cooldown_until = time.time() + COOLDOWN_SECONDS
                print(f"[WAIT] {COOLDOWN_SECONDS}s for servos to finish...", flush=True)

            # Draw
            cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (255, 0, 0), 2)
            for d, conf, (x, y, w, h) in results:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{d} ({conf * 100:.0f}%)", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            status = f"Digit: {digit}" if digit is not None else "Digit: N/A"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Live -> Arduino", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if servo:
            servo.close()


if __name__ == "__main__":
    main()

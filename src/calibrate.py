# calibrate.py
#
# Sends the arm's HOME (relaxed / initial) angles and holds them, so you can
# mount each servo horn / link with the arm standing straight up.
#
#   python src/calibrate.py --port /dev/cu.usbserial-120
#   python src/calibrate.py --port /dev/cu.usbserial-120 --servo 2 --angle 120   # test one servo
#
# Press Enter to quit.

import argparse
import time

from servo import ServoController

# [base, shoulder, elbow, wrist pitch, wrist roll, gripper]  -> pins 3, 5, 6, 9, 10, 11
HOME = [180, 165, 90, 90, 90, 180]   # home = pick-up position, gripper open
NAMES = ["Base (D3)", "Shoulder (D5)", "Elbow (D6)", "Wrist pitch (D9)", "Wrist roll (D10)", "Gripper (D11)"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='/dev/cu.usbserial-120')
    parser.add_argument('--servo', type=int, choices=range(1, 7), help='Servo number to test (1-6)')
    parser.add_argument('--angle', type=int, help='Angle for --servo (0-180); others stay at HOME')
    args = parser.parse_args()

    angles = HOME.copy()
    if args.servo and args.angle is not None:
        angles[args.servo - 1] = max(0, min(180, args.angle))

    servo = ServoController(port=args.port, baudrate=9600, timeout=1)
    if not servo.ser:
        print("Could not connect to Arduino. Close other scripts / Serial Monitor and check --port.")
        return

    servo.move_servos(angles)
    time.sleep(0.5)
    print("\nHolding these angles:")
    for name, a in zip(NAMES, angles):
        print(f"  {name:18} {a:3d}°")
    input("\nAdjust the arm now. Press Enter to quit (servos keep holding until power is removed)...")
    servo.close()


if __name__ == "__main__":
    main()

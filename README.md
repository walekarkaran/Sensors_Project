# Vision-Guided 5-DOF Robotic Arm for Digit-Based Sorting

A low-cost robotic sorting cell. A USB webcam reads a **handwritten digit (0–9)** on a piece, a **CNN** recognises it, and a 3D-printed **5-DOF robotic arm** driven by an **Arduino Uno** grabs the piece and drops it into one of four bins.

> Course project — **AI 1165 Sensors, Microcontroller & Embedded Systems (Elective)**, MANIT Bhopal
> Guide: **Prof. Vijay Bhaskar Semwal**

---

## How it works

```
USB webcam ─► OpenCV preprocessing ─► CNN classifier ─► Stability filter ─► Digit → bin
                                                                                │
         6 servos ◄── PWM ◄── Arduino Uno ◄── USB serial (MOVE / GRIP) ◄────────┘
```

1. **Sense:** each frame is cropped to a 150×150 region of interest, converted to grayscale, blurred (Gaussian 5×5), binarised with Otsu thresholding and split into contours.
2. **Recognise:** each digit-sized contour is resized to 28×28 and classified by a CNN trained on MNIST (**99.01 % validation accuracy**).
3. **Decide:** a digit is accepted only when the same digit appears in **5 consecutive frames with ≥ 80 % confidence**.
4. **Act:** the arm grabs the piece, carries it to the bin, releases it and returns home. Servos move **one at a time in 1° steps** to limit current draw and avoid stalls.
5. **Wait:** detection pauses for **20 s** (or until the arm finishes) before the next piece.

| Digits | Bin | Base angle |
|:------:|:---:|:----------:|
| 0, 1, 2 | A | 100° |
| 3, 4, 5 | B | 70° |
| 6, 7 | C | 40° |
| 8, 9 | D | 10° |

---

## Hardware

| Servo | Joint | Model | Arduino pin | Home angle |
|:-----:|-------|-------|:-----------:|:----------:|
| 1 | Base | MG996R | D3 | 180° |
| 2 | Shoulder | MG996R | D5 | 165° |
| 3 | Elbow | MG996R | D6 | 90° |
| 4 | Wrist pitch | MG996R | D9 | 90° |
| 5 | Wrist roll | MG90S | D10 | 90° |
| 6 | Gripper | MG90S | D11 | 180° (open) |

- Arduino Uno + USB cable
- USB webcam
- External **5 V, 15 A** power supply for the servos (worst-case stall current ≈ 12 A)
- 3D-printed PLA arm structure

**Wiring notes**
- Servo signal wires → the PWM pins above.
- Servo power (red/black) → the external 5 V supply, **never** the Arduino 5 V pin.
- Connect the supply ground to the Arduino GND (**common ground**). Without it the servos only hum.

**Home pose = pick-up pose:** all links vertical, gripper open. Place the piece between the jaws in this position.

---

## Project structure

```
Sensors_Project/
├── src/                    # Python code
│   ├── live.py             # Main program: live webcam detection → arm control
│   ├── calibrate.py        # Holds the home pose (or tests one servo) for calibration
│   ├── classifier.py       # CNN wrapper, image preprocessing, model paths
│   ├── servo.py            # ServoController (serial commands) + servo-slider GUI
│   ├── gui.py              # Tkinter GUI: video feed, sliders and sort sequence
│   └── cam_test.py         # Webcam + CNN test with tunable ROI/detection sliders
├── Arduino/
│   └── Arduino.ino         # Arduino firmware
├── model/
│   ├── cnn_best.keras      # Best model (used by the scripts)
│   ├── cnn_final.keras     # Model after the last training epoch
│   └── classes.json        # Index → digit mapping
├── notebooks/
│   └── train.ipynb         # CNN training notebook (MNIST)
├── docs/
│   ├── report/             # Project report (LaTeX + PDF)
│   ├── paper/              # IEEE-format paper (LaTeX + PDF)
│   └── presentation/       # Slides (PPTX)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Setup

### 1. Python environment
```bash
cd Sensors_Project
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Arduino firmware
1. Install the **Servo** library in the Arduino IDE (Library Manager → "Servo").
2. Open `Arduino/Arduino.ino`, select **Arduino Uno** and the correct port, then **Upload**.
3. Close the Serial Monitor afterwards (only one program can use the port).

Find the port on macOS with:
```bash
ls /dev/cu.usb*
```

---

## Usage

Run every command from the project folder (`Sensors_Project/`).


**Calibrate the home pose** (fix each servo horn with its link in the right position):
```bash
python src/calibrate.py --port /dev/cu.usbserial-120
python src/calibrate.py --port /dev/cu.usbserial-120 --servo 2 --angle 150   # test one servo
```

**Test detection only** (no Arduino needed):
```bash
python src/live.py --dry-run --camera 1
```

**Run the full system:**
```bash
python src/live.py --port /dev/cu.usbserial-120 --camera 1
```

| Option | Meaning |
|--------|---------|
| `--port` | Arduino serial port |
| `--camera` | Camera index (`0` = first camera, usually `1` for a USB webcam) |
| `--dry-run` | Print detections without moving the arm |

Press **`q`** in the video window to quit.

**Example output**
```
[LIVE] Digit detected: 3 (84.7%)
[ARDUINO] Digit 3 -> bin B
[WAIT] 20s for servos to finish...
[READY] Looking for next digit...
```

**Other tools**
```bash
python src/servo.py --port /dev/cu.usbserial-120   # move servos manually with sliders
python src/gui.py   --port /dev/cu.usbserial-120   # GUI with video feed and sort button
python src/cam_test.py                              # tune ROI / contour filter live
```

---

## Serial protocol (9600 baud)

| Command | Action | Reply |
|---------|--------|-------|
| `MOVE t1 t2 t3 t4 t5 t6` | Set all six servo angles (0–180°) | `MOVE DONE` |
| `GRIP OPEN` | Gripper → 180° | `GRIPPER OPEN` |
| `GRIP CLOSE` | Gripper → 130° | `GRIPPER CLOSED` |
| anything else | — | `UNKNOWN COMMAND` |

---

## CNN model

| Layer | Configuration | Output |
|-------|---------------|--------|
| Conv block 1 | 32 × (3×3), ReLU, BatchNorm, MaxPool, Dropout 0.25 | 13×13×32 |
| Conv block 2 | 64 × (3×3), ReLU, BatchNorm, MaxPool, Dropout 0.25 | 5×5×64 |
| Conv block 3 | 128 × (3×3), ReLU, BatchNorm, MaxPool, Dropout 0.25 | 1×1×128 |
| Dense | 512, ReLU, BatchNorm, Dropout 0.5 | 512 |
| Output | 10, Softmax | 10 |

- 166,794 parameters; trained on MNIST (inverted to dark ink on light paper)
- Adam optimiser, batch size 64, 30 epochs, data augmentation, early stopping
- Best validation accuracy **99.01 %**

---

## Results

| Test | Result |
|------|--------|
| Live detection, digit 1 | 94.9 % → bin A |
| Live detection, digit 3 | 84.7 % → bin B |
| Live detection, digit 8 | 84.0 % → bin D |
| Bin A cycle (real arm) | 10.8 s |
| Bin D full cycle (timing run) | ≈ 28 s |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Arduino does not reply | Install the Servo library and re-upload `Arduino/Arduino.ino`; close the Serial Monitor |
| Servos hum but don't move | Check the common ground and the external supply |
| Shoulder stalls | Keep shoulder movements small; the extended arm is heavy |
| Detected digit flickers | Use a thick black marker on white paper, keep the ROI free of shadows and fingers |
| Wrong camera opens | Try `--camera 0`, `1` or `2` |

---

## Author

**Karan Walekar** — Scholar No. 26215011114
Maulana Azad National Institute of Technology, Bhopal

## License

MIT License — see [`LICENSE`](LICENSE).

// Arduino.ino
 
#include <Servo.h>

// Define the Servo objects for each of the 6 servos
Servo servo1, servo2, servo3, servo4, servo5, servo6;

// Assign the pins to each servo
const int pinServo1 = 3;
const int pinServo2 = 5;
const int pinServo3 = 6;
const int pinServo4 = 9;
const int pinServo5 = 10;
const int pinServo6 = 11;

void setup() {
  // Start serial communication at 9600 bps
  Serial.begin(9600);
  
  // Attach each servo to its pin
  servo1.attach(pinServo1);
  servo2.attach(pinServo2);
  servo3.attach(pinServo3);
  servo4.attach(pinServo4);
  servo5.attach(pinServo5);
  servo6.attach(pinServo6);
  
  // Initial (home) position for all servos
  servo1.write(180);
  servo2.write(165);
  servo3.write(90);
  servo4.write(90);
  servo5.write(90);
  servo6.write(130);
  
  // Confirm startup
  Serial.println("Arduino ready to receive commands.");
}

void loop() {
  // Check if data is available in the serial buffer
  if (Serial.available() > 0) {
    // Read the whole line up to the newline character
    String command = Serial.readStringUntil('\n');
    command.trim(); // Remove extra whitespace
    
    // Expected commands:
    // "MOVE t1 t2 t3 t4 t5 t6"
    // "GRIP OPEN"
    // "GRIP CLOSE"
    
    if (command.startsWith("MOVE")) {
      // Parse the space-separated values
      int t1, t2, t3, t4, t5, t6;
      sscanf(command.c_str(), "MOVE %d %d %d %d %d %d", &t1, &t2, &t3, &t4, &t5, &t6);
      
      // Limit the angles to 0-180 degrees
      t1 = constrain(t1, 0, 180);
      t2 = constrain(t2, 0, 180);
      t3 = constrain(t3, 0, 180);
      t4 = constrain(t4, 0, 180);
      t5 = constrain(t5, 0, 180);
      t6 = constrain(t6, 0, 180);
      
      // Move each servo to its angle
      servo1.write(t1);
      servo2.write(t2);
      servo3.write(t3);
      servo4.write(t4);
      servo5.write(t5);
      servo6.write(t6);
      
      // Confirm movement
      Serial.println("MOVE DONE");
    }
    else if (command == "GRIP OPEN") {
      // Open gripper (servo6 to 180 degrees)
      servo6.write(180);
      Serial.println("GRIPPER OPEN");
    }
    else if (command == "GRIP CLOSE") {
      // Close gripper (servo6 to 130 degrees)
      servo6.write(130);
      Serial.println("GRIPPER CLOSED");
    }
    else {
      // Unknown command
      Serial.println("UNKNOWN COMMAND");
    }
  }
}

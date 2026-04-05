import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time

class HandCursorController:
    def __init__(self):
        # Initialize MediaPipe hand detection
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,  # Only track one hand
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Get screen dimensions
        self.screen_width, self.screen_height = pyautogui.size()

        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise Exception("Could not open video device")

        # Set smoother cursor movement with interpolation
        self.smoothing = 0.5  # Higher value = more smoothing
        self.prev_x, self.prev_y = 0, 0

        # Control parameters
        self.is_controlling = False

        # Performance tracking
        self.fps_start_time = time.time()
        self.frame_count = 0
        self.fps = 0

    def detect_pointing(self, hand_landmarks):
        """Detect if the hand is pointing (index finger extended, others closed)"""

        # Get fingertip landmarks
        index_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        index_pip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_PIP]
        middle_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        middle_pip = hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
        ring_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.RING_FINGER_TIP]
        ring_pip = hand_landmarks.landmark[self.mp_hands.HandLandmark.RING_FINGER_PIP]
        pinky_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.PINKY_TIP]
        pinky_pip = hand_landmarks.landmark[self.mp_hands.HandLandmark.PINKY_PIP]

        # Check if index finger is extended (tip higher than pip)
        index_extended = index_tip.y < index_pip.y

        # Check if other fingers are closed
        middle_closed = middle_tip.y > middle_pip.y
        ring_closed = ring_tip.y > ring_pip.y
        pinky_closed = pinky_tip.y > pinky_pip.y

        # Pointing gesture: index extended, others closed
        is_pointing = index_extended and middle_closed and ring_closed and pinky_closed

        return is_pointing

    def run(self):
        """Main application loop"""
        print("Hand Cursor Controller started.")
        print("Instructions:")
        print("- Point with your index finger to control the cursor")
        print("- Press 'q' to quit")
        print("- Press 'c' to toggle cursor control")

        try:
            while self.cap.isOpened():
                success, frame = self.cap.read()
                if not success:
                    print("Failed to read frame from camera")
                    break

                # FPS calculation
                self.frame_count += 1
                elapsed_time = time.time() - self.fps_start_time
                if elapsed_time > 1:
                    self.fps = self.frame_count / elapsed_time
                    self.frame_count = 0
                    self.fps_start_time = time.time()

                # Flip horizontally for more intuitive mirroring
                frame = cv2.flip(frame, 1)
                h, w, c = frame.shape

                # Convert to RGB for MediaPipe
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Process hand
                results = self.hands.process(frame_rgb)

                # Clear display frame
                display_frame = frame.copy()

                # Draw hand landmarks if detected
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        self.mp_draw.draw_landmarks(
                            display_frame,
                            hand_landmarks,
                            self.mp_hands.HAND_CONNECTIONS
                        )

                    # Get the first detected hand
                    primary_hand = results.multi_hand_landmarks[0]

                    # Check if pointing gesture is detected
                    is_pointing = self.detect_pointing(primary_hand)

                    # Control the cursor if enabled
                    if self.is_controlling and is_pointing:
                        # Get index fingertip position
                        index_finger = primary_hand.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]

                        # Map hand position to screen coordinates
                        x_screen = int(index_finger.x * self.screen_width)
                        y_screen = int(index_finger.y * self.screen_height)

                        # Apply smoothing for more stable cursor movement
                        smooth_x = int(self.prev_x + self.smoothing * (x_screen - self.prev_x))
                        smooth_y = int(self.prev_y + self.smoothing * (y_screen - self.prev_y))

                        # Clamp to screen bounds
                        smooth_x = max(0, min(smooth_x, self.screen_width))
                        smooth_y = max(0, min(smooth_y, self.screen_height))

                        # Move cursor
                        pyautogui.moveTo(smooth_x, smooth_y)

                        # Store current position for next frame's smoothing
                        self.prev_x, self.prev_y = smooth_x, smooth_y

                        # Draw cursor position indicator
                        cv2.circle(display_frame,
                                  (int(index_finger.x * w), int(index_finger.y * h)),
                                  10, (0, 255, 0), -1)

                # Display status information
                status_text = "Control: " + ("ON" if self.is_controlling else "OFF")
                cv2.putText(display_frame, status_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.putText(display_frame, f"FPS: {self.fps:.1f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Debug information
                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    is_pointing_gesture = self.detect_pointing(hand_landmarks)

                    # Show gesture detection state
                    cv2.putText(display_frame, f"Pointing: {'YES' if is_pointing_gesture else 'NO'}", (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Add instructions
                instructions = [
                    "Instructions:",
                    "- Point with index finger to control cursor",
                    "- Extend index finger, fold other fingers",
                    "- Press 'c' to toggle control",
                    "- Press 'q' to quit"
                ]

                for i, line in enumerate(instructions):
                    y_pos = h - 130 + i * 25
                    cv2.putText(display_frame, line, (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                # Show the frame
                cv2.imshow("Hand Cursor Controller", display_frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    # Toggle cursor control
                    self.is_controlling = not self.is_controlling
                    print(f"Cursor control: {'Enabled' if self.is_controlling else 'Disabled'}")

        finally:
            # Clean up resources
            self.cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        # Check if pyautogui is available
        import pyautogui
        # Disable pyautogui's fail-safe feature
        pyautogui.FAILSAFE = False

        controller = HandCursorController()
        controller.run()
    except ImportError:
        print("Error: This program requires pyautogui. Please install it with:")
        print("pip install pyautogui")
    except Exception as e:
        print(f"Error: {e}")
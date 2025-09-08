import cv2
import mediapipe as mp
import pyautogui
import math
import numpy as np
from screen_brightness_control import set_brightness, get_brightness

# Initialize Mediapipe Hands and Drawing modules
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.75, min_tracking_confidence=0.75)

# Screen dimensions for cursor control
screen_width, screen_height = pyautogui.size()


def get_distance(point1, point2):
    return math.hypot(point2[0] - point1[0], point2[1] - point1[1])


def control_brightness(distance):
    current_brightness = get_brightness()[0]  # Get current brightness level
    if distance < 50 and current_brightness > 10:
        set_brightness(current_brightness - 10)
    elif distance > 70 and current_brightness < 100:
        set_brightness(current_brightness + 10)


cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the image for a mirrored effect
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Get landmarks for easier access
            landmarks = hand_landmarks.landmark

            # Define points for gestures
            index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
            middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
            pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]

            # Convert landmark points to screen coordinates
            index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)
            thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)

            # Cursor Movement
            if get_distance((index_x, index_y), (thumb_x, thumb_y)) > 30:
                screen_x = np.interp(index_x, (0, w), (0, screen_width))
                screen_y = np.interp(index_y, (0, h), (0, screen_height))
                pyautogui.moveTo(screen_x, screen_y)

            # Left Click
            if get_distance((index_x, index_y), (thumb_x, thumb_y)) < 30:
                pyautogui.click()

            # Right Click
            if get_distance((index_x, index_y), (middle_tip.x * w, middle_tip.y * h)) < 30:
                pyautogui.rightClick()

            # Double Click
            if get_distance((index_x, index_y), (ring_tip.x * w, ring_tip.y * h)) < 30:
                pyautogui.doubleClick()

            # Scrolling
            if thumb_y < index_y - 20:
                pyautogui.scroll(10)
            elif thumb_y > index_y + 20:
                pyautogui.scroll(-10)

            # Volume Control
            volume_distance = get_distance((thumb_x, thumb_y), (int(pinky_tip.x * w), int(pinky_tip.y * h)))
            if volume_distance < 50:
                pyautogui.press('volumedown')
            elif volume_distance > 70:
                pyautogui.press('volumeup')

            # Brightness Control
            brightness_distance = get_distance((index_x, index_y), (int(middle_tip.x * w), int(middle_tip.y * h)))
            control_brightness(brightness_distance)

            # Draw landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow('Improved Gesture Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()

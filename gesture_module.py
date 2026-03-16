import cv2
import time
import pyautogui
import mediapipe as mp

# Initialize mediapipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# Global gesture mode flag
gesture_mode = False


def run_gesture_control():
    """Run virtual mouse gesture control using webcam"""
    global gesture_mode
    gesture_mode = True  # ✅ ensure it's ON when this function runs

    print("[INFO] Gesture control activated.")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot access camera.")
        return

    hand_detector = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
    drawing_utils = mp.solutions.drawing_utils
    screen_width, screen_height = pyautogui.size()

    left_click_down = False
    drag_started = False
    right_click_down = False
    last_scroll_time = 0

    def get_pos(landmarks, idx, width, height):
        return int(landmarks[idx].x * width), int(landmarks[idx].y * height)

    while gesture_mode:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Frame not captured from camera.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hand_detector.process(rgb)
        hands = results.multi_hand_landmarks

        if hands:
            for hand in hands:
                drawing_utils.draw_landmarks(frame, hand)
                lm = hand.landmark

                # Get key coordinates
                index_x, index_y = get_pos(lm, 8, w, h)
                thumb_x, thumb_y = get_pos(lm, 4, w, h)
                middle_x, middle_y = get_pos(lm, 12, w, h)
                ring_tip_x, ring_tip_y = get_pos(lm, 16, w, h)
                ring_dip_x, ring_dip_y = get_pos(lm, 15, w, h)

                # Cursor movement
                pyautogui.moveTo(screen_width / w * index_x, screen_height / h * index_y)

                # Distance calculations
                dist_index_thumb = abs(index_x - thumb_x) + abs(index_y - thumb_y)
                dist_middle_thumb = abs(middle_x - thumb_x) + abs(middle_y - thumb_y)
                dist_ringtip_thumb = abs(ring_tip_x - thumb_x) + abs(ring_tip_y - thumb_y)
                dist_ringdip_thumb = abs(ring_dip_x - thumb_x) + abs(ring_dip_y - thumb_y)

                now = time.time()

                # Left click with pinch (index + thumb)
                if dist_index_thumb < 30:
                    if not left_click_down and not drag_started:
                        pyautogui.click(button='left')
                        left_click_down = True
                        cv2.putText(frame, "Left Click", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        time.sleep(0.25)
                else:
                    left_click_down = False

                # Drag with pinch hold (index + thumb)
                if dist_index_thumb < 30:
                    if not drag_started:
                        pyautogui.mouseDown(button='left')
                        drag_started = True
                        cv2.putText(frame, "Drag Start", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                else:
                    if drag_started:
                        pyautogui.mouseUp(button='left')
                        drag_started = False
                        cv2.putText(frame, "Drag End", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                # Right click with pinch (middle + thumb)
                if dist_middle_thumb < 30:
                    if not right_click_down:
                        pyautogui.click(button='right')
                        right_click_down = True
                        cv2.putText(frame, "Right Click", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
                        time.sleep(0.25)
                else:
                    right_click_down = False

                # Scroll gestures
                if now - last_scroll_time > 0.3:
                    if dist_ringtip_thumb < 30:
                        pyautogui.scroll(60)
                        last_scroll_time = now
                        cv2.putText(frame, "Scroll Up", (50, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                    elif dist_ringdip_thumb < 30:
                        pyautogui.scroll(-60)
                        last_scroll_time = now
                        cv2.putText(frame, "Scroll Down", (50, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Virtual Mouse - Gesture Control", frame)

        # Exit conditions
        if cv2.waitKey(1) & 0xFF == 27:  # ESC key
            print("[INFO] Gesture control stopped manually.")
            break

    cap.release()
    cv2.destroyAllWindows()
    gesture_mode = False
    print("[INFO] Gesture control deactivated.")
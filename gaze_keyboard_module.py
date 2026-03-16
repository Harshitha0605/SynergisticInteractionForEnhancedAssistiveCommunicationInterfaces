import cv2
import numpy as np
import mediapipe as mp
import time
import threading
from nlp_module import get_ngram_predictions
from tts_module import sofiaResponse
from utils import perform_search

gaze_active = False


def stop_gaze():
    """Stop the gaze keyboard gracefully."""
    global gaze_active
    gaze_active = False

def run_gaze_keyboard():
    WIDTH, HEIGHT = 1280, 850
    KEY_WIDTH, KEY_HEIGHT = 85, 85
    DWELL_TIME_SECONDS = 1.3
    SMOOTH_WINDOW = 10
    MAX_PREDICTIONS = 5

    keys = [
        list("1234567890"),
        list("QWERTYUIOP"),
        list("ASDFGHJKL"),
        [",", "Z", "X", "C", "V", "B", "N", "M", ".", "<", " "]
    ]
    platforms = ["Google", "YouTube", "Instagram"]

    max_cols = max(len(row) for row in keys)
    keyboard_width = max_cols * KEY_WIDTH
    keyboard_height = len(keys) * KEY_HEIGHT
    X_OFFSET = (WIDTH - keyboard_width) // 2
    Y_OFFSET = 120

    platform_btn_width = 140
    platform_btn_height = 50
    platform_y = Y_OFFSET - platform_btn_height - 30
    platform_x_start = X_OFFSET

    erase_x = X_OFFSET + keyboard_width + 20
    base_y = Y_OFFSET + keyboard_height - KEY_HEIGHT
    submit_google_y = base_y + KEY_HEIGHT + 15
    submit_yt_y = base_y + 2 * KEY_HEIGHT + 35

    def draw_platform_buttons(img, selected_platform):
        for idx, platform in enumerate(platforms):
            x = platform_x_start + idx * (platform_btn_width + 20)
            y = platform_y
            is_selected = (platform == selected_platform)
            color = (60, 180, 60) if is_selected else (80, 80, 80)
            thickness = -1 if is_selected else 2
            cv2.rectangle(img, (x, y), (x + platform_btn_width, y + platform_btn_height), color, thickness)
            text_color = (255, 255, 255) if is_selected else (180, 180, 180)
            cv2.putText(img, platform, (x + 10, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)

    def draw_keyboard(img, highlight_key=None, dwell_progress=0, predictions=None, pred_highlight_idx=None,
                      speak_active=False, typed_text="", predict_active=False,
                      selected_platform="Google", erase_highlight=False, submit_google_highlight=False,
                      submit_yt_highlight=False):
        draw_platform_buttons(img, selected_platform)
        for i, row in enumerate(keys):
            for j, key in enumerate(row):
                x = X_OFFSET + j * KEY_WIDTH
                y = Y_OFFSET + i * KEY_HEIGHT
                color = (255, 255, 255)
                thickness = 2
                if highlight_key == (i, j):
                    color = (0, 255, 0)
                    thickness = 4
                    if dwell_progress > 0:
                        center = (x + KEY_WIDTH // 2, y + KEY_HEIGHT // 2)
                        angle = int(360 * dwell_progress)
                        cv2.ellipse(img, center, (32, 32), 0, 0, angle, (0, 170, 255), 6, cv2.LINE_AA)
                label = "SPACE" if key == ' ' else "BACK" if key == '<' else key
                cv2.rectangle(img, (x, y), (x + KEY_WIDTH, y + KEY_HEIGHT), color, thickness)
                cv2.putText(img, label, (x + 12, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)

        er_color = (60, 60, 200) if erase_highlight else (120, 120, 230)
        cv2.rectangle(img, (erase_x, base_y), (erase_x + KEY_WIDTH, base_y + KEY_HEIGHT), er_color, -1)
        cv2.putText(img, "ERASE", (erase_x + 10, base_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

        sub_google_color = (60, 180, 180) if submit_google_highlight else (120, 230, 230)
        cv2.rectangle(img, (erase_x, submit_google_y), (erase_x + KEY_WIDTH, submit_google_y + KEY_HEIGHT), sub_google_color, -1)
        cv2.putText(img, "GOOGLE", (erase_x + 8, submit_google_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

        sub_yt_color = (180, 60, 180) if submit_yt_highlight else (230, 120, 230)
        cv2.rectangle(img, (erase_x, submit_yt_y), (erase_x + KEY_WIDTH, submit_yt_y + KEY_HEIGHT), sub_yt_color, -1)
        cv2.putText(img, "YT", (erase_x + 30, submit_yt_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

        cv2.rectangle(img, (X_OFFSET, Y_OFFSET - 80),
                      (X_OFFSET + keyboard_width, Y_OFFSET - 15), (30, 30, 30), -1)
        display_text = typed_text if len(typed_text) < 80 else typed_text[-80:]
        cv2.putText(img, display_text, (X_OFFSET + 10, Y_OFFSET - 35), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 0), 3)

        base_pred_y = Y_OFFSET + keyboard_height + 25
        pred_slot_width = keyboard_width // (MAX_PREDICTIONS + 2)

        for idx in range(MAX_PREDICTIONS):
            x = X_OFFSET + idx * pred_slot_width
            y = base_pred_y
            w = pred_slot_width - 10
            h = 60
            col = (255, 220, 80) if pred_highlight_idx == idx else (170, 170, 80)
            word = predictions[idx] if predictions and idx < len(predictions) else ""
            cv2.rectangle(img, (x, y), (x + w, y + h), col, -1 if pred_highlight_idx == idx else 2)
            cv2.putText(img, word, (x + 15, y + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (50, 50, 50), 2)

        predict_x = X_OFFSET + MAX_PREDICTIONS * pred_slot_width
        color = (90, 200, 255) if predict_active else (150, 200, 250)
        w = pred_slot_width - 10
        cv2.rectangle(img, (predict_x, base_pred_y), (predict_x + w, base_pred_y + 60), color, -1 if predict_active else 2)
        cv2.putText(img, "PREDICT", (predict_x + 10, base_pred_y + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (50, 50, 50), 2)

        speak_x = X_OFFSET + (MAX_PREDICTIONS + 1) * pred_slot_width
        color = (90, 255, 90) if speak_active else (150, 255, 160)
        cv2.rectangle(img, (speak_x, base_pred_y), (speak_x + w, base_pred_y + 60), color, -1 if speak_active else 2)
        cv2.putText(img, "SPEAK", (speak_x + 10, base_pred_y + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (50, 50, 50), 2)

    def get_key_by_pos(x, y):
        col = (x - X_OFFSET) // KEY_WIDTH
        row = (y - Y_OFFSET) // KEY_HEIGHT
        if 0 <= row < len(keys) and 0 <= col < len(keys[row]):
            return int(row), int(col)
        return None

    def get_pred_by_pos(x, y):
        base = Y_OFFSET + keyboard_height + 25
        if not (base <= y <= base + 60):
            return None
        width = keyboard_width // (MAX_PREDICTIONS + 2) - 10
        for idx in range(MAX_PREDICTIONS):
            px = X_OFFSET + idx * (keyboard_width // (MAX_PREDICTIONS + 2))
            if px <= x <= px + width:
                return idx
        return None

    def in_predict_btn(x, y):
        base = Y_OFFSET + keyboard_height + 25
        px = X_OFFSET + MAX_PREDICTIONS * (keyboard_width // (MAX_PREDICTIONS + 2))
        w = keyboard_width // (MAX_PREDICTIONS + 2) - 10
        return base <= y <= base + 60 and px <= x <= px + w

    def in_speak_btn(x, y):
        base = Y_OFFSET + keyboard_height + 25
        px = X_OFFSET + (MAX_PREDICTIONS + 1) * (keyboard_width // (MAX_PREDICTIONS + 2))
        w = keyboard_width // (MAX_PREDICTIONS + 2) - 10
        return base <= y <= base + 60 and px <= x <= px + w

    def in_erase_btn(x, y):
        return erase_x <= x <= erase_x + KEY_WIDTH and base_y <= y <= base_y + KEY_HEIGHT

    def in_submit_google_btn(x, y):
        return erase_x <= x <= erase_x + KEY_WIDTH and submit_google_y <= y <= submit_google_y + KEY_HEIGHT

    def in_submit_yt_btn(x, y):
        return erase_x <= x <= erase_x + KEY_WIDTH and submit_yt_y <= y <= submit_yt_y + KEY_HEIGHT

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
    iris_lm = 468

    cap = cv2.VideoCapture(0)
    smoothed_gaze = []
    last_target = None
    dwell_start_time = None
    selected_text = ""
    dwell_progress = 0
    predictions = ["", "", "", "", ""]
    last_predictions_input = ""
    in_pred_mode = False
    pred_idx = None
    predict_active = False
    speak_active = False
    selected_platform = platforms[0]

    print("Gaze Keyboard running. Hold your gaze to select. ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        gaze_xy = None
        target_type = None
        target = None

        if results.multi_face_landmarks:
            face = results.multi_face_landmarks[0]
            try:
                iris = face.landmark[iris_lm]
                gaze_x = int(iris.x * WIDTH)
                gaze_y = int(iris.y * HEIGHT)
                gaze_xy = (gaze_x, gaze_y)
                smoothed_gaze.append(gaze_xy)
                if len(smoothed_gaze) > SMOOTH_WINDOW:
                    smoothed_gaze.pop(0)
                avg_gaze = (int(np.mean([pt[0] for pt in smoothed_gaze])), int(np.mean([pt[1] for pt in smoothed_gaze])))
            except Exception:
                avg_gaze = None
        else:
            avg_gaze = None

        platform_hover = False
        erase_hover = False
        submit_google_hover = False
        submit_yt_hover = False

        if avg_gaze:
            cv2.circle(canvas, avg_gaze, 10, (0, 0, 255), -1)
            # platform
            ph = None
            for idx, platform in enumerate(platforms):
                px = platform_x_start + idx * (platform_btn_width + 20)
                py = platform_y
                if px <= avg_gaze[0] <= px + platform_btn_width and py <= avg_gaze[1] <= py + platform_btn_height:
                    ph = platform
                    break
            if ph:
                target_type, target = 'platform', ph
                platform_hover = True
            else:
                kpos = get_key_by_pos(*avg_gaze)
                pidx = get_pred_by_pos(*avg_gaze)
                pbtn = in_predict_btn(*avg_gaze)
                sbtn = in_speak_btn(*avg_gaze)
                er_btn = in_erase_btn(*avg_gaze)
                sub_google_btn = in_submit_google_btn(*avg_gaze)
                sub_yt_btn = in_submit_yt_btn(*avg_gaze)

                if er_btn:
                    target_type, target = 'erase', None
                    erase_hover = True
                elif sub_google_btn:
                    target_type, target = 'submit_google', None
                    submit_google_hover = True
                elif sub_yt_btn:
                    target_type, target = 'submit_yt', None
                    submit_yt_hover = True
                elif in_pred_mode and pidx is not None:
                    target_type, target = 'pred', pidx
                elif pbtn:
                    target_type, target = 'predict', 0
                elif sbtn:
                    target_type, target = 'speak', 0
                elif kpos:
                    target_type, target = 'key', kpos
                else:
                    target_type, target = None, None

            if (target_type, target) == last_target:
                if dwell_start_time is None:
                    dwell_start_time = time.time()
                dwell_progress = min((time.time() - dwell_start_time) / DWELL_TIME_SECONDS, 1.0)
                if dwell_progress >= 1.0:
                    # perform action
                    if target_type == 'platform':
                        selected_platform = target
                        sofiaResponse(f"Selected platform {selected_platform}")
                    elif target_type == 'key':
                        row, col = target
                        sel_key = keys[row][col]
                        if sel_key == '<':
                            selected_text = selected_text[:-1]
                        elif sel_key == ' ':
                            selected_text += ' '
                            if selected_text.strip() != last_predictions_input:
                                predictions = get_ngram_predictions(selected_text.strip(), max_predictions=MAX_PREDICTIONS)
                                last_predictions_input = selected_text.strip()
                                in_pred_mode = True
                                pred_idx = None
                                predict_active = False
                        else:
                            selected_text += sel_key
                            in_pred_mode = False
                            predictions = ["", "", "", "", ""]
                            pred_idx = None
                            predict_active = False
                    elif target_type == 'pred':
                        if in_pred_mode and predictions and 0 <= target < len(predictions):
                            word_to_add = predictions[target]
                            if word_to_add:
                                selected_text = selected_text.rstrip() + " " + word_to_add + " "
                            in_pred_mode = False
                            predictions = ["", "", "", "", ""]
                            pred_idx = None
                            predict_active = False
                    elif target_type == 'predict':
                        if selected_text.strip() != last_predictions_input:
                            predictions = get_ngram_predictions(selected_text.strip(), max_predictions=MAX_PREDICTIONS)
                            last_predictions_input = selected_text.strip()
                            in_pred_mode = True
                            pred_idx = None
                            predict_active = True
                    elif target_type == 'speak':
                        if selected_text.strip():
                            threading.Thread(target=sofiaResponse, args=(selected_text,), daemon=True).start()
                        predict_active = False
                    elif target_type == 'erase':
                        selected_text = selected_text[:-1]
                    elif target_type == 'submit_google':
                        perform_search("Google", selected_text)
                        selected_text = ""
                        in_pred_mode = False
                        predictions = ["", "", "", "", ""]
                        pred_idx = None
                        predict_active = False
                    elif target_type == 'submit_yt':
                        perform_search("YouTube", selected_text)
                        selected_text = ""
                        in_pred_mode = False
                        predictions = ["", "", "", "", ""]
                        pred_idx = None
                        predict_active = False

                    dwell_start_time = None
                    dwell_progress = 0
                    last_target = None
            else:
                last_target = (target_type, target)
                dwell_start_time = time.time()
                dwell_progress = 0

        draw_keyboard(
            canvas,
            highlight_key=target if target_type == 'key' else None,
            dwell_progress=dwell_progress if target_type in ['key', 'pred', 'predict', 'speak', 'erase',
                                                            'submit_google', 'submit_yt', 'platform'] else 0,
            predictions=predictions,
            pred_highlight_idx=target if target_type == 'pred' else None,
            speak_active=target_type == 'speak',
            predict_active=target_type == 'predict',
            typed_text=selected_text,
            selected_platform=selected_platform,
            erase_highlight=erase_hover,
            submit_google_highlight=submit_google_hover,
            submit_yt_highlight=submit_yt_hover
        )

        cv2.putText(canvas, "Look and hold on keys, platform, predictions, or buttons to select. ESC to exit.",
                    (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 255, 150), 2)

        cv2.imshow("Gaze Keyboard + Word Prediction + Speak + Platform Selector", canvas)
        k = cv2.waitKey(1)
        if k == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
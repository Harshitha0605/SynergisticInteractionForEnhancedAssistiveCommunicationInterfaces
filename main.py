#main.py
import sys
import threading
import re
import wikipedia
import datetime
import pywhatkit
import requests
from tts_module import sofiaResponse
from speech_module import myCommand, assistant
from gesture_module import run_gesture_control
from gaze_keyboard_module import run_gaze_keyboard
from nlp_module import get_ngram_predictions
from utils import perform_search

gesture_mode = False

if __name__ == "__main__":
    sofiaResponse("Hello! I am Sofia, your voice assistant.")
    try:
        # Optionally run gesture thread at start (comment/uncomment as needed)
        # gesture_thread = threading.Thread(target=run_gesture_control, daemon=True)
        # gesture_thread.start()

        while True:
            cmd = myCommand()
            assistant(cmd)
    except KeyboardInterrupt:
        print("\n[INFO] Exiting...")
        sys.exit()
import re
import sys
import datetime
import wikipedia
import requests
import threading
import webbrowser
import speech_recognition as sr
from tts_module import sofiaResponse
from nlp_module import get_ngram_predictions
from gesture_module import run_gesture_control
from gaze_keyboard_module import run_gaze_keyboard
from utils import perform_search

gesture_mode = False

def myCommand():
    """Capture voice command"""
    r = sr.Recognizer()
    r.energy_threshold = 300
    r.pause_threshold = 0.8
    print("🎤 Listening... (adjusting for ambient noise)")
    try:
        with sr.Microphone() as source:
            r.adjust_for_ambient_noise(source, duration=1)
            audio = r.listen(source, timeout=8, phrase_time_limit=6)
        query = r.recognize_google(audio).lower()
        print(f"🗣 You said: {query}")
        return query
    except sr.UnknownValueError:
        sofiaResponse("Sorry, I could not understand you.")
        return ""
    except sr.RequestError:
        sofiaResponse("Speech service error.")
        return ""
    except Exception as e:
        sofiaResponse("Microphone error.")
        print(f"[Speech error]: {e}")
        return ""


def assistant(command):
    """Main assistant logic"""
    global gesture_mode
    if not command:
        return

    # -----------------------
    # ✅ Gesture Control
    # -----------------------
    if any(phrase in command for phrase in [
        "launch gesture", "start gesture", "gesture recognition", "gesture mode", "enable gesture"
    ]):
        if not gesture_mode:
            gesture_mode = True
            sofiaResponse("Starting gesture recognition now.")
            threading.Thread(target=run_gesture_control, daemon=True).start()
        else:
            sofiaResponse("Gesture recognition already running.")

    elif any(phrase in command for phrase in [
        "stop gesture", "disable gesture", "exit gesture", "close gesture"
    ]):
        gesture_mode = False
        sofiaResponse("Stopped gesture recognition.")

    # -----------------------
    # ✅ Gaze Keyboard
    # -----------------------
    elif any(phrase in command for phrase in [
        "start keyboard", "launch gaze", "start gaze", "open gaze keyboard", "enable gaze mode"
    ]):
        sofiaResponse("Launching gaze-based keyboard interface.")
        threading.Thread(target=run_gaze_keyboard, daemon=True).start()

    # -----------------------
    # ✅ Play song on YouTube
    # -----------------------
    elif 'play' in command:
        import pywhatkit  # lazy import
        song = command.replace('play', '').strip()
        sofiaResponse('Playing ' + song)
        try:
            pywhatkit.playonyt(song)
        except Exception as e:
            sofiaResponse("Unable to open YouTube.")
            print(f"[pywhatkit error]: {e}")


    elif 'i love'  in command:
        sofiaResponse("Love you too")
    # -----------------------
    # ✅ Time
    # -----------------------
    elif 'time' in command:
        time_now = datetime.datetime.now().strftime('%I:%M %p')
        sofiaResponse('Current time is ' + time_now)

    # -----------------------
    # ✅ Wikipedia
    # -----------------------
    elif 'who is' in command:
        try:
            person = command.replace('who is', '').strip()
            info = wikipedia.summary(person, 1)
            sofiaResponse(info)
        except Exception:
            sofiaResponse("Sorry, I couldn't find information about that.")

    # -----------------------
    # ✅ Joke
    # -----------------------
    elif 'joke' in command:
        try:
            res = requests.get('https://icanhazdadjoke.com/', headers={"Accept": "application/json"})
            sofiaResponse(res.json()['joke'] if res.ok else 'No jokes right now.')
        except Exception:
            sofiaResponse('No jokes right now.')

    # -----------------------
    # ✅ Open websites
    # -----------------------
    elif 'open' in command:
        reg_ex = re.search('open (.+)', command)
        if reg_ex:
            domain = reg_ex.group(1).strip()
            try:
                webbrowser.open(f'https://www.{domain}.com')
                sofiaResponse(f'Opening {domain}')
            except Exception:
                sofiaResponse('Unable to open that site.')
        else:
            sofiaResponse("Please specify a website to open.")

    # -----------------------
    # ✅ Shutdown
    # -----------------------
    elif any(phrase in command for phrase in ["shutdown", "exit", "quit", "close sofia"]):
        sofiaResponse("Bye sir! Shutting down all modules.")
        gesture_mode = False
        sys.exit()

    # -----------------------
    # ✅ Default Fallback
    # -----------------------
    else:
        suggestions = get_ngram_predictions(command)
        sofiaResponse("Suggestions: " + ", ".join(suggestions))
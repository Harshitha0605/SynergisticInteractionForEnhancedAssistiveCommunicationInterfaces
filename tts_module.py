import pyttsx3
import queue
import threading
import time

# ================================
# 🔊 Initialize TTS Engine
# ================================
engine = pyttsx3.init()

engine.setProperty('rate', 175)
engine.setProperty('volume', 1.0)

voices = engine.getProperty('voices')
engine.setProperty('voice', voices[1].id)  # female voice

# ================================
# 🧵 Thread-safe Queue
# ================================
tts_queue = queue.Queue()

def tts_worker():
    """Dedicated TTS worker (runs forever)."""
    while True:
        text = tts_queue.get()
        if text is None:
            break  # clean shutdown
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"[TTS ERROR]: {e}")
        tts_queue.task_done()

# ================================
# ▶ Start Worker Thread (NON-daemon)
# ================================
tts_thread = threading.Thread(target=tts_worker)
tts_thread.start()

# ================================
# 🎙 Public API
# ================================
def sofiaResponse(text):
    """Safe TTS call from anywhere."""
    print(f"[SOFIA]: {text}")
    tts_queue.put(text)


def stop_tts():
    """Graceful shutdown."""
    tts_queue.put(None)
    tts_thread.join()

import os
from collections import defaultdict, Counter
import nltk

# ================================
# 🔸 NLTK Setup
# ================================
# download quietly if missing
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
def simple_tokenize_keep_words(text):
    # returns lowercase alpha tokens (removes punctuation tokens)
    tokens = []
    for w in nltk.word_tokenize(text):
        w = w.lower()
        if any(c.isalpha() for c in w):
            tokens.append(w)
    return tokens


# Load corpus: prefer corpus.txt if present, else small fallback
corpus_text = ""
if os.path.exists("corpus.txt"):
    try:
        with open("corpus.txt", "r", encoding="utf-8") as f:
            corpus_text = f.read()
    except Exception as e:
        print(f"[ERROR] reading corpus.txt: {e}")

if not corpus_text:
    corpus_text = """
    Hello, this is a sample dataset for predictive typing and voice assistant. 
    Hello, how are you doing today? Please open YouTube and Google Chrome. 
    Gesture control and speech recognition integration. Good morning Sofia, how are you? 
    Play some relaxing music and the latest song on YouTube. Open Notepad and create a new file.
    Launch gesture recognition and gaze tracking system. Activate speech mode and switch to text input.
    Open calculator and compute two plus two. What’s the time now? Tell me the current weather.
    Who is the president of India? Explain artificial intelligence in simple words. How do neural networks work? 
    Turn on dark mode, increase system volume, mute the microphone, and reduce background noise. Show my recent projects, open Microsoft Word, start Visual Studio Code, launch Chrome, and open Google. 
    Search for the latest AI news. What is machine learning and explain deep learning basics. Play a motivational song, pause or stop music, resume playback, play next or previous track. Shutdown or restart the system, lock the screen, take a screenshot, open downloads folder, show recent photos, tell me a joke, translate hello to Spanish, explain computer vision, enable gesture-based typing, and start recording my voice. Convert speech to text and analyze my emotion. Detect my face and track my eyes using the webcam. Turn off camera and enable microphone access. Send an email to my friend, compose a message saying I will be late, remind me to study at eight pm, set an alarm for tomorrow morning, and tell me today’s date. Open WhatsApp Web, Instagram, or Spotify and play my playlist. Turn on Bluetooth, connect or disconnect WiFi, show system information, open Task Manager, increase or decrease brightness, minimize all windows, maximize the current one, open settings, enable developer mode, and explain artificial general intelligence. Define natural language processing and describe ways to improve AI accuracy. What are the types of machine learning and the difference between supervised and unsupervised learning? Start Python interpreter, run my main file, save the current project, and close all tabs. Hello Sofia, I am back. Good evening, how are you? Hey Sofia, tell me a fun fact. Sofia, open the browser, play my favorite song, turn on gesture control, activate eye tracking, enable gaze-based typing, and disable them when not needed. What can you do, Sofia? Who created you? Introduce yourself and tell me your name. Thank you, Sofia, good job. Exit the program, quit application, stop all actions, pause or resume detection, run diagnostics, analyze performance, open terminal, run system check, record audio input, analyze voice tone, generate response text, summarize recent conversation, and give a brief summary. Predict the next word, suggest possible words, recommend an emoji, correct spelling errors, translate to English, summarize a paragraph, analyze sentiment, and detect emotion. Open PowerPoint, create a new slide, open Excel sheet, calculate total sales, and plot a graph. Launch Streamlit app, start Flask server, display dashboard, connect to IoT devices, show sensor data, update temperature readings, and analyze humidity levels. Turn on the fan, turn off the light, increase or decrease AC temperature, play YouTube videos about AI innovations, and open Google to search for deep learning research papers. Tell me something interesting, Sofia. Show my notifications, check battery status, enable power-saving mode, turn on or off airplane mode, show connected devices, list available networks, read unread messages, send replies, delete old files, clear cache, optimize memory, run disk cleanup, scan for viruses, update software, and install the latest version. Open Control Panel, adjust screen resolution, activate Bluetooth speaker, connect wireless earbuds, record screen, start or stop screen capture, open camera, take a selfie, record a short video, and save it to the gallery. Analyze my expression, predict my mood, tell me tomorrow’s weather, and if it will rain today. Give me news headlines, tell me about new technologies, explain quantum computing, simplify reinforcement learning, and describe transfer learning. Open Google Maps, show nearby restaurants, find the shortest route, start or stop navigation, send location to a contact, and zoom in or out of the map.
    """

tokens = simple_tokenize_keep_words(corpus_text)
print(f"[INFO] Corpus tokens: {len(tokens)}")

# Build n-gram counts
trigram_freq = defaultdict(Counter)    # key: (w1, w2) => Counter of w3
bigram_freq = defaultdict(Counter)     # key: w1 => Counter of w2
unigram_freq = Counter(tokens)

for i in range(len(tokens) - 2):
    trigram_freq[(tokens[i], tokens[i + 1])][tokens[i + 2]] += 1
for i in range(len(tokens) - 1):
    bigram_freq[tokens[i]][tokens[i + 1]] += 1

total_unigrams = sum(unigram_freq.values())


def get_ngram_predictions(context, max_predictions=5):
    """
    Return up to max_predictions suggestions given context string.
    Strategy:
      1) Use trigram (last two words) if possible (sorted by count)
      2) Else use bigram (last word)
      3) Else fallback to top unigrams
    Removes duplicates and preserves rank.
    """
    words = simple_tokenize_keep_words(context.strip())
    suggestions = []

    # trigram
    if len(words) >= 2:
        bigram = (words[-2], words[-1])
        if bigram in trigram_freq and trigram_freq[bigram]:
            for w, _ in trigram_freq[bigram].most_common(max_predictions):
                if w not in suggestions:
                    suggestions.append(w)
            if len(suggestions) >= max_predictions:
                print(f"[PRED] trigram {bigram} -> {suggestions[:max_predictions]}")
                return suggestions[:max_predictions]

    # bigram
    if len(words) >= 1:
        last = words[-1]
        if last in bigram_freq and bigram_freq[last]:
            for w, _ in bigram_freq[last].most_common(max_predictions):
                if w not in suggestions:
                    suggestions.append(w)
            if len(suggestions) >= max_predictions:
                print(f"[PRED] bigram {last} -> {suggestions[:max_predictions]}")
                return suggestions[:max_predictions]

    # unigram fallback
    for w, _ in unigram_freq.most_common(50):
        if w not in suggestions:
            suggestions.append(w)
        if len(suggestions) >= max_predictions:
            break

    print(f"[PRED] fallback -> {suggestions[:max_predictions]}")
    return suggestions[:max_predictions]
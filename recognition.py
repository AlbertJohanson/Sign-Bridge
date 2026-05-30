"""Reusable sign-recognition logic shared by the CLI script and the GUI.

This module holds only pure / side-effect-free helpers (plus `speak`). It does
NOT open a camera or start any loop on import, so it is safe to `import` from a
GUI. The original behaviour lives in `hand_recognition.py`.
"""

import os
import sys
import math
import subprocess

import numpy as np
import pandas as pd
import mediapipe as mp
from collections import Counter
from wordfreq import word_frequency


# ---------------------------------------------------------------------------
# Tunables (kept identical to hand_recognition.py)
# ---------------------------------------------------------------------------
SEGMENT_LANG = 'es'
MAX_WORD_LEN = 20
UNKNOWN_LOGP_PER_CHAR = math.log(1e-10)

GESTURES_PATH = os.path.join(os.path.dirname(__file__), 'gestures.csv')
K_NEIGHBORS = 5
MATCH_THRESHOLD = 0.35      # max normalized distance to accept a match
SMOOTHING_WINDOW = 7        # last N predictions used for majority vote
PAUSE_SECONDS = 3.0         # speak the built sentence after this long with no hand

# Camera + detection performance (tuned for low-power hardware, e.g. Raspberry Pi 4)
CAMERA_WIDTH = 640          # resolution requested from the webcam
CAMERA_HEIGHT = 480
PROCESS_WIDTH = 480         # frame is downscaled to this width before MediaPipe runs


# ---------------------------------------------------------------------------
# Text segmentation
# ---------------------------------------------------------------------------
def segment_text(text, lang=SEGMENT_LANG):
    """Split a run-on string like 'holaadam' into ['hola', 'adam'].

    Uses dynamic programming to find the segmentation with the highest
    total log-probability under the wordfreq corpus for `lang`.
    """
    text = text.lower()
    n = len(text)
    memo = {}

    def best_from(i):
        if i == n:
            return 0.0, []
        if i in memo:
            return memo[i]
        best_logp = -float('inf')
        best_words = [text[i:]]
        for j in range(i + 1, min(n, i + MAX_WORD_LEN) + 1):
            piece = text[i:j]
            freq = word_frequency(piece, lang)
            piece_logp = math.log(freq) if freq > 0 else UNKNOWN_LOGP_PER_CHAR * len(piece)
            rest_logp, rest_words = best_from(j)
            total = piece_logp + rest_logp
            if total > best_logp:
                best_logp = total
                best_words = [piece] + rest_words
        memo[i] = (best_logp, best_words)
        return memo[i]

    _, words = best_from(0)
    return words


def words_recognized(words, lang=SEGMENT_LANG):
    """True if at least one segmented word is a real dictionary word.

    Used to decide whether a built phrase counts as a success: a string of
    letters that maps to no known words (gibberish) is treated as a failure.
    """
    return any(word_frequency(w, lang) > 0 for w in words)


# ---------------------------------------------------------------------------
# Landmark features + gesture matching
# ---------------------------------------------------------------------------
def normalize_landmarks(points):
    """Translate to wrist origin and scale by max distance from wrist.

    points: (21, 2) array of (x, y).
    Returns a flat (42,) vector invariant to position and hand size.
    """
    pts = np.asarray(points, dtype=np.float32)
    pts = pts - pts[0]  # wrist as origin
    scale = np.linalg.norm(pts, axis=1).max()
    if scale > 0:
        pts = pts / scale
    return pts.flatten()


def load_gesture_db(path=GESTURES_PATH):
    if not os.path.exists(path):
        return None, None
    df = pd.read_csv(path)
    labels = df['gesture_name'].to_numpy()
    coords = df.drop(columns=['gesture_name']).to_numpy(dtype=np.float32)
    coords = coords.reshape(-1, 21, 2)
    features = np.stack([normalize_landmarks(row) for row in coords])
    return features, labels


def predict_gesture(feature, db_features, db_labels):
    if db_features is None or len(db_features) == 0:
        return None, None
    dists = np.linalg.norm(db_features - feature, axis=1)
    k = min(K_NEIGHBORS, len(dists))
    idx = np.argpartition(dists, k - 1)[:k]
    nearest_labels = db_labels[idx]
    nearest_dists = dists[idx]
    values, counts = np.unique(nearest_labels, return_counts=True)
    label = values[counts.argmax()]
    mean_dist = float(nearest_dists[nearest_labels == label].mean())
    if mean_dist > MATCH_THRESHOLD:
        return None, mean_dist
    return label, mean_dist


# ---------------------------------------------------------------------------
# MediaPipe helpers
# ---------------------------------------------------------------------------
def make_hands(max_num_hands=1, model_complexity=0,
               min_detection_confidence=0.7, min_tracking_confidence=0.5):
    """Create a fresh MediaPipe Hands instance (don't share across threads).

    Defaults are tuned for low-power hardware (Raspberry Pi 4): the lite model
    (`model_complexity=0`) is several times faster than the full model, and a
    single hand is all the recognizer ever uses, so detecting two wastes work.
    """
    return mp.solutions.hands.Hands(
        max_num_hands=max_num_hands,
        model_complexity=model_complexity,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )


HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS
draw_landmarks = mp.solutions.drawing_utils.draw_landmarks
DrawingSpec = mp.solutions.drawing_utils.DrawingSpec


# ---------------------------------------------------------------------------
# Text-to-speech (cross-platform, non-blocking)
# ---------------------------------------------------------------------------
_speech_proc = None


def speak(text):
    """Speak `text` aloud, interrupting any in-progress utterance."""
    global _speech_proc
    if _speech_proc is not None and _speech_proc.poll() is None:
        _speech_proc.terminate()
    if sys.platform == 'darwin':
        _speech_proc = subprocess.Popen(['say', '-v', 'Paulina', str(text)])
    elif sys.platform.startswith('linux'):
        _speech_proc = subprocess.Popen(['espeak', '-v', 'es', str(text)])
    else:
        _speech_proc = subprocess.Popen(
            ['powershell', '-Command',
             f'Add-Type -AssemblyName System.Speech; '
             f'(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("{text}")']
        )


__all__ = [
    'segment_text', 'words_recognized',
    'normalize_landmarks', 'load_gesture_db', 'predict_gesture',
    'make_hands', 'draw_landmarks', 'DrawingSpec', 'HAND_CONNECTIONS', 'speak',
    'GESTURES_PATH', 'K_NEIGHBORS', 'MATCH_THRESHOLD', 'SMOOTHING_WINDOW',
    'PAUSE_SECONDS', 'CAMERA_WIDTH', 'CAMERA_HEIGHT', 'PROCESS_WIDTH',
    'SEGMENT_LANG', 'Counter',
]

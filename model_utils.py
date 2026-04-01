import numpy as np
import collections
import cv2
import pickle
import os
import time

# ---- Load Keras model ----
import keras

MODEL_PATH         = "esp_model.keras"
LABEL_ENCODER_PATH = "label_encoder_esp.pkl"

def normalize_landmarks(lm: np.ndarray) -> np.ndarray:
    """
    Geometric normalization:
    - Center at wrist (landmark 0)
    - Scale by hand size (max distance)
    """
    lm = lm.reshape(21, 3)

    # ---- 1. Center at wrist ----
    wrist = lm[0]
    lm = lm - wrist

    # ---- 2. Scale normalization ----
    distances = np.linalg.norm(lm, axis=1)
    scale = distances.max()

    if scale > 1e-6:
        lm = lm / scale

    return lm.flatten()

print("[Model] Loading Keras model...")
model = keras.saving.load_model(MODEL_PATH)
print("[Model] Model loaded.")

print("[Model] Loading label encoder...")
with open(LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)
LABELS = list(label_encoder.classes_)
print(f"[Model] Labels ({len(LABELS)}): {LABELS}")

# ---- Settings ----
FRAME_BUFFER_SIZE    = 30
CONFIDENCE_THRESHOLD = 0.85   # % as float (0.85 = 85%)
STABILITY_COUNT      = 10     # Require 8 out of 10 recent frames to be the same
WORD_BUFFER_MAX      = 4

# ---- MediaPipe Tasks API (0.10.30+) ----
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

HAND_LANDMARKER_PATH = "hand_landmarker.task"

hand_options = HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.6,   # slightly stricter — fewer false detections
    min_hand_presence_confidence=0.6,    # add this — filters weak partial detections
    min_tracking_confidence=0.5          # harmless in IMAGE mode
)
hand_detector = HandLandmarker.create_from_options(hand_options)
print("[Model] MediaPipe hand detector ready.")

# ---- Buffers ----
frame_buffer        = collections.deque(maxlen=FRAME_BUFFER_SIZE)
word_buffer         = []            # confirmed words building the sentence
pred_history        = []            # recent predictions for stability check
last_landmarks      = []            # pixel coords of landmarks for overlay drawing
cooldown_until      = 0.0           # timestamp to pause prediction after confirmation
frames_without_hand = 0             # tracker to wipe buffer if hand is dropped

# ---- Pending word state (for Y/N confirmation) ----
pending_word = {"word": "", "conf": 0.0}   # shared dict so server.py can read it
latest_prediction = {"word": "...", "conf": 0.0} # shared dict so server.py can draw overlay without re-predicting


def extract_landmarks(image_bytes: bytes):
    """
    Returns:
      lm_array  : np.ndarray (63,) — normalized x,y,z for model
      px_coords : list of (px, py) tuples — pixel coords for drawing
      img_shape : (h, w) tuple
    """
    global last_landmarks

    nparr  = np.frombuffer(image_bytes, np.uint8)
    img    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        last_landmarks = []
        return np.zeros(63), [], (0, 0)

    h, w       = img.shape[:2]
    img_rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image   = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result     = hand_detector.detect(mp_image)

    lm_array  = np.zeros(63)
    px_coords = []

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        for i, lm in enumerate(hand):
            lm_array[i*3]   = lm.x
            lm_array[i*3+1] = lm.y
            lm_array[i*3+2] = lm.z
            px_coords.append((int(lm.x * w), int(lm.y * h)))

    last_landmarks = px_coords
    return lm_array, px_coords, (h, w)


def run_model(sequence: np.ndarray) -> tuple[str, float]:
    """Takes (30, 63) sequence, returns (word, confidence %)."""
    # DEBUG — remove after diagnosis
    print(f"[Debug] sequence shape: {sequence.shape}")
    print(f"[Debug] non-zero %: {(sequence != 0).mean()*100:.1f}%")
    mn, mx = sequence.min(), sequence.max()
    if mx - mn > 1e-8:
        sequence = (sequence - mn) / (mx - mn) * 2 - 1
    input_data  = sequence[np.newaxis].astype(np.float32)
    predictions = model.predict(input_data, verbose=0)[0]
    idx         = int(np.argmax(predictions))
    confidence  = float(predictions[idx]) * 100   # return as %
    word        = str(label_encoder.inverse_transform([idx])[0])
    return word, confidence


def process_frame(image_bytes: bytes) -> tuple[list[str] | None, str]:
    """
    Call per frame. Returns (words, status).
    Status values:
      'buffering'      — not enough frames yet
      'low_confidence' — model not sure
      'unstable'       — word keeps changing, not stable yet
      'pending'        — stable word ready, waiting for Y/N confirmation
      'accumulating'   — word confirmed, collecting next sign
      'ready'          — sentence complete (word_buffer full)
      'cooldown'       — waiting after y/n
    """
    global word_buffer, pred_history, cooldown_until, frames_without_hand

    if time.time() < cooldown_until:
        return None, 'cooldown'

    lm, px_coords, shape = extract_landmarks(image_bytes)

    # If no hand is detected, increment dropout counter
    if (lm != 0).sum() < 10:
        frames_without_hand += 1
        # If hand is missing for more than 5 frames (~150ms), user likely put their hand down.
        # Wipe the buffer so we don't accidentally merge two different signs!
        if frames_without_hand > 5:
            frame_buffer.clear()
            pred_history.clear()
        return None, 'no_hand'

    # Hand is detected, reset dropout counter
    frames_without_hand = 0

# 🔥 NEW: normalize landmarks BEFORE storing
    lm = normalize_landmarks(lm)
    frame_buffer.append(lm)

    if len(frame_buffer) < FRAME_BUFFER_SIZE:
        return None, 'buffering'

    sequence    = np.array(list(frame_buffer))
    word, conf  = run_model(sequence)

    # Export latest for drawing overlay instantly
    latest_prediction["word"] = word
    latest_prediction["conf"] = conf

    print(f"[Model] '{word}'  confidence={conf:.1f}%")

    if conf < CONFIDENCE_THRESHOLD * 100:
        pred_history.clear()
        return None, 'low_confidence'

    # Stability check — require majority an 8 out of 10 vote
    pred_history.append(word)
    if len(pred_history) > STABILITY_COUNT:
        pred_history.pop(0)

    if len(pred_history) < STABILITY_COUNT:
        return None, 'unstable'

    most_common_word, count = collections.Counter(pred_history).most_common(1)[0]
    print(f"[Vote] {dict(collections.Counter(pred_history))} → {most_common_word} ({count}/10)")
    if count < 8:
        return None, 'unstable'

    # Once stable, use the majority word instead of the latest single-frame jitter
    word = most_common_word

    # Stable prediction — set as pending for Y/N
    if pending_word["word"] != word:
        pending_word["word"] = word
        pending_word["conf"] = conf
        print(f"[Pending] '{word}' ({conf:.1f}%) — waiting for Y/N")

    return None, 'pending'


def confirm_word():
    """Call when user presses Y — adds pending word to sentence."""
    global word_buffer, cooldown_until
    word = pending_word["word"]
    if not word:
        return None

    # Avoid duplicate consecutive words
    if not word_buffer or word_buffer[-1] != word:
        word_buffer.append(word)
        print(f"[Confirmed] '{word}' — words so far: {word_buffer}")

    pending_word["word"] = ""
    pending_word["conf"] = 0.0
    pred_history.clear()
    frame_buffer.clear()
    # 1.5 second cooldown to allow user to drop hand and prepare for next sign without polluting buffer
    cooldown_until = time.time() + 1.5

    if len(word_buffer) >= WORD_BUFFER_MAX:
        words = word_buffer.copy()
        word_buffer.clear()
        return words   # sentence ready

    return None   # keep collecting


def skip_word():
    """Call when user presses N — discards pending word."""
    global cooldown_until
    print(f"[Skipped] '{pending_word['word']}'")
    pending_word["word"] = ""
    pending_word["conf"] = 0.0
    pred_history.clear()
    frame_buffer.clear()
    cooldown_until = time.time() + 1.0


def flush_word_buffer() -> list[str]:
    """Force-emit buffered words (timeout)."""
    global word_buffer
    words = word_buffer.copy()
    word_buffer.clear()
    return words
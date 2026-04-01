# ASL / ISL Sign Language Translator — Complete Project Summary

## 🧠 What This Project Does

This is a **real-time sign language translator** that:
1. Captures hand gestures using an **ESP32-S3 camera**
2. Sends frames over Wi-Fi to a **Python Flask server** on a PC
3. Detects hand landmarks using **MediaPipe**
4. Classifies the gesture using a **Keras LSTM model**
5. Builds a natural **English sentence** from recognized signs
6. Converts the sentence to **speech (WAV audio)**
7. Sends the audio back to the ESP32, which plays it through a **MAX98357A amplifier + speaker**

---

## 🔩 Hardware

| Component | Role |
|---|---|
| **ESP32-S3-EYE** | Captures camera frames, streams over Wi-Fi, plays audio |
| **OV3660 Camera** | Built into ESP32-S3-EYE, captures JPEG frames at QVGA (320×240) |
| **MAX98357A** | I2S digital audio amplifier — receives audio from ESP32 |
| **Speaker (4–8Ω, 2–3W)** | Outputs spoken sentence |

### ESP32 Pin Connections

**Amplifier (MAX98357A) wiring:**

| ESP32 GPIO | MAX98357A Pin | Signal |
|---|---|---|
| GPIO **2** | DIN | Audio Data |
| GPIO **41** | BCLK | Bit Clock |
| GPIO **42** | LRC | Word Select |
| 3.3V or 5V | VIN | Power |
| GND | GND | Ground |

**Speaker:** Connect `+` and `-` directly to MAX98357A output terminals.

---

## 📡 ESP32 Firmware (`esp32_main_1.ino`)

### What it does:
1. **Connects to Wi-Fi** (hotspot: `motoedgemanthan`)
2. **Sets up the OV3660 camera** — QVGA, JPEG quality 6, 3 frame buffers in PSRAM
3. **Sets up I2S** — 22050 Hz, 16-bit mono (for MAX98357A)
4. **Loops:** captures a JPEG frame → POSTs it to `http://<serverIP>:5000/predict`
5. **If the server responds with HTTP 200 + WAV audio** → plays it immediately via I2S
6. **If response is 204** → no audio, discards and continues

### Key settings:
- Frame rate: ~30fps (10ms delay per loop)
- HTTP Keep-Alive enabled (`http.setReuse(true)`) for fast persistent connections
- Audio sample rate: 22050 Hz (matches server output)

---

## 🖥️ Server (`server.py`) — Flask on Python

The brain of the system. Runs on your Windows PC on port **5000**.

### Routes:

| Route | Method | Purpose |
|---|---|---|
| `/predict` | POST | Receives frame from ESP32, runs AI, returns audio if ready |
| `/stream` | GET | MJPEG video stream (browser preview) |
| `/preview` | GET | Web UI to view stream + control word building |
| `/confirm` | POST | User presses Y — confirms pending word |
| `/skip` | POST | User presses N — discards pending word |
| `/clear` | POST | Resets all state |
| `/status` | GET | Returns current word buffer + sentence |
| `/config` | GET | Returns server IP/port for ESP32 |

### Background threads:

| Thread | Job |
|---|---|
| **AI Worker** | Runs MediaPipe + LSTM model on incoming frames |
| **Overlay Worker** | Draws landmarks, word, confidence, sentence onto frame |
| **Timeout Flusher** | If no sign seen for 8 seconds → auto-flushes buffer and builds sentence |
| **Audio Pre-warmer** | At startup, pre-generates WAV files for all known sentences |

### Frame flow in `/predict`:
```
ESP32 POST JPEG
       ↓
  Decode image
       ↓
  ┌──────────────┐   ┌─────────────────┐
  │  ai_queue    │   │  overlay_queue  │
  │ (AI Worker)  │   │ (Overlay Worker)│
  └──────────────┘   └─────────────────┘
       ↓                     ↓
  Run model            Draw annotated frame
       ↓                     ↓
  Update pending_word   Update latest_frame_bytes
       ↓
  Return 204 (fast) or 200 + WAV if audio is ready
```

---

## 🤖 AI Pipeline (`model_utils.py`)

### Step-by-step per frame:

1. **Decode JPEG** → OpenCV image
2. **Run MediaPipe HandLandmarker** → 21 landmarks (x, y, z) = 63 values
3. **Normalize landmarks:**
   - Center at wrist (landmark 0)
   - Scale by max hand distance → hand-size invariant
4. **Append to frame buffer** (rolling window of last **30 frames**)
5. **Once 30 frames collected → run LSTM model:**
   - Input: `(1, 30, 63)` tensor
   - Output: class probabilities over 20 signs
6. **Confidence threshold:** must be ≥ **85%** to proceed
7. **Stability check:** same word must appear in **8 out of last 10** predictions
8. **If stable → set as `pending_word`** (shown on preview UI)
9. **User presses Y → word confirmed** and added to `word_buffer`
10. **After 4 words OR 8s timeout → sentence is built**

### Cooldown system:
- 1.5 seconds after Y (confirm), 1.0 second after N (skip)
- Prevents the same sign being double-counted

---

## 🧠 ML Model (`esp_model.keras`)

### Architecture:
- Base: pre-trained **LSTM model** (`isl_20signs_final_keras`) trained on 20 ISL signs
- Fine-tuned on **ESP32 dataset** (`esp_dataset/`) using `train_model.py`

### Signs supported (20 total):
`bye, dad, drink, food, go, happy, hello, mom, no, now, please, sad, sick, thankyou, wait, water, where, who, why, yes`

### Training (`train_model.py`):
- Input data: `.npy` files (30-frame landmark sequences per sign)
- Normalization: per-frame wrist-centering + scale normalization
- **Augmentation (per sample × 9):**
  - Noise (×4): Gaussian jitter σ=0.03
  - Time warp (×2): speed ±20%
  - Rotation (×2): random ±10° in XY plane
- Fine-tunes first 3 LSTM layers (lr=0.0001, 60 epochs)
- Saves as `esp_model.keras` + `label_encoder_esp.pkl`

---

## 💬 Sentence Builder (`sentence_builder.py`)

Converts a list of recognized words into a natural English sentence.

### Priority order:

| Priority | Method | Example |
|---|---|---|
| 1 | **Exact template match** | `(water, please)` → `"Can I have water please"` |
| 2 | **Reversed 2-word match** | `(please, water)` → same |
| 3 | **Gemini 2.0 Flash** (online) | Any word combo → natural sentence |
| 4 | **Smart rule-based fallback** | Offline grammar rules |
| 5 | **Partial template match** | Longest matching prefix |
| 6 | **Single word fallback** | `(sick,)` → `"I am sick"` |

### Templates:
- **21 single-word templates** (e.g. `water` → `"I need water"`)
- **100+ two-word templates** (e.g. `(sick, help)` → `"I am sick and need help"`)

### Gemini integration:
- Model: **Gemini 2.0 Flash**
- Prompt: `"Signed words: X, Y. Make one simple English sentence. Max 8 words."`
- Falls back gracefully if API fails (no internet / quota)

---

## 🔊 Audio Pipeline (`audio_utils.py`)

1. Sentence string → **gTTS** (Google Text-to-Speech) → MP3
2. MP3 → **ffmpeg** → WAV (22050 Hz, mono, 16-bit)
3. WAV cached to `audio_cache/<sentence>.wav`
4. WAV bytes sent back to ESP32 in HTTP 200 response body
5. ESP32 skips 44-byte WAV header → streams raw PCM to MAX98357A via I2S

### Pre-warming:
At server startup, all known template sentences are pre-generated and cached so first playback has zero delay.

---

## 🖥️ Web Preview UI (`/preview`)

A dark-themed browser page at `http://<server_ip>:5000/preview`:

- **Live MJPEG stream** with landmark overlay, rotated 180°
- **Top bar**: current prediction + confidence %
- **Word buffer bar**: confirmed words so far
- **Sentence bar**: last spoken sentence (in green)
- **Controls:**

| Key | Button | Action |
|---|---|---|
| `Y` | ✅ Add Word | Confirms pending sign |
| `N` | ❌ Skip | Discards pending sign |
| `C` | 🗑 Clear | Resets all state |

---

## 📁 File Structure

```
ASL Project/
├── esp32_main_1/
│   └── esp32_main_1.ino       # ESP32 firmware
├── esp_dataset/               # Training data (.npy sequences per sign)
├── audio_cache/               # Pre-generated WAV files
├── server.py                  # Flask server (main entry point)
├── model_utils.py             # MediaPipe + LSTM inference pipeline
├── sentence_builder.py        # Word list → English sentence (+ Gemini)
├── audio_utils.py             # gTTS + ffmpeg audio generation
├── train_model.py             # Fine-tune LSTM on ESP32 dataset
├── record_data.py             # Data collection script
├── esp_model.keras            # Trained model (fine-tuned)
├── hand_landmarker.task       # MediaPipe model file
├── label_encoder_esp.pkl      # Sign label encoder
└── .env                       # GEMINI_API_KEY (secret)
```

---

## 🔄 End-to-End Flow (One Complete Translation)

```
1.  User makes a hand sign in front of ESP32 camera
2.  ESP32 captures JPEG frame (320×240, quality 6)
3.  HTTP POST to /predict on Flask server (Keep-Alive socket)
4.  Server: MediaPipe detects 21 hand landmarks
5.  Server: Normalize → append to 30-frame rolling buffer
6.  Server: After 30 frames, LSTM model classifies sign
7.  Server: Stability check (8/10 frames agree = stable)
8.  Server: Pending word shown on preview UI
9.  User presses Y on keyboard/browser to confirm
10. Word added to buffer (up to 4 words)
11. After 4 words OR 8s idle → sentence_builder runs
12. Template match / Gemini → natural English sentence
13. gTTS + ffmpeg → WAV audio generated (or served from cache)
14. On next ESP32 /predict → server returns WAV (HTTP 200)
15. ESP32 receives WAV → plays via I2S → MAX98357A → Speaker
16. Sentence also shown on the /preview web UI in green
```

---

## ⚙️ How to Run

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\activate

# 2. Start the server
python server.py

# 3. Flash ESP32 with esp32_main_1.ino (Arduino IDE)
#    Make sure WiFi ssid/password and serverIP match your network

# 4. Open browser preview
# http://<your-ip>:5000/preview
```

> **Key dependencies:** Flask, OpenCV, MediaPipe, Keras, gTTS, ffmpeg, google-genai, python-dotenv

# Smart ASL Translator: System Architecture & Data Flow

This document details the complete technical architecture, algorithms, and data flow of the ESP32-based Smart American Sign Language (ASL) Translator project.

## 1. High-Level System Architecture

The project employs an edge-client to local-server architecture, minimizing the processing burden on the ESP32 microcontroller while ensuring ultra-low latency for real-time video stream analysis.

```mermaid
graph TD
    A[ESP32 Camera Module] -->|HTTP POST Stream| B(Flask Server: /predict)
    B --> C{Async Queue}
    C --> D[AI Background Worker]
    D --> E[MediaPipe Hand Landmarker]
    E --> F[Normalization & Buffering]
    F --> G[LSTM Keras Model]
    G --> H[Stability & Majority Vote]
    H -->|Confirmed| I[Sentence Builder]
    I --> J[Text-to-Speech / Audio Cache]
    J -->|WAV binary payload| B
    B -->|HTTP 200 OK| A
    A --> K[I2S Audio Output]
```

## 2. Hardware Edge-Client (ESP32)

The ESP32 acts as the physical interface for both data generation (camera) and output (speaker).

- **Camera Configuration**: Captures images via an OV3660 sensor at QVGA resolution (320x240). Brightness, contrast, and specifically **sharpness** are aggressively tuned at the hardware register level to ensure high-fidelity edges for the AI.
- **Continuous HTTP Keep-Alive**: The most critical performance optimization on the ESP32 is the `HTTPClient` Keep-Alive (`http.setReuse(true)`). Instead of opening and closing a TCP socket for every frame (which reduces frame rates to <3 FPS), the ESP32 establishes a persistent HTTP tunnel, firing multipart JPEG frames at 15-30 FPS.
- **Audio Output**: The ESP32 parses the returning HTTP response. If a 200 OK containing binary WAV data is received, it pipes the payload via direct memory access (DMA) across the I2S protocol to the MAX98357A amplifier.

## 3. Asynchronous Server Pipeline

To prevent the heavy AI computation from bottlenecking the incoming video stream, `server.py` utilizes a decoupled multi-threaded design.

1. **Intake (`/predict`)**: Instantly accepts the JPEG bytes and places them into an isolated `queue.Queue`.
2. **AI Worker Thread**: Continuously pulls frames from the queue. This ensures the ESP32's HTTP POST request can be finalized (returning a 204 No Content) in roughly 2 milliseconds, maintaining the high upload frame rate while the server processes the image in the background.

## 4. MediaPipe Landmark Algorithm

When the AI worker pulls a frame, it passes it to Google's **MediaPipe Hand Landmarker**.

- MediaPipe utilizes a blazingly fast Single Shot Detector (SSD) optimized for mobile architectures to isolate the bounding box of a human hand.
- A secondary coordinate regressor infers 21 distinct 3D landmarks ($X, Y, Z$) representing the knuckles, joints, and fingertips.

> [!CAUTION]
> **The Raw Data Problem:** Raw MediaPipe coordinates are tightly bound to the camera's perspective. If the user moves closer to the lens, the coordinates expand. If the ESP32 is tilted, the coordinate plane tilts.

### The Normalization Algorithm
To solve perspective distortion, `model_utils.py` mathematically neutralizes the physical space before the data hits the LSTM model:
1. **Zero-Centering**: The Wrist (Landmark 0) is mathematically subtracted from all other 20 landmarks. This roots the hand at `(0,0,0)`, making the model completely invariant to where the hand is located within the frame.
2. **Scale Invariance**: The Euclidean distance to the furthest fingertip is calculated, and all coordinates are divided by this maximum radius. The hand is effectively bounded to a mathematical sphere of radius `1.0`, making the model completely invariant to the user's distance from the camera.

## 5. Sequence State Machine

ASL resides in *temporal motion*, not static images. The normalized coordinates are pushed into a rolling `deque` of size 30 (representing ~1 to 1.5 seconds of motion).

To prevent sequence corruption, standard rules are applied:
- **Hand Dropout Reset**: If MediaPipe loses line-of-sight on the hand for more than 5 frames (~150ms), the buffer is aggressively wiped. This prevents a "Frankenstein sequence" where the end of Sign A is mistakenly concatenated with the beginning of Sign B.
- **Cooldown Periods**: When a word is explicitly confirmed (Y) or skipped (N), a 1.5-second hard block is placed on the pipeline. This allows the user to lower their hand and rest without the buffer interpreting the "lowering motion" as a random ASL vocabulary word.

## 6. Training Algorithm: The LSTM Network

Once 30 valid, contiguous frames are collected, the resulting matrix of shape `(30, 63)` is fed into the Keras Model.

- **Temporal Scaling**: The entire 30-frame timeline is subjected to min-max scaling `[-1, 1]`. This normalizes the velocity and range of motion.
- **Long Short-Term Memory (LSTM)**: The core algorithm used for training is an RNN (Recurrent Neural Network) utilizing LSTM blocks. Unlike standard neural networks that only look at the current frame, LSTMs contain internal memory gates (Forget Gate, Input Gate, Output Gate cell states) that learn the chronological *relationships* between frames. It learns that a hand "moving up then opening" means something different than "open hand moving up".

### The Majority-Vote Stabilizer
Raw ML models are prone to jitter. If a user wiggles their finger, confidence might drop for a single frame.
Instead of requiring mathematically perfect consecutive identical predictions, the system logs the last 10 predictions. It applies a **Majority Vote algorithm**, requiring an 8-out-of-10 consensus before trusting a prediction. This elegantly ignores micro-stutters.

## 7. Natural Language Processing Pipeline

Once a sequence of words is confirmed (e.g., `["water", "please"]`), they are sent to `sentence_builder.py`.

1. **O(1) Hash Map Heuristics**: The system first checks a rigid, predefined dictionary of conversational templates. If the signed concepts match a known template (e.g., `(mom, sick)` -> *"Mom, I am sick"*), it resolves instantly. This uses zero API calls, operates locally, and guarantees 100% grammar accuracy for common phrases.
2. **Generative AI Fallback**: If the user signs a wildly unique combination, the system packages the raw vocabulary and queries **Google Gemini 2.0 Flash**. The prompt engineers Gemini into a strict syntax converter, instructed to construct a logical English sentence using *only* the provided core concepts without hallucinating facts.

## Summary Checklist
- [x] Hardware layer achieves continuous Keep-Alive multipart video streaming.
- [x] Software layer decouples network I/O from AI blocking via Queues.
- [x] Pre-processing layer neutralizes distance, location, and angle via vector normalization.
- [x] Safety layer drops bad sequences to protect sequence integrity.
- [x] ML Layer assesses 30-frame temporal movement using LSTMs.
- [x] NLP layer structures the final syntax for speech synthesis.

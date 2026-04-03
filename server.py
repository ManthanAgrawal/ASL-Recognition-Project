from flask import Flask, request, Response, jsonify
import numpy as np
import cv2
from model_utils import (process_frame, flush_word_buffer, confirm_word, skip_word,
                          frame_buffer, word_buffer, pending_word,
                          model, label_encoder, FRAME_BUFFER_SIZE, last_landmarks,
                          extract_landmarks) # Needed for landmarks endpoint
from sentence_builder import build_sentence, TEMPLATES
from audio_utils import text_to_wav_bytes, prewarm_cache
import threading
import time
import socket
import sys
import queue
sys.stdout.reconfigure(encoding='utf-8')
import model_utils   # so we can read last_landmarks live
 
app = Flask(__name__)
 
# ---- Predefined Sentences (must match ESP32 firmware SENTENCES[]) ----
PREDEFINED_SENTENCES = [
    "I need water",
    "I am hungry",
    "I am sick",
    "Please help me",
    "Thank you",
    "Hello",
    "Goodbye",
    "Please wait",
    "I want to go",
    "I need food and water",
]

# Pre-warm audio cache in background so it doesn't block the server at startup
threading.Thread(
    target=lambda: prewarm_cache(list(TEMPLATES.values()) + PREDEFINED_SENTENCES),
    daemon=True
).start()
 
# ---- Shared state ----
latest_frame_bytes = [None]
new_frame_event    = threading.Event()   # signals MJPEG generator a fresh frame is ready
latest_raw_frame   = [None]   # Added for data recording
last_sign_time     = time.time()
FLUSH_TIMEOUT      = 8.0
flush_lock         = threading.Lock()
pending_audio      = [None]
last_sentence      = [""]
 
# ---- Get reliable local IP ----
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"
 
SERVER_IP = get_local_ip()
 
 
# ---- Timeout flusher ----
def _timeout_flusher():
    global last_sign_time
    while True:
        time.sleep(0.5)
        if time.time() - last_sign_time > FLUSH_TIMEOUT:
            with flush_lock:
                words = flush_word_buffer()
                if words:
                    print(f"[Timeout flush] {words}")
                    sentence, source = build_sentence(words)
                    if sentence:
                        last_sentence[0] = sentence
                        pending_audio[0] = text_to_wav_bytes(sentence)
                        print(f"[Timeout flush] '{sentence}' ({source})")
            last_sign_time = time.time()
 
threading.Thread(target=_timeout_flusher, daemon=True).start()
 
 
# ---- Async queues ----
# Separate queues so AI and overlay rendering never block each other
ai_queue      = queue.Queue(maxsize=2)    # Keep AI queue tight; drop stale frames
overlay_queue = queue.Queue(maxsize=1)   # Always 1 — only the latest frame matters
 
def ai_worker():
    global last_sign_time
    while True:
        try:
            img_bytes = ai_queue.get()
            _, status = model_utils.process_frame(img_bytes)
            if status != 'no_hand':
                last_sign_time = time.time()
        except Exception as e:
            print(f"AI Worker Error: {e}")
 
threading.Thread(target=ai_worker, daemon=True).start()
 
 
def overlay_worker():
    """
    Builds the annotated MJPEG frame entirely in a background thread.
    The /predict route now returns 204 in ~1ms instead of waiting for cv2 work.
    """
    while True:
        try:
            frame = overlay_queue.get()
            h, w  = frame.shape[:2]
 
            overlay = cv2.rotate(frame, cv2.ROTATE_180)
 
            # Draw landmark dots — mirror coords since frame is rotated 180
            for (px, py) in model_utils.last_landmarks:
                mx = w - px
                my = h - py
                cv2.circle(overlay, (mx, my), 4, (0, 255, 0), -1)
 
            # Top bar
            cv2.rectangle(overlay, (0, 0), (w, 75), (0, 0, 0), -1)
 
            pw = pending_word.get("word", "")
            pc = pending_word.get("conf", 0.0)
 
            if pw:
                color = (0, 255, 255)
                cv2.putText(overlay, pw.upper(), (15, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3)
                cv2.putText(overlay, f"{pc:.0f}%", (w - 110, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 2)
            elif len(frame_buffer) == FRAME_BUFFER_SIZE:
                word  = model_utils.latest_prediction.get("word", "...")
                conf  = model_utils.latest_prediction.get("conf", 0.0)
                color = (0, 255, 0) if conf >= 75 else (0, 100, 255)
                cv2.putText(overlay, word.upper(), (15, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3)
                cv2.putText(overlay, f"{conf:.0f}%", (w - 110, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 2)
            else:
                cv2.putText(overlay, f"Buffering {len(frame_buffer)}/30", (15, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 2)
 
            # Hand indicator dot
            hand_on = len(model_utils.last_landmarks) > 0
            cv2.circle(overlay, (w - 20, 90), 10,
                       (0, 255, 0) if hand_on else (0, 0, 255), -1)
 
            # Word buffer bar
            if word_buffer:
                cv2.rectangle(overlay, (0, h - 55), (w, h - 25), (20, 20, 20), -1)
                cv2.putText(overlay, "Words: " + " + ".join(word_buffer),
                            (15, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
 
            # Last sentence bar
            if last_sentence[0]:
                cv2.rectangle(overlay, (0, h - 25), (w, h), (0, 40, 0), -1)
                cv2.putText(overlay, last_sentence[0][:55],
                            (10, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 150), 1)
 
            _, buf = cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 80])
            latest_frame_bytes[0] = buf.tobytes()
            new_frame_event.set()   # wake up the MJPEG generator immediately
 
        except Exception as e:
            print(f"Overlay Worker Error: {e}")
 
threading.Thread(target=overlay_worker, daemon=True).start()
 
 
# ---- Routes ----
@app.route('/')
def home():
    return "ISL Server Running"
 
 
@app.route('/config', methods=['GET'])
def config():
    return jsonify({
        "server_ip"  : SERVER_IP,
        "server_port": 5000,
        "predict_url": f"http://{SERVER_IP}:5000/predict",
        "audio_url"  : f"http://{SERVER_IP}:5000/predict",
    })
 
 
@app.route('/landmarks', methods=['GET'])
def landmarks():
    if latest_raw_frame[0] is None:
        return jsonify({"error": "no_frame"}), 204
 
    lm, _, _ = extract_landmarks(latest_raw_frame[0])
    return jsonify({"landmarks": lm.tolist()})
 
 
def _mjpeg_generator():
    boundary    = b"--frame\r\n"
    header_type = b"Content-Type: image/jpeg\r\n"
    idle_ms     = 0
    MIN_INTERVAL = 1.0 / 25   # cap at 25 fps
    last_sent    = 0.0

    while True:
        # Block until the overlay worker signals a new frame (or 3s timeout)
        signalled = new_frame_event.wait(timeout=3.0)
        new_frame_event.clear()

        if not signalled:
            # No frame for 3 s — count idle time, bail after 30 s of silence
            idle_ms += 3000
            if idle_ms > 30_000:
                break
            continue

        idle_ms = 0
        frame = latest_frame_bytes[0]
        if frame is None:
            continue

        # Enforce maximum frame rate
        now = time.monotonic()
        elapsed = now - last_sent
        if elapsed < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - elapsed)

        try:
            chunk = (
                boundary +
                header_type +
                b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n" +
                frame + b"\r\n"
            )
            yield chunk
            last_sent = time.monotonic()
        except Exception:
            break
 
 
@app.route('/stream')
def stream():
    return Response(
        _mjpeg_generator(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
 
 
@app.route('/predict', methods=['POST'])
def predict():
    global last_sign_time
 
    if 'image' in request.files:
        img_bytes = request.files['image'].read()
    else:
        img_bytes = request.get_data()
 
    if not img_bytes:
        return jsonify({"error": "No image received"}), 400
 
    # Store raw frame for dataset recording
    latest_raw_frame[0] = img_bytes
 
    # Decode once for the overlay queue — reuse the decoded frame
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400
 
    # ---- Dispatch to background workers (non-blocking) ----
    try:
        ai_queue.put_nowait(img_bytes)
    except queue.Full:
        pass  # Drop stale frame, keep streaming
 
    try:
        overlay_queue.put_nowait(frame)
    except queue.Full:
        pass  # Drop stale frame, latest_frame_bytes already has a recent one
 
    # ---- Check for pending audio ----
    with flush_lock:
        if pending_audio[0] is not None:
            wav = pending_audio[0]
            pending_audio[0] = None
            return Response(wav, status=200, mimetype='audio/wav',
                            headers={'Content-Length': str(len(wav))})
 
    # Returns in ~1ms — ESP32 Keep-Alive stays happy
    return Response(status=204)
 
 
@app.route('/confirm', methods=['POST'])
def confirm():
    global last_sign_time
    last_sign_time = time.time()
 
    with flush_lock:
        words = confirm_word()
        if words:
            sentence, source = build_sentence(words)
            print(f"[Server] Sentence ready: '{sentence}' ({source})")
            last_sentence[0] = sentence
            wav = text_to_wav_bytes(sentence)
            pending_audio[0] = wav
            return jsonify({"sentence": sentence, "source": source})
        return jsonify({"status": "word added", "words": word_buffer})
 
 
@app.route('/skip', methods=['POST'])
def skip():
    global last_sign_time
    last_sign_time = time.time()
    skip_word()
    return jsonify({"status": "skipped"})
 
 
@app.route('/clear', methods=['POST'])
def clear():
    global last_sign_time
    last_sign_time = time.time()
    with flush_lock:
        flush_word_buffer()
        last_sentence[0] = ""
        pending_word["word"] = ""
        pending_word["conf"] = 0.0
    return jsonify({"status": "cleared"})


@app.route('/play_predefined', methods=['GET'])
def play_predefined():
    """ESP32 Button 4: Play a predefined sentence by index."""
    idx = request.args.get('id', 0, type=int)
    if idx < 0 or idx >= len(PREDEFINED_SENTENCES):
        return jsonify({"error": f"invalid id {idx}"}), 400
    sentence = PREDEFINED_SENTENCES[idx]
    print(f"[Predefined] Playing #{idx}: '{sentence}'")
    last_sentence[0] = sentence
    wav = text_to_wav_bytes(sentence)
    return Response(
        wav,
        status=200,
        mimetype='audio/wav',
        headers={'Content-Length': str(len(wav))}
    )
 
 
@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        "status"       : "running",
        "pending_word" : pending_word.get("word", ""),
        "word_buffer"  : word_buffer,
        "last_sentence": last_sentence[0],
    })
 
 
@app.route('/test_sentence', methods=['POST'])
def test_sentence():
    data     = request.get_json()
    words    = data.get("words", [])
    sentence, source = build_sentence(words)
    return jsonify({"sentence": sentence, "source": source})
 
 
@app.route('/preview')
def preview():
    """
    Stream-only live preview for laptop monitor.
    No words, no predictions — just the raw camera feed.
    """
    html = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ASL Translator — Camera Feed</title>
  <style>
    *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

    body {
      background: #0a0a0a;
      color: #fff;
      font-family: 'Segoe UI', Arial, sans-serif;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
    }

    header {
      width: 100%;
      padding: 10px 20px;
      display: flex;
      align-items: center;
      gap: 10px;
      border-bottom: 1px solid #1e1e1e;
    }

    .dot {
      width: 10px; height: 10px;
      border-radius: 50%;
      background: #22c55e;
      animation: pulse 1.5s ease-in-out infinite;
    }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50%       { opacity: 0.4; transform: scale(0.85); }
    }

    header span {
      font-size: 13px;
      letter-spacing: 2px;
      text-transform: uppercase;
      color: #555;
    }

    #stream-wrap {
      flex: 1;
      width: 100%;
      max-width: 760px;
      padding: 20px 16px 8px;
    }

    #feed {
      width: 100%;
      border-radius: 10px;
      border: 2px solid #1e1e1e;
      display: block;
      background: #111;
    }

    #stream-status {
      text-align: center;
      font-size: 12px;
      color: #ef4444;
      margin-top: 6px;
      min-height: 18px;
    }

    footer {
      font-size: 11px;
      color: #2e2e2e;
      padding: 12px;
      letter-spacing: 1px;
    }
  </style>
</head>
<body>
  <header>
    <div class="dot" id="live-dot"></div>
    <span>ASL Translator &mdash; Live Camera Feed</span>
  </header>

  <div id="stream-wrap">
    <img id="feed" src="/stream" onerror="onStreamError()" onload="onStreamOk()">
    <div id="stream-status"></div>
  </div>

  <footer>stream-only monitor &bull; no predictions shown &bull; use device buttons</footer>

<script>
  const dot    = document.getElementById("live-dot");
  const status = document.getElementById("stream-status");
  const feed   = document.getElementById("feed");

  function onStreamOk() {
    status.textContent = "";
    dot.style.background = "#22c55e";
  }

  function onStreamError() {
    status.textContent = "Stream lost — reconnecting in 5s...";
    dot.style.background = "#ef4444";
    setTimeout(() => {
      feed.src = "/stream?" + Date.now();
    }, 5000);
  }
</script>
</body>
</html>'''
    return Response(html.encode('utf-8', errors='xmlcharrefreplace'), mimetype='text/html; charset=utf-8')
 
 
@app.route('/latest_frame')
def latest_frame():
    if latest_frame_bytes[0] is None:
        return Response(status=204)
    return Response(latest_frame_bytes[0], mimetype='image/jpeg')
 
 
if __name__ == '__main__':
    print("\n" + "="*55)
    print("  ISL Sign Language Server — RUNNING")
    print(f"  Local IP  : {SERVER_IP}")
    print(f"  Port      : 5000")
    print(f"\n  ESP32 config URL : http://{SERVER_IP}:5000/config")
    print(f"  Preview          : http://{SERVER_IP}:5000/preview")
    print(f"  MJPEG stream     : http://{SERVER_IP}:5000/stream")
    print("="*55 + "\n")
 
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
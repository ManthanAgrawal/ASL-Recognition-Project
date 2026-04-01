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
 
# Pre-warm audio cache in background so it doesn't block the server at startup
threading.Thread(
    target=lambda: prewarm_cache(list(TEMPLATES.values())),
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
    html = '''<!DOCTYPE html>
<html>
<head>
  <title>ISL Translator</title>
  <style>
    * { margin:0; padding:0; box-sizing:border-box; }
    body { background:#111; color:#fff; font-family:Arial,sans-serif; }
    #feed { width:100%; max-width:700px; display:block; margin:0 auto; border-radius:6px; }
    #controls {
      max-width:700px; margin:12px auto;
      display:flex; gap:10px; justify-content:center; flex-wrap:wrap;
    }
    button {
      padding:14px 32px; font-size:20px; font-weight:bold;
      border:none; border-radius:8px; cursor:pointer;
    }
    #btn-y  { background:#00cc44; color:#fff; }
    #btn-n  { background:#cc2200; color:#fff; }
    #btn-c  { background:#555;    color:#fff; font-size:15px; padding:14px 20px; }
    #btn-y:active { background:#009933; }
    #btn-n:active { background:#991a00; }
    #info {
      max-width:700px; margin:10px auto;
      background:#1a1a1a; border-radius:8px; padding:12px 16px;
      font-size:15px; line-height:1.8;
    }
    .label { color:#888; font-size:12px; }
    #pending-word { color:#ffff00; font-size:22px; font-weight:bold; }
    #sentence     { color:#00ff99; font-size:18px; }
    #words        { color:#ffcc00; }
    #msg          { color:#aaa; font-size:13px; min-height:18px; }
    #stream-status { font-size:11px; color:#555; text-align:center; margin-top:4px; }
  </style>
</head>
<body>
 
  <img id="feed" src="/stream" onerror="onStreamError()" onload="onStreamOk()">
  <div id="stream-status">connecting to stream...</div>
 
  <div id="controls">
    <button id="btn-y" onclick="doConfirm()">&#x2705; Y &mdash; Add Word</button>
    <button id="btn-n" onclick="doSkip()">&#x274C; N &mdash; Skip</button>
    <button id="btn-c" onclick="doClear()">&#x1F5D1; Clear</button>
  </div>
  <div id="info">
    <div class="label">PENDING WORD</div>
    <div id="pending-word">&mdash;</div>
    <div class="label" style="margin-top:8px">WORDS SO FAR</div>
    <div id="words">&mdash;</div>
    <div class="label" style="margin-top:8px">LAST SENTENCE</div>
    <div id="sentence">&mdash;</div>
    <div id="msg"></div>
  </div>
 
<script>
  function onStreamOk()    { document.getElementById('stream-status').textContent = ''; }
  function onStreamError() {
    document.getElementById('stream-status').textContent = 'stream lost — retrying...';
    setTimeout(() => {
      const img = document.getElementById('feed');
      img.src = '/stream?' + Date.now();
    }, 5000);
  }
 
  setInterval(() => {
    fetch('/status').then(r=>r.json()).then(d => {
      document.getElementById('pending-word').textContent =
        d.pending_word ? d.pending_word.toUpperCase() + ' (confirm?)' : '\u2014';
      document.getElementById('words').textContent =
        d.word_buffer.length ? d.word_buffer.join(' + ') : '\u2014';
      document.getElementById('sentence').textContent =
        d.last_sentence || '\u2014';
    }).catch(()=>{});
  }, 300);
 
  function doConfirm() {
    fetch('/confirm', {method:'POST'}).then(r=>r.json()).then(d => {
      document.getElementById('msg').textContent =
        d.sentence ? '[Audio] Speaking: ' + d.sentence : '\u2705 Word added';
    });
  }
  function doSkip() {
    fetch('/skip', {method:'POST'}).then(()=>{
      document.getElementById('msg').textContent = '\u274C Skipped';
    });
  }
  function doClear() {
    fetch('/clear', {method:'POST'}).then(()=>{
      document.getElementById('msg').textContent = 'Cleared';
    });
  }
 
  document.addEventListener('keydown', e => {
    if (e.key === 'y' || e.key === 'Y') doConfirm();
    if (e.key === 'n' || e.key === 'N') doSkip();
    if (e.key === 'c' || e.key === 'C') doClear();
  });
</script>
</body>
</html>
'''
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
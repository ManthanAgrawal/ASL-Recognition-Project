from gtts import gTTS
import io
import os
import wave
import struct
import tempfile
import subprocess

CACHE_DIR = "audio_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def text_to_wav_bytes(text: str, use_cache: bool = True) -> bytes:
    cache_key  = text.lower().replace(" ", "_").replace("'", "").replace(",", "")
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.wav")

    if use_cache and os.path.exists(cache_path):
        print(f"[Audio] Cache hit: {cache_path}")
        with open(cache_path, "rb") as f:
            return f.read()

    print(f"[Audio] Generating: '{text}'")
    wav_bytes = _generate_wav(text)

    if use_cache:
        with open(cache_path, "wb") as f:
            f.write(wav_bytes)

    return wav_bytes


def _generate_wav(text: str) -> bytes:
    """gTTS -> save mp3 to temp file -> convert to wav using ffmpeg"""
    # Save MP3 to temp file
    mp3_path = tempfile.mktemp(suffix=".mp3")
    wav_path = tempfile.mktemp(suffix=".wav")

    try:
        tts = gTTS(text, lang='en', slow=False)
        tts.save(mp3_path)

        # Use ffmpeg to convert mp3 -> wav (22050Hz, mono, 16-bit)
        result = subprocess.run([
            "ffmpeg", "-y",
            "-i", mp3_path,
            "-ar", "22050",
            "-ac", "1",
            "-sample_fmt", "s16",
            wav_path
        ], capture_output=True)

        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()}")

        with open(wav_path, "rb") as f:
            return f.read() 

    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)
        if os.path.exists(wav_path):
            os.remove(wav_path)


def prewarm_cache(sentences: list[str]):
    print(f"[Audio] Pre-warming cache for {len(sentences)} sentences...")
    for s in sentences:
        try:
            text_to_wav_bytes(s, use_cache=True)
        except Exception as e:
            print(f"[Audio] Warning: could not pre-generate '{s}': {e}")
    n = len([f for f in os.listdir(CACHE_DIR) if f.endswith(".wav")])
    print(f"[Audio] Cache ready — {n} files in ./{CACHE_DIR}/")
import os
import time
import numpy as np
import requests

SERVER = "http://127.0.0.1:5000/landmarks"

SIGNS = [
    # The full 20 dictionary
    "hello", "thankyou", "yes", "no", "water",
    "food", "help", "mom", "where", "go",
    "bye", "dad", "drink", "happy", "now",
    "please", "sad", "sick", "wait", "who", "why"
]

SAMPLES = 20
FRAMES = 30

os.makedirs("esp_dataset", exist_ok=True)

for sign in SIGNS:
    path = f"esp_dataset/{sign}"
    os.makedirs(path, exist_ok=True)

    count = len(os.listdir(path))

    while count < SAMPLES:
        input(f"\n👉 Press ENTER and show '{sign}'")

        buffer = []
        print("Recording...")

        while len(buffer) < FRAMES:
            r = requests.get(SERVER)

            if r.status_code != 200:
                continue

            lm = np.array(r.json()["landmarks"])

            if np.count_nonzero(lm) < 10:
                continue

            # Prevent saving identical duplicate frames if we polled the server
            # before the ESP32 had a chance to upload a new physical frame
            if len(buffer) > 0 and np.array_equal(lm, buffer[-1]):
                # the ESP32 hasn't sent the next frame yet, wait briefly
                time.sleep(0.01)
                continue

            buffer.append(lm)
            time.sleep(0.02) # Faster polling rate for smoother motion capture

        np.save(f"{path}/{count}.npy", np.array(buffer))
        count += 1

        print(f"Saved {sign} {count}/{SAMPLES}")

print("DONE")
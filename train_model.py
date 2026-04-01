import os
import numpy as np
import pickle
import keras
from sklearn.model_selection import train_test_split

DATA_DIR = "esp_dataset"
ORIGINAL_MODEL_PATH = "isl_20signs_final_keras"
ORIGINAL_ENCODER_PATH = "label_encoder_20.pkl"

X, y = [], []

# ---------------- NORMALIZATION ----------------
def normalize_landmarks(lm: np.ndarray) -> np.ndarray:
    """Matches the live server's spatial normalization"""
    lm = lm.copy().reshape(21, 3)
    wrist = lm[0]
    lm = lm - wrist
    distances = np.linalg.norm(lm, axis=1)
    scale = distances.max()
    if scale > 1e-6:
        lm = lm / scale
    return lm.flatten()

def scale_sequence(seq: np.ndarray) -> np.ndarray:
    """Matches the live server's [-1, 1] temporal scaling"""
    seq = seq.copy()
    mn, mx = seq.min(), seq.max()
    if mx - mn > 1e-8:
        return (seq - mn) / (mx - mn) * 2 - 1
    return seq

# ---------------- NEW AUGMENTATIONS ----------------
def time_warp(seq, factor=None):
    """Speed up / slow down sequence"""
    if factor is None:
        factor = np.random.uniform(0.8, 1.2)

    n = seq.shape[0]
    indices = np.linspace(0, n - 1, int(n * factor))
    indices = np.clip(np.round(indices).astype(int), 0, n - 1)

    warped = seq[indices]

    # Pad or trim back to original length
    if len(warped) < n:
        warped = np.pad(warped, ((0, n - len(warped)), (0, 0)), mode='edge')

    return warped[:n]

def rotate_hand(seq, max_deg=10):
    """Rotate hand slightly in XY plane"""
    angle = np.random.uniform(-max_deg, max_deg) * np.pi / 180
    c, s = np.cos(angle), np.sin(angle)

    out = seq.copy().reshape(30, 21, 3)

    x = out[..., 0]
    y = out[..., 1]

    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y

    return out.reshape(30, 63)

# ---------------- LOAD ENCODER ----------------
print("Mapping labels using original encoder...")
with open(ORIGINAL_ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

valid_classes = set(le.classes_)

# ---------------- LOAD + AUGMENT DATA ----------------
print("Loading, Normalizing and Augmenting data...")

for label in os.listdir(DATA_DIR):
    if label not in valid_classes:
        print(f"Skipping folder '{label}' - not in original classes!")
        continue

    for file in os.listdir(os.path.join(DATA_DIR, label)):
        raw_seq = np.load(os.path.join(DATA_DIR, label, file))

        # Normalize frame-by-frame
        norm_seq = np.zeros_like(raw_seq)
        for i in range(raw_seq.shape[0]):
            if np.count_nonzero(raw_seq[i]) > 0:
                norm_seq[i] = normalize_landmarks(raw_seq[i])
            else:
                norm_seq[i] = raw_seq[i]

        # -------- ORIGINAL --------
        X.append(scale_sequence(norm_seq))
        y.append(label)

        # -------- NOISE AUGMENTATION --------
        for _ in range(4):
            noisy_seq = norm_seq + np.random.normal(0, 0.03, norm_seq.shape)
            X.append(scale_sequence(noisy_seq))
            y.append(label)

        # -------- TIME WARP --------
        for _ in range(2):
            warped = time_warp(norm_seq)
            X.append(scale_sequence(warped))
            y.append(label)

        # -------- ROTATION --------
        for _ in range(2):
            rotated = rotate_hand(norm_seq)
            X.append(scale_sequence(rotated))
            y.append(label)

# ---------------- DATA PREP ----------------
X = np.array(X)
print(f"Dataset expanded! Now training on {len(X)} sequences.")

y = le.transform(y)

with open("label_encoder_esp.pkl", "wb") as f:
    pickle.dump(le, f)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
)

# ---------------- MODEL ----------------
print(f"Loading original model from {ORIGINAL_MODEL_PATH}...")
model = keras.saving.load_model(ORIGINAL_MODEL_PATH)

print("Unfreezing base LSTM layers for fine-tuning...")
for layer in model.layers[:3]:
    layer.trainable = True

print("Compiling model...")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---------------- TRAIN ----------------
print("Training on augmented ESP dataset...")
model.fit(
    X_train, y_train,
    epochs=60,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# ---------------- SAVE ----------------
print("Saving updated model...")
model.save("esp_model.keras")

print("\n🎉 FINE-TUNED MODEL READY: 'esp_model.keras' 🎉")
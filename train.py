"""
train.py — Step 2: Build and train the LSTM model on preprocessed sequences.

Run:
    python train.py

Outputs (saved to models/):
    best_model.keras    — checkpoint saved whenever val_loss improves
    final_model.keras   — model state at end of training
    history.pkl         — dict of loss/accuracy curves for plotting
"""

import os
import sys
import pickle
import numpy as np

# Suppress TensorFlow info/warning noise
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, BatchNormalization,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, Callback,
)

from config import (
    DATA_DIR, MODEL_DIR,
    SEQUENCE_LENGTH,
    LSTM_UNITS_1, LSTM_UNITS_2, DENSE_UNITS, DROPOUT_RATE,
    BATCH_SIZE, EPOCHS, LEARNING_RATE,
    VALIDATION_SPLIT, EARLY_STOP_PATIENCE, LR_PATIENCE, LR_MIN,
)
from utils import load_pickle


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(n_vocab: int) -> Model:
    """
    Two-layer stacked LSTM with BatchNorm + Dropout regularisation.

    Architecture
    ------------
    Input  (SEQUENCE_LENGTH, 1)
    LSTM-1  → 256 units, return_sequences=True
    Dropout + BatchNorm
    LSTM-2  → 256 units
    Dropout + BatchNorm
    Dense   → 256 units, ReLU
    Dropout
    Dense   → n_vocab units, Softmax
    """
    inputs = Input(shape=(SEQUENCE_LENGTH, 1), name="note_sequence")

    x = LSTM(LSTM_UNITS_1, return_sequences=True, name="lstm_1")(inputs)
    x = Dropout(DROPOUT_RATE, name="drop_1")(x)
    x = BatchNormalization(name="bn_1")(x)

    x = LSTM(LSTM_UNITS_2, return_sequences=False, name="lstm_2")(x)
    x = Dropout(DROPOUT_RATE, name="drop_2")(x)
    x = BatchNormalization(name="bn_2")(x)

    x = Dense(DENSE_UNITS, activation="relu", name="dense_bottleneck")(x)
    x = Dropout(DROPOUT_RATE, name="drop_3")(x)

    outputs = Dense(n_vocab, activation="softmax", name="output")(x)

    model = Model(inputs, outputs, name="MelodiLSTM")
    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=LEARNING_RATE),
        metrics=["accuracy"],
    )
    return model


# ── Progress callback ─────────────────────────────────────────────────────────

class EpochLogger(Callback):
    """Prints a tidy one-liner per epoch instead of TF's default verbose output."""

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = float(self.model.optimizer.learning_rate)
        print(
            f"  Epoch {epoch + 1:>3}  "
            f"loss={logs.get('loss', 0):.4f}  "
            f"acc={logs.get('accuracy', 0):.4f}  "
            f"val_loss={logs.get('val_loss', 0):.4f}  "
            f"val_acc={logs.get('val_accuracy', 0):.4f}  "
            f"lr={lr:.2e}"
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 55)
    print("  STEP 2 — MODEL TRAINING")
    print("=" * 55)

    # ── Load data ──
    print("\n[1/4] Loading preprocessed data…")
    try:
        note_to_int = load_pickle("note_to_int.pkl")
        raw_seqs    = load_pickle("raw_input.pkl")
    except FileNotFoundError as e:
        sys.exit(f"\nERROR: {e}")

    n_vocab = len(note_to_int)

    X_path = os.path.join(DATA_DIR, "X.npy")
    y_path = os.path.join(DATA_DIR, "y.npy")
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        sys.exit(
            "\nERROR: X.npy / y.npy not found in data/.\n"
            "Run preprocess.py first."
        )

    X = np.load(X_path)
    y = np.load(y_path)

    print(f"  Vocabulary size  : {n_vocab}")
    print(f"  Training samples : {X.shape[0]:,}")
    print(f"  Input shape      : {X.shape}")

    # ── Build model ──
    print("\n[2/4] Building model…")
    model = build_model(n_vocab)
    model.summary(line_length=65)

    # ── Callbacks ──
    best_path  = os.path.join(MODEL_DIR, "best_model.keras")
    final_path = os.path.join(MODEL_DIR, "final_model.keras")
    hist_path  = os.path.join(MODEL_DIR, "history.pkl")

    callbacks = [
        EpochLogger(),
        ModelCheckpoint(
            best_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=0,           # EpochLogger handles our console output
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=LR_PATIENCE,
            min_lr=LR_MIN,
            verbose=1,
        ),
    ]

    # ── Train ──
    print(f"\n[3/4] Training for up to {EPOCHS} epochs…")
    history = model.fit(
        X, y,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=0,               # Our EpochLogger handles output
    )

    # ── Save ──
    print("\n[4/4] Saving models and history…")
    model.save(final_path)

    with open(hist_path, "wb") as f:
        pickle.dump(history.history, f)

    best_val = min(history.history.get("val_loss", [float("inf")]))
    print(f"\n✔  Best val_loss           : {best_val:.4f}")
    print(f"✔  Best model saved to     : {best_path}")
    print(f"✔  Final model saved to    : {final_path}")
    print(f"✔  Training history saved  : {hist_path}")
    print("\nNext step → run: python generate.py")


if __name__ == "__main__":
    main()

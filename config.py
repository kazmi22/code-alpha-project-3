"""
config.py — Central configuration for the Melodia project.
Edit values here to tune the model without touching any other file.
"""

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Create directories on import so nothing ever fails with FileNotFoundError
for _dir in [DATA_DIR, MODEL_DIR, OUTPUT_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ── Preprocessing ─────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 50   # Notes used as context for each prediction
MIN_PIECE_NOTES = 40   # Skip pieces shorter than this

# ── Model ─────────────────────────────────────────────────────────────────────
LSTM_UNITS_1  = 256    # Units in first LSTM layer
LSTM_UNITS_2  = 256    # Units in second LSTM layer
DENSE_UNITS   = 256    # Units in the Dense bottleneck
DROPOUT_RATE  = 0.3    # Dropout applied after each LSTM + Dense

# ── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE        = 64
EPOCHS            = 100
LEARNING_RATE     = 0.001
VALIDATION_SPLIT  = 0.1
EARLY_STOP_PATIENCE = 10    # Stop if val_loss doesn't improve for N epochs
LR_PATIENCE         = 5     # Halve LR after N non-improving epochs
LR_MIN              = 1e-6

# ── Generation ────────────────────────────────────────────────────────────────
GENERATE_LENGTH = 200   # Number of notes/chords in the output
TEMPERATURE     = 0.8   # 0.5 = conservative, 1.0 = balanced, 1.5 = creative
NOTE_DURATION   = 0.5   # Duration of each element in quarter notes (0.5 = eighth note)
TEMPO           = 120   # BPM written into the MIDI file

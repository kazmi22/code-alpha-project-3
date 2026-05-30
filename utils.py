"""
utils.py — Shared helpers used across preprocessing, training, and generation.
"""

import os
import pickle
import numpy as np
from config import DATA_DIR


# ── Persistence ───────────────────────────────────────────────────────────────

def save_pickle(obj, filename: str) -> str:
    """Serialize obj to DATA_DIR/<filename>. Returns the full path."""
    path = os.path.join(DATA_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return path


def load_pickle(filename: str):
    """Load a pickled object from DATA_DIR/<filename>."""
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            "Have you run preprocess.py yet?"
        )
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Vocabulary ────────────────────────────────────────────────────────────────

def build_vocabulary(notes: list[str]) -> tuple[dict, dict]:
    """
    Build integer ↔ note mappings from a flat list of note/chord strings.

    Returns
    -------
    note_to_int : dict  str → int
    int_to_note : dict  int → str
    """
    unique = sorted(set(notes))
    note_to_int = {n: i for i, n in enumerate(unique)}
    int_to_note = {i: n for i, n in enumerate(unique)}
    return note_to_int, int_to_note


# ── Sampling ──────────────────────────────────────────────────────────────────

def sample_with_temperature(predictions: np.ndarray, temperature: float = 1.0) -> int:
    """
    Sample an index from a probability array using temperature scaling.

    Lower temperature  → more deterministic (picks the top prediction)
    Higher temperature → more random  (explores more of the distribution)
    """
    predictions = np.asarray(predictions, dtype="float64")
    # Apply temperature via log-space rescaling
    log_preds = np.log(predictions + 1e-8) / temperature
    # Shift for numerical stability before exp
    log_preds -= log_preds.max()
    exp_preds = np.exp(log_preds)
    probabilities = exp_preds / exp_preds.sum()
    return int(np.random.choice(len(probabilities), p=probabilities))

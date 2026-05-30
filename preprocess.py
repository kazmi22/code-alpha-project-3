"""
preprocess.py — Step 1: Extract notes from music21's built-in Bach corpus
                and prepare training sequences.

Run:
    python preprocess.py

Outputs (saved to data/):
    notes.pkl        — flat list of note/chord strings
    note_to_int.pkl  — vocabulary: str → int
    int_to_note.pkl  — vocabulary: int → str
    raw_input.pkl    — list of raw input sequences (int lists, before reshape)
    X.npy            — model input  shape (N, SEQUENCE_LENGTH, 1)
    y.npy            — model output shape (N, n_vocab)  one-hot
"""

import os
import sys
import numpy as np
from tqdm import tqdm

# music21 can be chatty — silence its warnings before importing
import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger("music21").setLevel(logging.ERROR)

from music21 import corpus, note, chord

from config import DATA_DIR, SEQUENCE_LENGTH, MIN_PIECE_NOTES
from utils import save_pickle, build_vocabulary


# ── Extraction ────────────────────────────────────────────────────────────────

def extract_notes_from_corpus() -> list[str]:
    """
    Parse every Bach piece in the music21 built-in corpus and return a flat
    list of note/chord strings.

    Notes   are stored as their pitch name, e.g. "C4", "F#5".
    Chords  are stored as pitch names joined with '.', e.g. "C4.E4.G4".
    """
    paths = corpus.getComposer("bach")
    if not paths:
        raise RuntimeError(
            "music21 Bach corpus not found. "
            "Run `python -c \"from music21 import corpus; corpus.download('bach')\"` first."
        )

    print(f"Found {len(paths)} Bach pieces in the corpus.\n")

    all_notes: list[str] = []
    successful = 0

    for path in tqdm(paths, desc="Parsing pieces", unit="piece"):
        try:
            score = corpus.parse(path)
        except Exception:
            continue  # Skip unreadable files silently

        piece_notes: list[str] = []

        for part in score.parts:
            for element in part.flatten().notes:
                if isinstance(element, note.Note):
                    piece_notes.append(str(element.pitch))

                elif isinstance(element, chord.Chord):
                    # Store actual pitch names so we can reconstruct the chord
                    chord_str = ".".join(str(p) for p in element.pitches)
                    piece_notes.append(chord_str)

        if len(piece_notes) >= MIN_PIECE_NOTES:
            all_notes.extend(piece_notes)
            successful += 1

    if not all_notes:
        raise RuntimeError(
            "No notes were extracted. "
            "Check that music21 is installed correctly: pip install music21"
        )

    print(f"\nSuccessfully parsed {successful}/{len(paths)} pieces.")
    print(f"Total note events extracted : {len(all_notes):,}")
    return all_notes


# ── Sequence preparation ──────────────────────────────────────────────────────

def prepare_sequences(
    notes: list[str],
    note_to_int: dict,
    n_vocab: int,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """
    Slide a window of SEQUENCE_LENGTH over the note list to build
    (input_sequence → next_note) training pairs.

    Returns
    -------
    X        : float32 array, shape (N, SEQUENCE_LENGTH, 1) — normalised inputs
    y        : float32 array, shape (N, n_vocab)            — one-hot labels
    raw_seqs : list of int lists, kept for seeding generation
    """
    encoded = [note_to_int[n] for n in notes]

    raw_seqs: list[list[int]] = []
    targets:  list[int]       = []

    for i in range(len(encoded) - SEQUENCE_LENGTH):
        raw_seqs.append(encoded[i : i + SEQUENCE_LENGTH])
        targets.append(encoded[i + SEQUENCE_LENGTH])

    n_samples = len(raw_seqs)
    print(f"Training samples created    : {n_samples:,}")
    print(f"Vocabulary size             : {n_vocab}")

    # ── Inputs: reshape + normalise ──
    X = (
        np.array(raw_seqs, dtype="float32")
        .reshape(n_samples, SEQUENCE_LENGTH, 1)
        / float(n_vocab)
    )

    # ── Outputs: one-hot ──
    y = np.zeros((n_samples, n_vocab), dtype="float32")
    for i, t in enumerate(targets):
        y[i, t] = 1.0

    return X, y, raw_seqs


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 55)
    print("  STEP 1 — DATA PREPROCESSING")
    print("=" * 55)

    # 1. Extract
    print("\n[1/4] Extracting notes from Bach corpus…")
    notes = extract_notes_from_corpus()

    if len(notes) < SEQUENCE_LENGTH + 1:
        sys.exit(
            f"\nERROR: Only {len(notes)} notes extracted — need at least "
            f"{SEQUENCE_LENGTH + 1}. Lower MIN_PIECE_NOTES in config.py."
        )

    # 2. Vocabulary
    print("\n[2/4] Building vocabulary…")
    note_to_int, int_to_note = build_vocabulary(notes)
    n_vocab = len(note_to_int)

    # 3. Sequences
    print("\n[3/4] Creating training sequences…")
    X, y, raw_seqs = prepare_sequences(notes, note_to_int, n_vocab)
    print(f"Input  tensor shape         : {X.shape}")
    print(f"Output tensor shape         : {y.shape}")

    # 4. Save
    print("\n[4/4] Saving data files…")
    save_pickle(notes,       "notes.pkl")
    save_pickle(note_to_int, "note_to_int.pkl")
    save_pickle(int_to_note, "int_to_note.pkl")
    save_pickle(raw_seqs,    "raw_input.pkl")
    np.save(os.path.join(DATA_DIR, "X.npy"), X)
    np.save(os.path.join(DATA_DIR, "y.npy"), y)

    print(f"\n✔  All data saved to: {DATA_DIR}")
    print("\nNext step → run: python train.py")


if __name__ == "__main__":
    main()

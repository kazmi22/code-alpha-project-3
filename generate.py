"""
generate.py — Step 3: Load the trained model, generate a note sequence,
              and export it as a MIDI file.

Run:
    python generate.py                          # default 200 notes
    python generate.py --length 300             # longer piece
    python generate.py --temperature 0.5        # more conservative
    python generate.py --temperature 1.5        # more creative
    python generate.py --output my_piece.mid    # custom filename
    python generate.py --seed 42                # reproducible result
"""

import os
import sys
import random
import argparse
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from music21 import stream, note, chord, instrument, tempo, meter

from config import (
    MODEL_DIR, OUTPUT_DIR,
    SEQUENCE_LENGTH, GENERATE_LENGTH, TEMPERATURE, NOTE_DURATION, TEMPO,
)
from utils import load_pickle, sample_with_temperature


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_model() -> tf.keras.Model:
    """Prefer the best checkpoint; fall back to the final model."""
    for name in ("best_model.keras", "final_model.keras"):
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            print(f"  Loading model : {path}")
            return tf.keras.models.load_model(path)

    sys.exit(
        "\nERROR: No trained model found in models/.\n"
        "Run train.py first."
    )


def load_vocab_and_seeds() -> tuple[dict, dict, list[list[int]]]:
    """Load vocabulary mappings and raw training sequences (used as seeds)."""
    try:
        note_to_int = load_pickle("note_to_int.pkl")
        int_to_note = load_pickle("int_to_note.pkl")
        raw_seqs    = load_pickle("raw_input.pkl")
    except FileNotFoundError as e:
        sys.exit(f"\nERROR: {e}")
    return note_to_int, int_to_note, raw_seqs


# ── Generation ────────────────────────────────────────────────────────────────

def generate_note_sequence(
    model:           tf.keras.Model,
    raw_seqs:        list[list[int]],
    int_to_note:     dict,
    n_vocab:         int,
    length:          int,
    temperature:     float,
    seed_index:      int | None = None,
) -> list[str]:
    """
    Auto-regressively generate `length` note/chord strings.

    Parameters
    ----------
    seed_index : optional int
        Index into raw_seqs for a deterministic starting point.
        If None, a random sequence is chosen.
    """
    if seed_index is None:
        seed_index = random.randint(0, len(raw_seqs) - 1)

    # Sliding integer window — starts as a copy of the seed
    pattern: list[int] = list(raw_seqs[seed_index])
    generated: list[str] = []

    print(f"  Seed sequence index : {seed_index}")
    print(f"  Generating {length} events…")

    for step in range(length):
        # Build normalised input tensor: (1, SEQUENCE_LENGTH, 1)
        x = np.array(pattern, dtype="float32").reshape(1, SEQUENCE_LENGTH, 1) / float(n_vocab)

        # Predict next note distribution
        probs = model.predict(x, verbose=0)[0]

        # Sample index
        idx = sample_with_temperature(probs, temperature)

        generated.append(int_to_note[idx])

        # Slide window forward
        pattern.append(idx)
        pattern.pop(0)

        if (step + 1) % 50 == 0:
            print(f"    … {step + 1}/{length} generated")

    return generated


# ── MIDI export ───────────────────────────────────────────────────────────────

def sequence_to_midi(
    generated:   list[str],
    output_path: str,
    bpm:         int = TEMPO,
    duration:    float = NOTE_DURATION,
) -> None:
    """
    Convert a list of note/chord strings to a MIDI file.

    Note strings   : "C4", "F#5", "Bb3"  — passed directly to music21 Note()
    Chord strings  : "C4.E4.G4"          — split on '.' then each part to Note()
    """
    score = stream.Score()
    part  = stream.Part()

    # Set tempo and time signature
    part.append(tempo.MetronomeMark(number=bpm))
    part.append(meter.TimeSignature("4/4"))
    part.append(instrument.Piano())

    offset = 0.0
    skipped = 0

    for token in generated:
        try:
            if "." in token:
                # ── Chord ──
                pitch_names = token.split(".")
                chord_notes = [note.Note(p) for p in pitch_names]
                new_element = chord.Chord(chord_notes)
            else:
                # ── Single note ──
                new_element = note.Note(token)

            new_element.quarterLength = duration
            new_element.offset = offset
            part.append(new_element)
            offset += duration

        except Exception:
            # Malformed token — skip silently and don't advance offset
            skipped += 1

    if skipped:
        print(f"  Skipped {skipped} malformed tokens during MIDI export.")

    score.append(part)
    score.write("midi", fp=output_path)


# ── CLI + Main ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate AI music with Melodia's trained LSTM model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--length", type=int, default=GENERATE_LENGTH,
        help="Number of note events to generate",
    )
    p.add_argument(
        "--temperature", type=float, default=TEMPERATURE,
        help="Sampling temperature (0.5 = safe, 1.0 = balanced, 1.5 = wild)",
    )
    p.add_argument(
        "--output", type=str, default=None,
        help="Output filename (saved in output/). Auto-generated if not set.",
    )
    p.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility. Also used as seed_index into training data.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Set global random seed for reproducibility
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        tf.random.set_seed(args.seed)

    print("=" * 55)
    print("  STEP 3 — MELODIA MUSIC GENERATION")
    print("=" * 55)

    # ── Load ──
    print("\n[1/3] Loading model and data…")
    model                          = load_model()
    note_to_int, int_to_note, raw_seqs = load_vocab_and_seeds()
    n_vocab = len(int_to_note)
    print(f"  Vocabulary size : {n_vocab}")
    print(f"  Available seeds : {len(raw_seqs):,}")

    # ── Determine seed index ──
    seed_index = None
    if args.seed is not None:
        seed_index = args.seed % len(raw_seqs)

    # ── Generate ──
    print(f"\n[2/3] Generating music  (length={args.length}, temperature={args.temperature})…")
    generated = generate_note_sequence(
        model       = model,
        raw_seqs    = raw_seqs,
        int_to_note = int_to_note,
        n_vocab     = n_vocab,
        length      = args.length,
        temperature = args.temperature,
        seed_index  = seed_index,
    )

    # ── Export ──
    print("\n[3/3] Exporting MIDI…")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = args.output or f"generated_{timestamp}.mid"
    out_path  = os.path.join(OUTPUT_DIR, filename)

    sequence_to_midi(generated, out_path)

    print(f"\n✔  MIDI file saved to : {out_path}")
    print("    Open with: GarageBand, MuseScore, VLC, or any DAW.")


if __name__ == "__main__":
    main()

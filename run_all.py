"""
run_all.py — Run the complete pipeline in one command.

    python run_all.py                            # full pipeline, default settings
    python run_all.py --skip-preprocess          # data already exists
    python run_all.py --skip-train               # model already trained
    python run_all.py --skip-audio               # skip MIDI → audio step
    python run_all.py --length 300 --temperature 0.6 --format mp3 --play
"""

import sys
import time
import argparse
import subprocess
import os


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the full Melodia AI Music Generator pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--skip-preprocess", action="store_true",
                   help="Skip Step 1 (use existing data/ files)")
    p.add_argument("--skip-train",      action="store_true",
                   help="Skip Step 2 (use existing models/ files)")
    p.add_argument("--skip-audio",      action="store_true",
                   help="Skip Step 4 MIDI → audio conversion")
    p.add_argument("--length",      type=int,   default=None,
                   help="Notes to generate (passed to generate.py)")
    p.add_argument("--temperature", type=float, default=None,
                   help="Sampling temperature (passed to generate.py)")
    p.add_argument("--output",      type=str,   default=None,
                   help="Output MIDI filename (passed to generate.py)")
    p.add_argument("--seed",        type=int,   default=None,
                   help="Random seed (passed to generate.py)")
    p.add_argument("--format", choices=["wav", "mp3"], default="wav",
                   help="Audio output format for Step 4 (default: wav)")
    p.add_argument("--play", action="store_true",
                   help="Play the audio after Step 4 conversion")
    return p.parse_args()


# ── Runner ────────────────────────────────────────────────────────────────────

def run_step(label: str, cmd: list[str]) -> None:
    """Run a subprocess step, time it, and exit on failure."""
    print(f"\n{'─' * 55}")
    print(f"  {label}")
    print(f"{'─' * 55}")
    print(f"  > {' '.join(cmd)}\n")

    t0 = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n✘  {label} failed (exit code {result.returncode}).")
        print("   Fix the error above, then re-run with --skip-* flags to resume.")
        sys.exit(result.returncode)

    print(f"\n✔  {label} completed in {elapsed:.1f}s")


# ── Data-existence helpers ────────────────────────────────────────────────────

def check_data_exists() -> bool:
    from config import DATA_DIR
    required = ["notes.pkl", "note_to_int.pkl", "int_to_note.pkl",
                "raw_input.pkl", "X.npy", "y.npy"]
    return all(os.path.exists(os.path.join(DATA_DIR, f)) for f in required)


def check_model_exists() -> bool:
    from config import MODEL_DIR
    return any(
        os.path.exists(os.path.join(MODEL_DIR, n))
        for n in ("best_model.keras", "final_model.keras")
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    python = sys.executable

    print("=" * 55)
    print("  🎵  MELODIA — AI MUSIC GENERATOR — FULL PIPELINE")
    print("=" * 55)
    print(f"  Python : {python}")
    print(f"  PID    : {os.getpid()}")
    print(
        f"\n  Steps  : "
        f"{'[SKIP] ' if args.skip_preprocess else ''}Preprocess → "
        f"{'[SKIP] ' if args.skip_train      else ''}Train → "
        f"Generate → "
        f"{'[SKIP] ' if args.skip_audio      else ''}MIDI→Audio"
    )

    total_start = time.time()

    # ── Step 1: Preprocess ──
    if args.skip_preprocess:
        if not check_data_exists():
            print("\n✘  --skip-preprocess was set but data/ files are missing.")
            sys.exit(1)
        print("\n⏭  Step 1 (Preprocessing) skipped — existing data files found.")
    else:
        run_step("STEP 1 — Preprocessing", [python, "preprocess.py"])

    # ── Step 2: Train ──
    if args.skip_train:
        if not check_model_exists():
            print("\n✘  --skip-train was set but no model found in models/.")
            sys.exit(1)
        print("\n⏭  Step 2 (Training) skipped — existing model found.")
    else:
        run_step("STEP 2 — Training", [python, "train.py"])

    # ── Step 3: Generate ──
    gen_cmd = [python, "generate.py"]
    if args.length      is not None: gen_cmd += ["--length",      str(args.length)]
    if args.temperature is not None: gen_cmd += ["--temperature", str(args.temperature)]
    if args.output      is not None: gen_cmd += ["--output",      args.output]
    if args.seed        is not None: gen_cmd += ["--seed",        str(args.seed)]

    run_step("STEP 3 — Music Generation", gen_cmd)

    # ── Step 4: MIDI → Audio ──
    if args.skip_audio:
        print("\n⏭  Step 4 (MIDI → Audio) skipped.")
    else:
        audio_cmd = [python, "midi_to_audio.py", "--format", args.format]
        if args.play:
            audio_cmd.append("--play")
        run_step("STEP 4 — MIDI → Audio Conversion", audio_cmd)

    # ── Summary ──
    total   = time.time() - total_start
    mins, secs = divmod(int(total), 60)

    print(f"\n{'=' * 55}")
    print(f"  ✔  Pipeline complete in {mins}m {secs}s")
    print(f"  MIDI files  → output/*.mid")
    if not args.skip_audio:
        print(f"  Audio files → output/*.{args.format}")
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    main()

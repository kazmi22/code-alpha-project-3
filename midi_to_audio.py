"""
midi_to_audio.py — Step 4: Convert a generated MIDI file to WAV or MP3 audio.

Uses FluidSynth (via the `midi2audio` wrapper) with a free soundfont.
Falls back to pygame for in-terminal MIDI playback if FluidSynth is not installed.

Run:
    # Convert the most recent MIDI in output/ to WAV
    python midi_to_audio.py

    # Convert a specific file
    python midi_to_audio.py --input output/generated_20240101_120000.mid

    # Choose format
    python midi_to_audio.py --format mp3

    # Just play, don't save
    python midi_to_audio.py --play-only

    # Convert AND play
    python midi_to_audio.py --play

Requirements (install ONE of these):
    pip install midi2audio          # wraps FluidSynth (best quality)
    pip install pygame              # fallback player (no WAV export)

FluidSynth also needs a soundfont. The script auto-downloads a free one
(GeneralUser GS ~30 MB) on first run if none is found.
"""

import os
import sys
import glob
import shutil
import argparse
import urllib.request
import urllib.error
from pathlib import Path

from config import OUTPUT_DIR


# ── Soundfont management ──────────────────────────────────────────────────────

SOUNDFONT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "soundfonts")
SOUNDFONT_PATH = os.path.join(SOUNDFONT_DIR, "GeneralUser.sf2")

# Direct download URL for GeneralUser GS (free, redistributable)
SOUNDFONT_URL = (
    "https://github.com/musescore/MuseScore/raw/master/share/sound/"
    "GeneralUser.sf2"
)
# Fallback mirrors (tried in order if the first fails)
SOUNDFONT_MIRRORS = [
    "https://member.keymusician.com/Member/FluidR3_GM/FluidR3_GM.sf2",
]


def _find_system_soundfont() -> str | None:
    """Look for any .sf2 already installed on the system."""
    common_paths = [
        "/usr/share/sounds/sf2/FluidR3_GM.sf2",
        "/usr/share/sounds/sf2/TimGM6mb.sf2",
        "/usr/share/soundfonts/FluidR3_GM.sf2",
        "/usr/local/share/sounds/sf2/FluidR3_GM.sf2",
        # macOS (with fluidsynth installed via Homebrew)
        "/opt/homebrew/share/sounds/sf2/GeneralUser GS.sf2",
        "/usr/local/share/sounds/sf2/GeneralUser GS.sf2",
    ]
    for p in common_paths:
        if os.path.exists(p):
            return p

    # Also check common user locations
    home_sf2 = Path.home() / ".fluidsynth" / "soundfont.sf2"
    if home_sf2.exists():
        return str(home_sf2)

    return None


def ensure_soundfont() -> str:
    """
    Return the path to a usable .sf2 soundfont, downloading one if necessary.
    Raises RuntimeError if no soundfont can be obtained.
    """
    # Already downloaded
    if os.path.exists(SOUNDFONT_PATH):
        return SOUNDFONT_PATH

    # Check system-wide
    system_sf = _find_system_soundfont()
    if system_sf:
        print(f"  Using system soundfont: {system_sf}")
        return system_sf

    # Download
    os.makedirs(SOUNDFONT_DIR, exist_ok=True)
    print("  No soundfont found — downloading GeneralUser GS (~30 MB)…")
    print("  (This only happens once.)\n")

    urls = [SOUNDFONT_URL] + SOUNDFONT_MIRRORS
    for url in urls:
        try:
            print(f"  Trying: {url}")
            urllib.request.urlretrieve(url, SOUNDFONT_PATH, reporthook=_dl_progress)
            print(f"\n  ✔  Soundfont saved to: {SOUNDFONT_PATH}")
            return SOUNDFONT_PATH
        except (urllib.error.URLError, Exception) as e:
            print(f"  ✘  Failed ({e}). Trying next mirror…")
            if os.path.exists(SOUNDFONT_PATH):
                os.remove(SOUNDFONT_PATH)

    raise RuntimeError(
        "Could not download a soundfont. Install one manually:\n"
        "  Linux : sudo apt install fluid-soundfont-gm\n"
        "  macOS : brew install fluid-synth  (includes a soundfont)\n"
        "  Manual: download any .sf2 file and save it to soundfonts/GeneralUser.sf2"
    )


def _dl_progress(block, block_size, total):
    """Simple download progress bar."""
    if total > 0:
        pct = min(100, block * block_size * 100 // total)
        bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
        print(f"\r  [{bar}] {pct}%", end="", flush=True)


# ── Backend detection ─────────────────────────────────────────────────────────

def _has_fluidsynth_binary() -> bool:
    return shutil.which("fluidsynth") is not None


def _has_midi2audio() -> bool:
    try:
        import midi2audio  # noqa: F401
        return True
    except ImportError:
        return False


def _has_pygame() -> bool:
    try:
        import pygame  # noqa: F401
        return True
    except ImportError:
        return False


def detect_backend() -> str:
    """Return the best available backend: 'midi2audio', 'fluidsynth', 'pygame', or 'none'."""
    if _has_midi2audio() and _has_fluidsynth_binary():
        return "midi2audio"
    if _has_fluidsynth_binary():
        return "fluidsynth"
    if _has_pygame():
        return "pygame"
    return "none"


# ── Conversion ────────────────────────────────────────────────────────────────

def convert_with_midi2audio(midi_path: str, out_path: str, soundfont: str) -> None:
    """Use the midi2audio Python package (wraps FluidSynth)."""
    from midi2audio import FluidSynth
    fs = FluidSynth(sound_font=soundfont)
    fs.midi_to_audio(midi_path, out_path)


def convert_with_fluidsynth(midi_path: str, out_path: str, soundfont: str) -> None:
    """Call the FluidSynth binary directly via subprocess."""
    import subprocess
    cmd = [
        "fluidsynth",
        "-ni",              # no interactive shell
        soundfont,
        midi_path,
        "-F", out_path,     # write audio to file
        "-r", "44100",      # sample rate
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FluidSynth error:\n{result.stderr}")


def wav_to_mp3(wav_path: str, mp3_path: str) -> None:
    """Convert WAV → MP3 using ffmpeg if available, else pydub."""
    if shutil.which("ffmpeg"):
        import subprocess
        subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame", "-qscale:a", "2", mp3_path],
            capture_output=True, check=True,
        )
    else:
        try:
            from pydub import AudioSegment
            AudioSegment.from_wav(wav_path).export(mp3_path, format="mp3")
        except ImportError:
            raise RuntimeError(
                "MP3 export requires either ffmpeg or pydub.\n"
                "  Install ffmpeg : https://ffmpeg.org/download.html\n"
                "  Or via pip    : pip install pydub"
            )


def convert_midi(
    midi_path: str,
    output_format: str = "wav",
    backend: str = "auto",
) -> str:
    """
    Convert a MIDI file to audio.

    Parameters
    ----------
    midi_path     : path to the .mid file
    output_format : 'wav' or 'mp3'
    backend       : 'auto', 'midi2audio', 'fluidsynth'

    Returns
    -------
    Path to the output audio file.
    """
    if not os.path.exists(midi_path):
        raise FileNotFoundError(f"MIDI file not found: {midi_path}")

    if backend == "auto":
        backend = detect_backend()

    if backend == "none":
        raise RuntimeError(
            "No audio conversion backend found.\n"
            "Install FluidSynth + midi2audio:\n"
            "  pip install midi2audio\n"
            "  Linux : sudo apt install fluidsynth\n"
            "  macOS : brew install fluid-synth\n"
            "  Windows: https://github.com/FluidSynth/fluidsynth/releases"
        )

    if backend == "pygame":
        raise RuntimeError(
            "pygame can only PLAY MIDI — it cannot export to WAV/MP3.\n"
            "Install FluidSynth for audio export:\n"
            "  pip install midi2audio\n"
            "  Linux : sudo apt install fluidsynth\n"
            "  macOS : brew install fluid-synth"
        )

    soundfont = ensure_soundfont()

    # Determine output path
    base = os.path.splitext(midi_path)[0]
    wav_path = base + ".wav"
    mp3_path = base + ".mp3"

    # Always render to WAV first
    print(f"  Converting to WAV using {backend}…")
    if backend == "midi2audio":
        convert_with_midi2audio(midi_path, wav_path, soundfont)
    elif backend == "fluidsynth":
        convert_with_fluidsynth(midi_path, wav_path, soundfont)

    if not os.path.exists(wav_path) or os.path.getsize(wav_path) == 0:
        raise RuntimeError("Conversion produced an empty WAV file. Check your soundfont.")

    if output_format == "mp3":
        print("  Converting WAV → MP3…")
        wav_to_mp3(wav_path, mp3_path)
        os.remove(wav_path)   # clean up intermediate WAV
        return mp3_path

    return wav_path


# ── Playback ──────────────────────────────────────────────────────────────────

def play_audio(audio_path: str) -> None:
    """Play a WAV or MP3 file using pygame."""
    try:
        import pygame
    except ImportError:
        print(
            "  pygame not installed — cannot play audio.\n"
            "  Install with: pip install pygame\n"
            f"  Open the file manually: {audio_path}"
        )
        return

    pygame.mixer.init()
    pygame.mixer.music.load(audio_path)
    duration_hint = _estimate_duration(audio_path)
    print(f"  ▶  Playing: {os.path.basename(audio_path)}")
    if duration_hint:
        print(f"     Duration: ~{duration_hint}")
    print("     Press Ctrl+C to stop.\n")

    pygame.mixer.music.play()
    try:
        import time
        while pygame.mixer.music.get_busy():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pygame.mixer.music.stop()
        print("\n  Stopped.")
    pygame.mixer.quit()


def play_midi_pygame(midi_path: str) -> None:
    """Play a MIDI file directly via pygame (no soundfont needed, uses OS synth)."""
    try:
        import pygame
    except ImportError:
        print("  pygame not installed. Install with: pip install pygame")
        return

    pygame.mixer.init()
    pygame.mixer.music.load(midi_path)
    print(f"  ▶  Playing MIDI: {os.path.basename(midi_path)}")
    print("     Press Ctrl+C to stop.\n")
    pygame.mixer.music.play()
    try:
        import time
        while pygame.mixer.music.get_busy():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pygame.mixer.music.stop()
        print("\n  Stopped.")
    pygame.mixer.quit()


def _estimate_duration(audio_path: str) -> str | None:
    """Best-effort duration string using wave (stdlib) for WAV files."""
    if not audio_path.endswith(".wav"):
        return None
    try:
        import wave
        with wave.open(audio_path, "r") as wf:
            frames = wf.getnframes()
            rate   = wf.getframerate()
            secs   = frames / rate
            return f"{int(secs // 60)}m {int(secs % 60)}s"
    except Exception:
        return None


# ── File resolution ───────────────────────────────────────────────────────────

def find_latest_midi() -> str:
    """Return the most recently created .mid file in output/."""
    pattern = os.path.join(OUTPUT_DIR, "*.mid")
    files   = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(
            f"No .mid files found in {OUTPUT_DIR}.\n"
            "Run generate.py first."
        )
    return max(files, key=os.path.getmtime)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert a generated MIDI file to WAV or MP3 audio.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--input", type=str, default=None,
        help="Path to .mid file. Defaults to the most recent file in output/.",
    )
    p.add_argument(
        "--format", choices=["wav", "mp3"], default="wav",
        help="Output audio format.",
    )
    p.add_argument(
        "--play", action="store_true",
        help="Play the audio file after converting.",
    )
    p.add_argument(
        "--play-only", action="store_true",
        help="Play the MIDI directly (no conversion). Uses pygame or system MIDI.",
    )
    p.add_argument(
        "--backend", choices=["auto", "midi2audio", "fluidsynth"], default="auto",
        help="Audio backend for conversion.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 55)
    print("  STEP 4 — MIDI → AUDIO CONVERSION")
    print("=" * 55)

    # Resolve MIDI path
    try:
        midi_path = args.input or find_latest_midi()
    except FileNotFoundError as e:
        sys.exit(f"\nERROR: {e}")

    print(f"\n  MIDI file : {midi_path}")

    # ── Play-only mode (no conversion) ──
    if args.play_only:
        backend = detect_backend()
        if backend == "pygame":
            play_midi_pygame(midi_path)
        elif backend in ("midi2audio", "fluidsynth"):
            # Convert to WAV temporarily for higher-quality playback
            print("\n  Converting for playback…")
            try:
                audio_path = convert_midi(midi_path, output_format="wav", backend=backend)
                play_audio(audio_path)
                os.remove(audio_path)
            except Exception as e:
                print(f"  Falling back to direct MIDI playback: {e}")
                play_midi_pygame(midi_path)
        else:
            print(
                "\n  No playback backend found. Options:\n"
                "    pip install pygame       (quick, uses OS MIDI synth)\n"
                "    pip install midi2audio   (better quality, needs FluidSynth)\n"
                f"\n  Open the file manually: {midi_path}"
            )
        return

    # ── Convert ──
    print(f"  Output format : {args.format.upper()}")
    print(f"  Backend       : {args.backend}\n")

    try:
        audio_path = convert_midi(
            midi_path,
            output_format=args.format,
            backend=args.backend,
        )
    except RuntimeError as e:
        sys.exit(f"\nERROR: {e}")
    except FileNotFoundError as e:
        sys.exit(f"\nERROR: {e}")

    size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    duration = _estimate_duration(audio_path)
    print(f"\n  ✔  Audio saved : {audio_path}")
    print(f"     Size        : {size_mb:.1f} MB")
    if duration:
        print(f"     Duration    : {duration}")

    # ── Optionally play ──
    if args.play:
        print()
        play_audio(audio_path)


if __name__ == "__main__":
    main()

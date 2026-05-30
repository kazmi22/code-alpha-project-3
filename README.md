# 🎵 Melodia — AI Music Generator
> AI-powered MIDI music generation using a stacked LSTM trained on Bach's chorales.

---

## Project Structure

```
music_gen/
├── config.py          — All hyperparameters and paths (edit this to tune)
├── utils.py           — Shared helpers (pickling, vocabulary, sampling)
├── preprocess.py      — Step 1: Extract notes → build training sequences
├── train.py           — Step 2: Build & train the LSTM model
├── generate.py        — Step 3: Generate music → export MIDI
├── plot_history.py    — Bonus: Visualise training loss/accuracy curves
├── midi_to_audio.py   — Step 4: Convert MIDI → WAV/MP3, play audio
├── run_all.py         — One-command runner for all 4 steps
├── requirements.txt
│
├── data/              — Created automatically
│   ├── notes.pkl
│   ├── note_to_int.pkl
│   ├── int_to_note.pkl
│   ├── raw_input.pkl
│   ├── X.npy
│   └── y.npy
│
├── models/            — Created automatically
│   ├── best_model.keras
│   ├── final_model.keras
│   └── history.pkl
│
└── output/            — Created automatically
    └── generated_YYYYMMDD_HHMMSS.mid
```

---

## Setup

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify music21 corpus access
```bash
python -c "from music21 import corpus; print(len(corpus.getComposer('bach')), 'Bach pieces found')"
```
You should see `> 0 Bach pieces found`. If you see 0, run:
```bash
python -c "from music21 import corpus; corpus.download('bach')"
```

---

## Usage

### Option A — Run everything in one command
```bash
python run_all.py                              # WAV output, all 4 steps
python run_all.py --format mp3 --play         # MP3 + auto-play when done
python run_all.py --skip-preprocess --skip-train  # resume from generation
```

### Option B — Run each step manually

#### Step 1 — Preprocess
```bash
python preprocess.py
```
Parses Bach chorales from the built-in music21 corpus, encodes notes as
integers, and saves training tensors to `data/`.

Expected output:
```
Found 31 Bach pieces in the corpus.
Parsing pieces: 100%|████████████| 31/31
Successfully parsed 29/31 pieces.
Total note events extracted : 34,521
Vocabulary size             : 358
Training samples created    : 34,471
✔  All data saved to: data/
```

#### Step 2 — Train
```bash
python train.py
```
Trains the LSTM for up to 100 epochs with early stopping.
Training typically takes:
- CPU  : 3–6 hours
- GPU  : 20–40 minutes

To monitor training curves while training finishes, open a second terminal:
```bash
python plot_history.py
```

#### Step 3 — Generate
```bash
# Default (200 notes, temperature 0.8)
python generate.py

# Longer piece
python generate.py --length 400

# More conservative output
python generate.py --temperature 0.5

# More creative / unpredictable
python generate.py --temperature 1.2

# Custom output filename
python generate.py --output my_nocturne.mid

# Reproducible result
python generate.py --seed 42
```

MIDI files are saved to `output/`. Open them with any of:
- **GarageBand** (macOS / iOS)
- **MuseScore** (free, Windows / macOS / Linux)
- **VLC Media Player** (all platforms)
- **Any DAW** — Ableton, FL Studio, Logic Pro


#### Step 4 — Convert MIDI to Audio (WAV / MP3)
```bash
# Convert the most recent MIDI in output/ to WAV
python midi_to_audio.py

# Convert to MP3 instead
python midi_to_audio.py --format mp3

# Convert AND play immediately
python midi_to_audio.py --play

# Just play the MIDI (no conversion, uses system MIDI synth)
python midi_to_audio.py --play-only

# Convert a specific file
python midi_to_audio.py --input output/my_piece.mid --format mp3 --play
```

**First-run setup for Step 4:**
```bash
# 1. Install the Python wrapper
pip install midi2audio pygame

# 2. Install FluidSynth (the underlying audio engine)
#    Linux  : sudo apt install fluidsynth
#    macOS  : brew install fluid-synth
#    Windows: download from https://github.com/FluidSynth/fluidsynth/releases
#             and add to PATH
```

The script auto-downloads a free soundfont (GeneralUser GS, ~30 MB) on first
run if none is found on your system. For MP3 export, also install ffmpeg or
`pip install pydub`.

---

## Model Architecture

```
Input  (50 timesteps, 1 feature)
  │
  ▼
LSTM-1  ──→  256 units, return_sequences=True
  │
Dropout (0.3) + BatchNormalization
  │
  ▼
LSTM-2  ──→  256 units, return_sequences=False
  │
Dropout (0.3) + BatchNormalization
  │
  ▼
Dense   ──→  256 units, ReLU activation
  │
Dropout (0.3)
  │
  ▼
Dense   ──→  n_vocab units, Softmax
  │
  ▼
Output: probability distribution over all known notes/chords
```

**Training objective:** Categorical cross-entropy
**Optimiser:** Adam (lr=0.001, with ReduceLROnPlateau)
**Regularisation:** Dropout + BatchNorm + EarlyStopping

---

## Tuning Guide

All tuneable values live in `config.py`. No other file needs to change.

| Parameter | Default | Effect |
|---|---|---|
| `SEQUENCE_LENGTH` | 50 | Longer = more context, more memory, slower |
| `LSTM_UNITS_1/2` | 256 | Larger = more capacity, slower, more data needed |
| `DROPOUT_RATE` | 0.3 | Higher = more regularisation, less overfitting |
| `BATCH_SIZE` | 64 | Larger = faster training, more RAM needed |
| `EPOCHS` | 100 | Hard cap; EarlyStopping usually kicks in sooner |
| `TEMPERATURE` | 0.8 | Generation creativity (0.5–1.5 is the useful range) |
| `GENERATE_LENGTH` | 200 | Notes in output (~200 ≈ 1.5 min at 120 BPM) |
| `NOTE_DURATION` | 0.5 | 0.5 = eighth note, 1.0 = quarter note |
| `TEMPO` | 120 | BPM written into the MIDI file |

---

## How It Works

```
Bach MIDI files
      │
      ▼  music21 parser
["C4", "E4", "G4", "C4.E4.G4", "D4", …]   ← flat note list
      │
      ▼  sliding window (length = 50)
["C4","E4","G4",…,"D4"]  →  predict: "G4"  ← training pair
      │
      ▼  LSTM model
probability over all 358 notes
      │
      ▼  temperature sampling
pick next note
      │
      ▼  sliding window advances
repeat 200×
      │
      ▼  music21 stream builder
output.mid
```

The model learns **which notes statistically follow which sequences** in
Bach's harmonic language. Temperature controls how strictly it follows
those statistics vs. explores less likely continuations.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'music21'` | `pip install music21` |
| `No module named 'tensorflow'` | `pip install tensorflow` |
| `0 Bach pieces found` | `python -c "from music21 import corpus; corpus.download('bach')"` |
| `FileNotFoundError: notes.pkl` | Run `preprocess.py` before `train.py` |
| `FileNotFoundError: best_model.keras` | Run `train.py` before `generate.py` |
| Training loss not decreasing | Lower `LEARNING_RATE` to `0.0005` in config.py |
| Generated music sounds random | Lower `TEMPERATURE` to `0.5`; or train more epochs |
| `OOM` / out of memory | Lower `BATCH_SIZE` to `32` in config.py |
| MIDI file has no sound | Install a soundfont in your MIDI player |

---

## Example Results

After ~50 epochs of training you can expect:
- **val_loss ≈ 2.5–3.5** — reasonable for this vocabulary size
- Generated pieces sound melodically coherent with clear harmonic patterns
- Occasional repeated motifs (characteristic of LSTM music generation)

For better results (without changing the architecture):
1. Increase `GENERATE_LENGTH` to 400+ for longer, more developed pieces
2. Lower `TEMPERATURE` to 0.6 for stricter adherence to Bach's style
3. Train on a larger dataset (see Extensions below)

---

## Extensions (Next Steps)

- **Larger dataset** — replace the Bach corpus with [Maestro](https://magenta.tensorflow.org/datasets/maestro) or [Lakh MIDI](https://colinraffel.com/projects/lmd/) for more variety
- **Genre control** — train separate models on jazz, classical, pop
- **Duration encoding** — encode note length alongside pitch for more rhythmic variety
- **Attention mechanism** — add a Transformer layer on top of the LSTM
- **Web interface** — serve `generate.py` behind a Flask/FastAPI endpoint

---

*Melodia — Built with Python · TensorFlow · music21*

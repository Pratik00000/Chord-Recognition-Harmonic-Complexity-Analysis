# Multi-Task Chord Recognition & Harmonic Complexity (Beatles)

A multi-task CNN that takes a **Constant-Q spectrogram** of audio and jointly:

- **classifies chords** per frame into 25 majmin classes (`N` + 12 major + 12 minor), and
- **regresses harmonic complexity** — transition density, chord entropy, rate of change.

This is the audio-based model described in the project abstract. The earlier
files in the repo root (`train_model.py`, `generate.py`, `dataset_builder.py`)
are a separate *symbolic* chord-sequence GPT and are unrelated to this package.

## Data reality

The Isophonics dataset ships **annotations only** — Beatles audio is
copyrighted and never bundled. This repo currently contains:

- ✅ chord/beat/key annotations for all **180** songs
- ⚠️ exactly **1** audio file (`beatles/audio/01_-_Please_Please_Me/Misery...wav`)

So today the pipeline trains on 1 song as an end-to-end **smoke test**
(it overfits — expected). To get a real model, add the other `.wav` files.

## How to add audio

Drop each song's audio into its album folder:

```
beatles/audio/<NN_-_Album_Name>/<anything with the song title>.wav
```

Filenames are fuzzy-matched to annotations (remaster tags, track numbers, and
punctuation are ignored), so e.g. `Misery (Remastered 2009).wav` matches
`02_-_Misery.lab`. Album folder names must match those under
`beatles/annotations/chordlab/The Beatles/`. `.flac/.mp3/.m4a` also work.

## Pipeline

```bash
# 1. Build CQT patches + labels + complexity targets from whatever audio exists
.venv/bin/python -m mtl.build_audio_dataset

# 2. Train (uses CUDA / Apple MPS / CPU automatically)
.venv/bin/python -m mtl.train --epochs 30 --batch 16

# 3. Explore predictions in the browser
.venv/bin/python -m mtl.webapp      # -> http://localhost:8000
```

Outputs:
- `mtl/data/X.npy`, `y_chord.npy`, `y_cplx.npy`, `meta.json`
- `mtl/mtl_model.pt` (checkpoint)

## Web UI

`mtl.webapp` is a dependency-free (stdlib `http.server`) single-page app that
runs the trained model live:

- **Predicted chord** hero display with per-segment confidence.
- **Harmonic-complexity gauges** (transition density, entropy, rate of change)
  that update to the playhead position, plus a complexity-over-time chart.
- **Chord-timeline ribbon** comparing the model's prediction (top) against the
  ground-truth annotation (bottom), color-coded by pitch class.
- Click any chord / chart / ribbon to seek; audio streams with HTTP Range.
- Pick any library song from the dropdown, or **drag-and-drop your own audio**
  to analyse it (saved under `mtl/data/uploads/`).

Inference (`mtl/predict.py`) runs a whole song in one forward pass for chords
(the net is fully convolutional in time) and slides a window for the
complexity curve.

## Files

| File | Role |
|------|------|
| `config.py` | sample rate, CQT params, patch size, paths |
| `chord_vocab.py` | raw chord label → 25-class majmin reduction |
| `build_audio_dataset.py` | audio↔annotation matching, CQT, framing, targets |
| `model.py` | shared CNN backbone + chord head + complexity head |
| `train.py` | multi-task loss (`CE + λ·MSE`) training loop |

## Notes for scaling to 180 songs

- `--val_frac` automatically holds out a validation split once there are enough
  patches. With one song the "val" patches come from the same track, so the
  high accuracy above is leakage — not a real generalisation number.
- For an honest evaluation, split by **song** (not patch) so no song appears in
  both train and val. This is a small change in `train.py` once you have the
  full audio set.
- CQT settings (`config.py`): 22.05 kHz, hop 2048 (~10.8 frames/s), 84 bins,
  12 bins/octave from C1.

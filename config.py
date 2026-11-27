"""Shared configuration for the multi-task chord / harmonic-complexity model."""

from __future__ import annotations
import os

# --- Paths -----------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR = os.path.join(ROOT, "beatles", "audio")
CHORDLAB_DIR = os.path.join(ROOT, "beatles", "annotations", "chordlab", "The Beatles")
OUT_DIR = os.path.join(ROOT, "mtl", "data")
CKPT_PATH = os.path.join(ROOT, "mtl", "mtl_model.pt")

# --- Audio / CQT front-end -------------------------------------------------
SR = 22050                 # resample everything to this
HOP_LENGTH = 2048          # -> frame rate ~= 10.77 Hz (~190 ms/frame)
BINS_PER_OCTAVE = 12
N_OCTAVES = 7
N_BINS = BINS_PER_OCTAVE * N_OCTAVES   # 84 CQT bins, fmin = C1
FMIN = 32.70               # C1 in Hz

FRAME_RATE = SR / HOP_LENGTH           # frames per second

# --- Patching --------------------------------------------------------------
PATCH_FRAMES = 100         # ~9.3 s window fed to the CNN
PATCH_HOP = 50             # 50 % overlap between consecutive patches

# --- Prediction smoothing (inference-time) --------------------------------
# Chord predictions are made per CQT frame (~190 ms). Raw argmax flickers
# between neighbouring chords; these tame it so the UI shows the chord that is
# actually sounding rather than rapid noise.
SMOOTH_FRAMES = 9          # moving-average window over softmax probs (~1.7 s)
MIN_SEG_SEC = 0.6          # chord segments shorter than this are absorbed
                           # into a neighbour (kills flicker / micro-overlaps)

# --- Harmonic-complexity targets ------------------------------------------
# Per patch we regress 3 scalars (all roughly normalised to ~[0, 1]):
#   0: transition density  (chord changes per second, scaled)
#   1: chord entropy       (Shannon entropy of the class distribution, scaled)
#   2: rate of change      (fraction of frames where the chord changes)
N_COMPLEXITY = 3

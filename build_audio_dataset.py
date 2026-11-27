"""
Build the multi-task training set from Beatles audio + Isophonics annotations.

For every audio file found under beatles/audio/<album>/ we:
  1. match it to its chord .lab annotation (by album folder + fuzzy title),
  2. compute a log-amplitude Constant-Q spectrogram (CQT),
  3. assign each CQT frame a 25-class majmin chord label,
  4. cut the song into fixed-length overlapping patches,
  5. derive 3 harmonic-complexity regression targets per patch.

Outputs (saved to mtl/data/):
    X.npy        float32 [N, 1, N_BINS, PATCH_FRAMES]   CQT patches
    y_chord.npy  int64   [N, PATCH_FRAMES]              per-frame chord class
    y_cplx.npy   float32 [N, N_COMPLEXITY]              complexity targets
    meta.json    list of {song, patch_index} for traceability

Run from the project root:
    .venv/bin/python -m mtl.build_audio_dataset
"""

from __future__ import annotations

import os
import re
import json
import math
import glob

import numpy as np
import librosa

from mtl import config as C
from mtl.chord_vocab import chord_to_class, NUM_CLASSES, NO_CHORD


# Album-agnostic title matching lives in mtl/match.py (audio is dumped flat).
from mtl.match import index_annotations, match_audio, is_alternate


# --------------------------------------------------------------------------
# Annotation parsing
# --------------------------------------------------------------------------
def parse_lab(path: str):
    """Parse a chord .lab file -> list of (start, end, label)."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                start, end = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            label = parts[2]
            rows.append((start, end, label))
    return rows


def frame_labels_from_lab(rows, n_frames: int) -> np.ndarray:
    """Assign a 25-class chord label to every CQT frame.

    Frame i covers time i / FRAME_RATE seconds (frame centre approximation).
    """
    labels = np.full(n_frames, NO_CHORD, dtype=np.int64)
    if not rows:
        return labels
    # Pre-convert labels once.
    spans = [(s, e, chord_to_class(lbl)) for (s, e, lbl) in rows]
    times = (np.arange(n_frames) + 0.5) / C.FRAME_RATE
    j = 0
    for i, t in enumerate(times):
        # Advance span pointer while the frame is past the current span.
        while j < len(spans) and t >= spans[j][1]:
            j += 1
        if j < len(spans) and spans[j][0] <= t < spans[j][1]:
            labels[i] = spans[j][2]
        # else: leave as NO_CHORD (gaps / before first / after last span)
    return labels


# --------------------------------------------------------------------------
# Harmonic-complexity targets
# --------------------------------------------------------------------------
def complexity_metrics(frame_lbls: np.ndarray) -> np.ndarray:
    """Three scalar complexity descriptors for one patch of frame labels."""
    n = len(frame_lbls)
    duration_s = n / C.FRAME_RATE

    # Transition density: chord changes per second (excluding no-op repeats).
    changes = int(np.sum(frame_lbls[1:] != frame_lbls[:-1]))
    trans_density = changes / duration_s if duration_s > 0 else 0.0
    # Scale: ~2 changes/s is already very busy -> squash into ~[0,1].
    trans_density = min(trans_density / 2.0, 1.0)

    # Chord entropy: Shannon entropy of the class distribution within the patch.
    vals, counts = np.unique(frame_lbls, return_counts=True)
    p = counts / counts.sum()
    entropy = float(-np.sum(p * np.log2(p))) if len(p) > 1 else 0.0
    # Normalise by log2(NUM_CLASSES) so it lands in [0, 1].
    entropy = entropy / math.log2(NUM_CLASSES)

    # Rate of change: fraction of frame boundaries that are a chord change.
    rate = changes / (n - 1) if n > 1 else 0.0

    return np.array([trans_density, entropy, rate], dtype=np.float32)


# --------------------------------------------------------------------------
# CQT front-end
# --------------------------------------------------------------------------
def compute_cqt(audio_path: str) -> np.ndarray:
    """Return a log-amplitude CQT of shape [N_BINS, n_frames]."""
    y, _ = librosa.load(audio_path, sr=C.SR, mono=True)
    cqt = librosa.cqt(
        y, sr=C.SR, hop_length=C.HOP_LENGTH, fmin=C.FMIN,
        n_bins=C.N_BINS, bins_per_octave=C.BINS_PER_OCTAVE,
    )
    mag = np.abs(cqt)
    log_cqt = librosa.amplitude_to_db(mag, ref=np.max)
    # Standardise to ~zero mean / unit variance for stable training.
    log_cqt = (log_cqt - log_cqt.mean()) / (log_cqt.std() + 1e-6)
    return log_cqt.astype(np.float32)


# --------------------------------------------------------------------------
# Patching
# --------------------------------------------------------------------------
def make_patches(cqt: np.ndarray, frame_lbls: np.ndarray):
    """Slice a song into overlapping fixed-length patches."""
    n_frames = cqt.shape[1]
    X, yc, yk = [], [], []
    if n_frames < C.PATCH_FRAMES:
        return X, yc, yk
    for start in range(0, n_frames - C.PATCH_FRAMES + 1, C.PATCH_HOP):
        sl = slice(start, start + C.PATCH_FRAMES)
        patch = cqt[:, sl]                       # [N_BINS, PATCH_FRAMES]
        lbls = frame_lbls[sl]                    # [PATCH_FRAMES]
        X.append(patch[None, :, :])              # add channel dim
        yc.append(lbls)
        yk.append(complexity_metrics(lbls))
    return X, yc, yk


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(include_alt: bool = False):
    os.makedirs(C.OUT_DIR, exist_ok=True)
    ann_index = index_annotations()

    audio_files = []
    for ext in ("*.wav", "*.flac", "*.mp3", "*.m4a", "*.ogg"):
        audio_files += glob.glob(os.path.join(C.AUDIO_DIR, "**", ext), recursive=True)
    audio_files = sorted(set(audio_files))

    print(f"Found {len(audio_files)} audio file(s) under {C.AUDIO_DIR}")
    print(f"Annotations indexed: {len(ann_index)} songs")
    print(f"include_alt (alternate takes): {include_alt}\n")
    if not audio_files:
        print("No audio found. Drop audio into beatles/audio/ and rerun.")
        return

    all_X, all_yc, all_yk, meta = [], [], [], []
    songs_seen = set()
    n_ok = n_noann = n_alt = n_short = 0

    for ap in audio_files:
        rel = os.path.relpath(ap, C.AUDIO_DIR)
        lab, song_id, score = match_audio(ap, ann_index)
        if lab is None:
            n_noann += 1
            continue  # single / foreign-language / outtake with no annotation
        if is_alternate(ap) and not include_alt:
            n_alt += 1
            continue  # alternate take: timing won't align with the annotation

        cqt = compute_cqt(ap)
        rows = parse_lab(lab)
        frame_lbls = frame_labels_from_lab(rows, cqt.shape[1])
        X, yc, yk = make_patches(cqt, frame_lbls)
        if not X:
            n_short += 1
            continue

        for k in range(len(X)):
            meta.append({"song_id": song_id, "audio": rel, "patch_index": k})
        all_X.extend(X)
        all_yc.extend(yc)
        all_yk.extend(yk)
        songs_seen.add(song_id)
        n_ok += 1
        print(f"  [ok]  {rel}  ->  {song_id}  ({score:.2f}) : {len(X)} patches")

    if not all_X:
        print("No patches produced -- nothing matched. Check audio/annotation names.")
        return

    X = np.stack(all_X).astype(np.float32)
    y_chord = np.stack(all_yc).astype(np.int64)
    y_cplx = np.stack(all_yk).astype(np.float32)

    np.save(os.path.join(C.OUT_DIR, "X.npy"), X)
    np.save(os.path.join(C.OUT_DIR, "y_chord.npy"), y_chord)
    np.save(os.path.join(C.OUT_DIR, "y_cplx.npy"), y_cplx)
    with open(os.path.join(C.OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print(f"Audio used:            {n_ok}  ({len(songs_seen)} distinct songs)")
    print(f"Skipped (no annot.):   {n_noann}")
    print(f"Skipped (alt takes):   {n_alt}" + ("" if include_alt else "  [use --include-alt to keep]"))
    print(f"Skipped (too short):   {n_short}")
    print(f"Patches: {X.shape[0]}")
    print(f"X        {X.shape}   {X.dtype}")
    print(f"y_chord  {y_chord.shape}   {y_chord.dtype}")
    print(f"y_cplx   {y_cplx.shape}   {y_cplx.dtype}")
    print(f"Saved to {C.OUT_DIR}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-alt", action="store_true",
                    help="also use alternate takes/sessions/demos (noisier labels)")
    args = ap.parse_args()
    main(include_alt=args.include_alt)

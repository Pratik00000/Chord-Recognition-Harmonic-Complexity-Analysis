"""
Match audio files to Isophonics chord annotations by title.

The audio in this project is dumped flat (e.g. beatles/audio/wav_files/) with
arbitrary numeric prefixes and take/mix suffixes, so we cannot rely on the
album-folder layout. Instead we fuzzy-match each file's title against all 180
annotations across every album.

We also flag whether a file is an ALTERNATE take/session/demo. Those recordings
are different performances from the official album master the annotation was
timed against, so their chord timestamps will not line up -- they are excluded
from training by default.
"""

from __future__ import annotations

import os
import re
import glob
from difflib import SequenceMatcher

from mtl import config as C

# Tokens that are noise for title matching (mixes, remaster years, languages).
_JUNK = re.compile(
    r"\b(rs\d+|rm\d+|si\d+|take|takes|mono|stereo|mix|remaster(ed)?|\d{4}|demo|"
    r"edit|version|remix|alternate|outtake|session|backing|track|instrumental|"
    r"reprise|us|uk|anthology|original|first|second|new)\b", re.I)

# Markers that identify a non-album (alternate) recording: different takes,
# documentary/film edits, and remix projects whose timing won't match the
# annotation timed against the original album master.
_ALT = re.compile(
    r"(rs\d+|rm\d+|si\d+|take|demo|outtake|anthology|original|session|"
    r"rehearsal|alternate|backing|movie|making|songtrack|naked)", re.I)

MATCH_THRESHOLD = 0.86


def _spaced(name: str) -> str:
    """Filename -> spaced title with parens and the leading index removed."""
    t = os.path.splitext(os.path.basename(name))[0].replace("_", " ")
    t = re.sub(r"\(.*?\)", " ", t)             # drop "(Remastered 2009)" etc.
    t = re.sub(r"^\s*\d+\s*[-_]*\s*", " ", t)   # drop leading "102_" / "05_-_"
    return t


def _norm(name: str) -> str:
    """Normalised alphanumeric signature for fuzzy comparison."""
    t = _JUNK.sub(" ", _spaced(name))
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def is_alternate(name: str) -> bool:
    """True if the filename looks like an alternate take/session/demo."""
    return bool(_ALT.search(_spaced(name)))


def index_annotations() -> list:
    """Return [(norm_title, song_id, lab_path), ...] for all chord annotations.

    song_id is "<album>/<lab basename>" -- a stable per-song key used for
    song-level train/val splitting.
    """
    index = []
    for album in sorted(os.listdir(C.CHORDLAB_DIR)):
        album_path = os.path.join(C.CHORDLAB_DIR, album)
        if not os.path.isdir(album_path):
            continue
        for fname in sorted(os.listdir(album_path)):
            if fname.lower().endswith(".lab"):
                song_id = f"{album}/{os.path.splitext(fname)[0]}"
                index.append((_norm(fname), song_id,
                              os.path.join(album_path, fname)))
    return index


def match_audio(audio_path: str, index: list):
    """Best annotation for an audio file.

    Returns (lab_path, song_id, score) or (None, None, score) if nothing
    clears MATCH_THRESHOLD.
    """
    sig = _norm(audio_path)
    best_r, best = 0.0, None
    for asig, song_id, lab_path in index:
        if not asig:
            continue
        if sig == asig:
            return lab_path, song_id, 1.0
        r = SequenceMatcher(None, sig, asig).ratio()
        # Prefix containment is a strong signal: "I Want You (She's So Heavy)"
        # -> annotation "I Want You". A plain substring is NOT enough -- that
        # would wrongly snap "Thank You Girl" onto "Girl".
        short, lng = sorted((sig, asig), key=len)
        if len(short) >= 5 and lng.startswith(short):
            r = max(r, 0.92)
        if r > best_r:
            best_r, best = r, (lab_path, song_id)
    if best_r >= MATCH_THRESHOLD:
        return best[0], best[1], best_r
    return None, None, best_r

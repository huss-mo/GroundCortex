"""Text identity for experiences.

``canonicalize`` and ``chunk_uid`` turn a piece of text into a stable,
machine-independent identity. Identical visible text produces the same
``chunk_uid`` regardless of line endings (CRLF / CR / LF) or Unicode
normalisation form (NFC / NFD).

These two functions are a cross-implementation contract shared with other
systems that hash text the same way: do not change them. Canonicalisation is
deliberately minimal - exactly two steps, no stripping, no whitespace
collapsing, no case folding.
"""
from __future__ import annotations

import hashlib
import unicodedata


def canonicalize(t: str) -> str:
    """Normalise line endings to LF, then the Unicode form to NFC. Nothing else."""
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = unicodedata.normalize("NFC", t)
    return t


def chunk_uid(body: str) -> str:
    """SHA-256 hex of the canonicalised text, UTF-8 encoded."""
    return hashlib.sha256(canonicalize(body).encode("utf-8")).hexdigest()

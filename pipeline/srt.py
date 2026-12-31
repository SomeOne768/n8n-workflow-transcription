"""Construction / lecture de fichiers SRT à partir des segments transcrits."""
from __future__ import annotations

import re
import textwrap
from typing import Any

LINE_WIDTH = 42       # caractères max par ligne de sous-titre
MAX_LINES = 2         # lignes max par bulle SRT


def format_ts(seconds: float) -> str:
    """0-based seconds -> 'HH:MM:SS,mmm' (format SRT)."""
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def wrap_text(text: str, width: int = LINE_WIDTH) -> list[str]:
    return textwrap.wrap(
        text, width=width, break_long_words=False, break_on_hyphens=False,
        replace_whitespace=False,
    ) or [""]


def _split_long_entry(entry: dict[str, Any], depth: int = 0) -> list[dict[str, Any]]:
    """Coupe une bulle en deux si son texte déborde sur plus de MAX_LINES lignes."""
    if depth >= 4:
        return [entry]
    lines = wrap_text(entry["text"])
    words = entry["text"].split()
    if len(lines) <= MAX_LINES or len(words) < 4:
        return [entry]
    mid = len(words) // 2
    span = entry["end"] - entry["start"]
    per_word = span / len(words)
    cut = entry["start"] + per_word * mid
    left = {**entry, "end": cut, "text": " ".join(words[:mid])}
    right = {**entry, "start": cut, "text": " ".join(words[mid:])}
    return _split_long_entry(left, depth + 1) + _split_long_entry(right, depth + 1)


def fix_overlaps(entries: list[dict[str, Any]]) -> None:
    """Supprime les chevauchements entre bulles consécutives (in place)."""
    for prev, nxt in zip(entries, entries[1:]):
        if prev["end"] > nxt["start"]:
            prev["end"] = nxt["start"]


TS_RE = re.compile(
    r"(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})"
)


def _parse_ts(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(content: str) -> list[dict[str, Any]]:
    """Parse un fichier SRT en liste de {'start', 'end', 'text'} (secondes)."""
    entries: list[dict[str, Any]] = []
    for block in re.split(r"\n\s*\n", content.strip()):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        i = 1 if lines[0].strip().isdigit() else 0
        match = TS_RE.search(lines[i])
        if not match:
            continue
        g = match.groups()
        entries.append({
            "start": _parse_ts(*g[:4]),
            "end": _parse_ts(*g[4:]),
            "text": " ".join(lines[i + 1:]),
        })
    entries.sort(key=lambda e: e["start"])
    return entries


def build_srt(entries: list[dict[str, Any]]) -> str:
    """entries : liste de {'start', 'end', 'text'} triée par start (secondes)."""
    blocks: list[str] = []
    index = 1
    for entry in entries:
        for part in _split_long_entry(entry):
            if part["end"] <= part["start"]:
                continue
            block = "\n".join([
                str(index),
                f"{format_ts(part['start'])} --> {format_ts(part['end'])}",
                *wrap_text(part["text"]),
                "",
            ])
            blocks.append(block)
            index += 1
    return "\n".join(blocks)

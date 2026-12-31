"""Règles d'amélioration d'un SRT existant (commande `enhance` à part).

Appliquées dans cet ordre :
  1. fusion des bulles voisines (écart < gap) si le texte fusionné tient
     en <= max_lines lignes de `width` caractères
  2. durée minimale d'affichage (min_dur) — sans chevaucher la bulle suivante
  3. découpe des bulles trop longues (durée > max_dur ou > max_lines lignes)
     au point de ponctuation le plus proche du milieu ; mi-mot en secours
"""
from __future__ import annotations

from typing import Any

from .srt import fix_overlaps, wrap_text

# Ponctuation après laquelle on préfère couper une bulle (arabe + latin)
PUNCTUATION = set(",.،;؛:!?؟…‐-—‐\"'")


def _best_cut(text: str) -> int | None:
    """Index de coupe (après une ponctuation) le plus proche du milieu du texte."""
    n = len(text)
    if n < 4:
        return None
    target = n // 2
    window = max(4, n // 3)
    best: int | None = None
    best_dist = n
    for i, ch in enumerate(text):
        if ch in PUNCTUATION and abs(i - target) < window:
            dist = abs(i - target)
            if dist < best_dist:
                best_dist = dist
                best = i + 1
    if best is not None:
        while best < n and text[best] == " ":
            best += 1
        if 0 < best < n:
            return best
    return None


def _split_entry(
    entry: dict[str, Any],
    max_dur: float,
    width: int,
    max_lines: int,
    depth: int = 0,
) -> list[dict[str, Any]]:
    if depth > 6:
        return [entry]
    dur = entry["end"] - entry["start"]
    if dur <= max_dur and len(wrap_text(entry["text"], width)) <= max_lines:
        return [entry]

    cut = _best_cut(entry["text"])
    if cut is None:  # secours : mi-mot
        words = entry["text"].split()
        if len(words) < 2:
            return [entry]
        cut = len(" ".join(words[: len(words) // 2])) + 1
        cut = min(cut, len(entry["text"]))

    frac = cut / max(1, len(entry["text"]))
    t_cut = entry["start"] + dur * frac
    left = {**entry, "end": t_cut, "text": entry["text"][:cut].strip()}
    right = {**entry, "start": t_cut, "text": entry["text"][cut:].strip()}
    if not left["text"] or not right["text"]:
        return [entry]
    return _split_entry(left, max_dur, width, max_lines, depth + 1) + _split_entry(
        right, max_dur, width, max_lines, depth + 1
    )


def enhance_entries(
    entries: list[dict[str, Any]],
    min_dur: float = 1.2,
    max_dur: float = 7.0,
    gap: float = 0.4,
    width: int = 42,
    max_lines: int = 2,
) -> list[dict[str, Any]]:
    """Applique les règles de lisibilité. Retourne une nouvelle liste triée."""
    # 0. Supprime les bulles vides (silences) ----------------------------------------------
    entries = sorted(
        (dict(e) for e in entries if e["text"].strip()), key=lambda e: e["start"]
    )

    # 1. Fusion des bulles proches ------------------------------------------------------------
    merged: list[dict[str, Any]] = []
    for entry in entries:
        if merged:
            last = merged[-1]
            gap_s = entry["start"] - last["end"]
            joined = (last["text"] + " " + entry["text"]).strip()
            if 0 <= gap_s < gap and len(wrap_text(joined, width)) <= max_lines:
                last["end"] = entry["end"]
                last["text"] = joined
                continue
        merged.append(entry)

    # 2. Durée minimale d'affichage -----------------------------------------------------------
    for i, entry in enumerate(merged):
        dur = entry["end"] - entry["start"]
        if dur < min_dur:
            new_end = entry["start"] + min_dur
            if i + 1 < len(merged):
                new_end = min(new_end, merged[i + 1]["start"] - 0.05)
            if new_end > entry["start"]:
                entry["end"] = new_end

    # 3. Découpe des bulles trop longues -------------------------------------------------------
    out: list[dict[str, Any]] = []
    for entry in merged:
        out.extend(_split_entry(entry, max_dur, width, max_lines))

    out.sort(key=lambda e: e["start"])
    fix_overlaps(out)
    return out

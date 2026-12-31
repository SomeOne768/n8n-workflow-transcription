"""Transcription audio (ASR) via l'API Mistral — famille Voxtral."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .client import API_BASE, auth_headers, post_multipart_with_retry


@dataclass
class TranscriptSegment:
    start: float  # secondes, relatif au début du morceau
    end: float
    text: str


def transcribe_chunk(
    api_key: str,
    model: str,
    audio_path: Path,
    language: str = "ar",
    chunk_duration: float | None = None,
) -> list[TranscriptSegment]:
    """Transcrit un morceau audio. Retourne les segments avec timestamps
    (relatifs au morceau) au format verbose_json de l'API."""
    with open(audio_path, "rb") as fh:
        payload = post_multipart_with_retry(
            f"{API_BASE}/audio/transcriptions",
            headers=auth_headers(api_key),
            data={
                "model": model,
                "language": language,
                "response_format": "verbose_json",
                # indispensable pour obtenir les timestamps par segment
                "timestamp_granularities": "segment",
                "temperature": "0",
            },
            files={"file": (audio_path.name, fh, "audio/wav")},
        )

    segments: list[TranscriptSegment] = []
    for seg in payload.get("segments") or []:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                start=float(seg.get("start", 0.0)),
                end=float(seg.get("end", 0.0)),
                text=text,
            )
        )

    # Fallback : si l'API ne renvoie que du texte brut, un seul segment
    # couvrant tout le morceau.
    if not segments:
        text = (payload.get("text") or "").strip()
        if text:
            end = chunk_duration or float(payload.get("duration") or 0.0)
            segments.append(TranscriptSegment(start=0.0, end=end, text=text))

    return segments

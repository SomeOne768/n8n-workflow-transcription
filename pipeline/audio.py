"""Étape ffmpeg/ffprobe : extraction de l'audio et découpage en tranches."""
from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class AudioError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise AudioError(
            f"Outil(s) introuvable(s) : {', '.join(missing)}. "
            "Installe ffmpeg (ex: sudo apt install ffmpeg) puis réessaie."
        )


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AudioError(
            f"Commande échouée : {' '.join(cmd)}\n{proc.stderr[-2000:]}"
        )


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip())


def extract_audio(video: Path, wav: Path) -> float:
    """Extrait la piste audio en WAV 16 kHz mono (format idéal pour l'ASR).

    Retourne la durée de l'audio en secondes.
    """
    run([
        "ffmpeg", "-y", "-i", str(video),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav),
    ])
    return probe_duration(wav)


@dataclass
class AudioChunk:
    path: Path
    duration: float  # durée réelle du fichier (ffprobe), en secondes
    offset: float    # position de début dans l'audio complet, en secondes


def split_audio(wav: Path, out_dir: Path, segment_min: float) -> list[AudioChunk]:
    """Découpe le WAV en tranches d'environ ``segment_min`` minutes.

    Si la dernière tranche ferait moins de 30 s, la durée totale est
    répartie sur une tranche de moins (évite les tranches trop courtes,
    mauvaises pour l'ASR).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    total = probe_duration(wav)
    segment_seconds = segment_min * 60.0

    n = max(1, math.ceil(total / segment_seconds))
    if n > 1 and (total - (n - 1) * segment_seconds) < 30.0:
        n -= 1
    seg_len = total / n

    pattern = out_dir / "seg_%03d.wav"
    run([
        "ffmpeg", "-y", "-i", str(wav),
        "-f", "segment", "-segment_time", f"{seg_len:.3f}",
        "-reset_timestamps", "1",
        "-c:a", "pcm_s16le",
        str(pattern),
    ])

    chunks: list[AudioChunk] = []
    offset = 0.0
    for path in sorted(out_dir.glob("seg_*.wav")):
        duration = probe_duration(path)
        chunks.append(AudioChunk(path=path, duration=duration, offset=offset))
        offset += duration
    return chunks

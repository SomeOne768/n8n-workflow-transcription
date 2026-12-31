#!/usr/bin/env python3
"""Transcription vidéo -> SRT arabe avec tashkīl (harakates).

Pipeline :
  1. ffmpeg extrait l'audio (WAV 16 kHz mono)
  2. ffmpeg découpe en tranches de --segment-min minutes (défaut 10)
  3. chaque tranche est transcrite par Voxtral (API Mistral)
       -> sauvegardé dans out/<nom>/asr/asr_XXX.json
  4. chaque segment de texte est diacritisé (tashkīl) par mistral-5-flash
       -> sauvegardé dans out/<nom>/tashkeel/tk_XXX_YYYY.txt
  5. assemblage final, écrit UNE SEULE FOIS à la fin :
       -> out/<nom>/<nom>.srt / .txt / .segments.json

Chaque étape a sa propre sauvegarde : en cas de crash, on relance la même
commande et seules les étapes manquantes sont recalculées. Aucun fichier de
résultat n'est modifié après coup.

Usage :
  python transcribe.py episode.mkv --segment-min 10
  python transcribe.py episode.mp4 --mock        # test hors-ligne du pipeline
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from pipeline.asr import TranscriptSegment, transcribe_chunk
from pipeline.audio import (
    AudioError,
    extract_audio,
    require_ffmpeg,
    split_audio,
)
from pipeline.srt import build_srt, fix_overlaps
from pipeline.tashkeel import diacritize

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("transcribe")

MOCK_TEXTS = [
    "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
    "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ",
    "الرَّحْمَٰنِ الرَّحِيمِ",
    "مَالِكِ يَوْمِ الدِّينِ",
    "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ",
]


def mock_segments(duration: float) -> list[TranscriptSegment]:
    """Segments factices pour tester le pipeline sans clé API (--mock)."""
    segs: list[TranscriptSegment] = []
    t, i = 0.0, 0
    while t < duration:
        d = min(4.0, duration - t)
        segs.append(TranscriptSegment(start=t, end=t + d, text=MOCK_TEXTS[i % len(MOCK_TEXTS)]))
        t += d
        i += 1
    return segs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Vidéo -> SRT arabe avec harakat (Voxtral + tashkīl Mistral)."
    )
    p.add_argument("video", help="chemin de la vidéo (mkv, mp4, ...)")
    p.add_argument("--segment-min", type=float, default=10.0,
                   help="durée des tranches audio en minutes (défaut: 10)")
    p.add_argument("--workers", type=int, default=4,
                   help="appels API en parallèle (défaut: 4)")
    p.add_argument("--out", default="out", help="dossier de sortie (défaut: out/)")
    p.add_argument("--asr-model", default="voxtral-small-transcribe-3-1",
                   help="modèle de transcription Mistral (défaut: voxtral-small-transcribe-3-1)")
    p.add_argument("--tashkeel-model", default="mistral-5-flash",
                   help="modèle LLM pour le tashkīl (défaut: mistral-5-flash)")
    p.add_argument("--language", default="ar", help="langue audio (défaut: ar)")
    p.add_argument("--keep-audio", action="store_true",
                   help="conserve les fichiers WAV intermédiaires (out/<nom>/work/)")
    p.add_argument("--mock", action="store_true",
                   help="simule les appels API (test du pipeline hors-ligne, sans clé)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv()
    api_key = os.getenv("MISTRAL_API_KEY", "")
    if not args.mock and not api_key:
        sys.exit("❌ MISTRAL_API_KEY manquante — copie .env.example en .env et remplis-la.")

    video = Path(args.video)
    if not video.is_file():
        sys.exit(f"❌ Vidéo introuvable : {video}")

    try:
        require_ffmpeg()
    except AudioError as exc:
        sys.exit(f"❌ {exc}")

    # Chaque étape a son propre dossier de sauvegarde (reprise granulaire) ----
    out_dir = Path(args.out) / video.stem
    asr_dir = out_dir / "asr"        # étape 3 : sortie Voxtral par tranche
    tk_dir = out_dir / "tashkeel"    # étape 4 : sortie LLM par segment
    work_dir = out_dir / "work"      # WAV intermédiaires (ffmpeg)
    for d in (asr_dir, tk_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Extraction audio -------------------------------------------------
    print(f"[1/4] Extraction audio de {video.name} ...")
    wav = work_dir / "audio.wav"
    try:
        duration = extract_audio(video, wav)
    except AudioError as exc:
        sys.exit(f"❌ {exc}")
    print(f"      durée totale : {duration / 60:.1f} min")

    # 2. Découpage en tranches ---------------------------------------------
    print(f"[2/4] Découpage en tranches de {args.segment_min:g} min ...")
    try:
        chunks = split_audio(wav, work_dir, args.segment_min)
    except AudioError as exc:
        sys.exit(f"❌ {exc}")
    print(f"      {len(chunks)} tranche(s) : "
          + ", ".join(f"{c.duration / 60:.1f} min" for c in chunks))

    # 3. Transcription ASR (parallèle, sauvegarde dans asr/) ---------------
    print(f"[3/4] Transcription ASR ({args.asr_model}) -> {asr_dir.name}/ ...")
    chunk_segments: dict[int, list[TranscriptSegment]] = {}

    def do_asr(ci: int, chunk) -> tuple[int, list[TranscriptSegment]]:
        cache = asr_dir / f"asr_{ci:03d}.json"
        if cache.is_file():
            data = json.loads(cache.read_text(encoding="utf-8"))
            return ci, [TranscriptSegment(**s) for s in data]
        if args.mock:
            segs = mock_segments(chunk.duration)
        else:
            segs = transcribe_chunk(
                api_key, args.asr_model, chunk.path, args.language,
                chunk_duration=chunk.duration,
            )
        cache.write_text(
            json.dumps([s.__dict__ for s in segs], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return ci, segs

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(do_asr, i, c): i for i, c in enumerate(chunks)}
        done = 0
        for fut in as_completed(futures):
            ci, segs = fut.result()
            chunk_segments[ci] = segs
            done += 1
            print(f"      tranche {ci:03d} : {len(segs)} segment(s)  ({done}/{len(chunks)})")

    # Aplatir en (start, end, text) globaux grâce aux offsets ffprobe
    tasks: list[tuple[int, int, float, float, str]] = []
    for ci in sorted(chunk_segments):
        offset = chunks[ci].offset
        for j, seg in enumerate(chunk_segments[ci]):
            tasks.append((ci, j, offset + seg.start, offset + seg.end, seg.text))

    # 4. Tashkīl (parallèle, sauvegarde dans tashkeel/) ----------------------
    print(f"[4/4] Tashkīl ({args.tashkeel_model}) -> {tk_dir.name}/ sur {len(tasks)} segment(s) ...")

    def do_tashkeel(task) -> dict:
        ci, j, gs, ge, text = task
        cache = tk_dir / f"tk_{ci:03d}_{j:04d}.txt"
        if cache.is_file():
            out_text = cache.read_text(encoding="utf-8")
        elif args.mock:
            out_text = text
        else:
            out_text = diacritize(api_key, args.tashkeel_model, text)
        # Filet de sécurité : jamais de bulle vide -> on garde le texte brut
        if not out_text.strip() and text.strip():
            log.warning("segment %03d/%04d vide après tashkīl → texte brut conservé", ci, j)
            out_text = text
        cache.write_text(out_text, encoding="utf-8")
        return {"start": gs, "end": ge, "text": out_text, "raw": text}

    entries: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(do_tashkeel, t) for t in tasks]
        done = 0
        for fut in as_completed(futures):
            entries.append(fut.result())
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"      {done}/{len(tasks)} segment(s) diacritisés")

    # 5. Assemblage final (écrit une seule fois) -------------------------------
    entries.sort(key=lambda e: e["start"])
    fix_overlaps(entries)

    srt_path = out_dir / f"{video.stem}.srt"
    txt_path = out_dir / f"{video.stem}.txt"
    json_path = out_dir / f"{video.stem}.segments.json"
    srt_path.write_text(build_srt(entries), encoding="utf-8")
    txt_path.write_text("\n".join(e["text"] for e in entries) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.keep_audio:
        shutil.rmtree(work_dir, ignore_errors=True)

    vides = sum(1 for e in entries if not e["text"].strip())
    print(f"✅ Terminé : {len(entries)} bulles SRT ({vides} vide(s))")
    print(f"   asr       : {asr_dir}/")
    print(f"   tashkeel  : {tk_dir}/")
    print(f"   SRT       : {srt_path}")
    print(f"   TXT       : {txt_path}")
    print(f"   DEBUG     : {json_path}")
    print("   → lis la vidéo dans VLC/mpv avec le .srt à côté (même nom).")


if __name__ == "__main__":
    main()

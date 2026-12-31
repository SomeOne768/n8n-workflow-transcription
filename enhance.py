#!/usr/bin/env python3
"""Améliore un fichier .srt existant (étape à part, après transcribe.py).

Règles appliquées : fusion des bulles proches, durée min/max d'affichage,
découpe des longues bulles sur la ponctuation (jamais au milieu d'un mot si
possible), re-wrap à 42 caractères.

Usage :
  python enhance.py out/episode/episode.srt
      -> écrit out/episode/episode.enhanced.srt
  python enhance.py out/episode/episode.srt --in-place
      -> réécrit le fichier d'origine
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.enhance import enhance_entries
from pipeline.srt import build_srt, parse_srt


def main() -> None:
    p = argparse.ArgumentParser(
        description="Améliore un .srt existant (bulles plus lisibles, coupes propres)."
    )
    p.add_argument("srt", help="chemin du fichier .srt à améliorer")
    p.add_argument("--in-place", action="store_true",
                   help="réécrit le fichier d'entrée au lieu de créer .enhanced.srt")
    p.add_argument("--min-dur", type=float, default=1.2,
                   help="durée min d'une bulle en secondes (défaut: 1.2)")
    p.add_argument("--max-dur", type=float, default=7.0,
                   help="durée max d'une bulle en secondes (défaut: 7.0)")
    p.add_argument("--gap", type=float, default=0.4,
                   help="fusionne deux bulles si l'écart < gap secondes (défaut: 0.4)")
    p.add_argument("--width", type=int, default=42,
                   help="largeur max d'une ligne de sous-titre (défaut: 42)")
    args = p.parse_args()

    src = Path(args.srt)
    if not src.is_file():
        sys.exit(f"❌ Fichier introuvable : {src}")

    entries = parse_srt(src.read_text(encoding="utf-8"))
    if not entries:
        sys.exit(f"❌ Aucune bulle SRT trouvée dans {src}")
    print(f"📖 {len(entries)} bulles en entrée")

    out_entries = enhance_entries(
        entries,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        gap=args.gap,
        width=args.width,
    )
    print(f"✨ {len(out_entries)} bulles en sortie")

    dest = src if args.in_place else src.with_suffix(".enhanced.srt")
    dest.write_text(build_srt(out_entries), encoding="utf-8")
    print(f"✅ Écrit : {dest}")


if __name__ == "__main__":
    main()

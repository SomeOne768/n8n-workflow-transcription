# Transcription vidéo → SRT arabe avec tashkīl (harakates)

Pipeline local en Python : à partir d'une vidéo (épisode de série en arabe MSA),
produit **un seul fichier `.srt` avec harakat**, prêt à être lu dans VLC/mpv
à côté de la vidéo originale.

## Pipeline

```
vidéo → ffmpeg : audio WAV 16 kHz mono
      → ffmpeg : tranches de X min (défaut 10, configurable)
      → Voxtral Small Transcribe 3.1 (API Mistral) par tranche, en parallèle
        → segments avec timestamps (verbose_json, language=ar)
      → mistral-5-flash : tashkīl de chaque segment
        (prompt strict « ajoute tous les harakat, ne change aucune lettre »,
         réponse acceptée telle quelle)
      → fusion : offset cumulé des durées ffprobe → un seul .srt
```

## Prérequis

- Python ≥ 3.11 + `pip install -r requirements.txt`
- `ffmpeg` et `ffprobe` installés sur la machine
- Une clé API Mistral (variable `MISTRAL_API_KEY`)

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # puis mets ta MISTRAL_API_KEY dans .env
```

## Usage

```bash
python transcribe.py episode01.mkv
python transcribe.py episode01.mkv --segment-min 5 --workers 8
python transcribe.py episode01.mkv --mock     # test du pipeline sans clé API
```

Sorties dans `out/<nom_video>/` — **chaque étape est sauvegardée à part**, aucun
fichier de résultat n'est modifié après coup (reprise granulaire après un crash) :

| Fichier / dossier | Description |
|---|---|
| `asr/asr_XXX.json` | étape Voxtral : transcription + timestamps par tranche |
| `tashkeel/tk_XXX_YYYY.txt` | étape LLM : texte diacritisé par segment |
| `<nom>.srt` | sous-titres finaux, **avec harakat**, écrits une seule fois à la fin |
| `<nom>.txt` | transcript complet (texte diacritisé) |
| `<nom>.segments.json` | segments bruts + diacritisés + timestamps (debug) |
| `work/` | WAV intermédiaires (supprimés sauf `--keep-audio`) |

## Options

| Option | Défaut | Description |
|---|---|---|
| `--segment-min` | `10` | durée des tranches audio en minutes |
| `--workers` | `4` | nombre d'appels API en parallèle |
| `--out` | `out` | dossier de sortie |
| `--asr-model` | `voxtral-small-transcribe-3-1` | modèle de transcription |
| `--tashkeel-model` | `mistral-5-flash` | modèle LLM pour le tashkīl |
| `--language` | `ar` | langue de l'audio |
| `--keep-audio` | off | conserve les WAV intermédiaires |
| `--mock` | off | simule les appels API (test hors-ligne) |

> En cas de crash, relance la même commande : `asr/` et `tashkeel/` servent de
> cache, seules les étapes manquantes sont recalculées.

## Lecture des sous-titres

Renomme ou place le `.srt` à côté de la vidéo avec le **même nom de base**
(ex: `episode01.mkv` + `episode01.srt`), puis ouvre la vidéo dans VLC ou mpv :
les sous-titres se chargent automatiquement.

## Avec le Makefile

```bash
make transcript FILE=episode.mp4                          # vidéo -> SRT avec harakat
make transcript FILE=episode.mp4 SEGMENT_MIN=5 WORKERS=8 # options
make enhance_transcription FILE=episode.mp4               # améliore le SRT (étape à part)
```

`enhance_transcription` produit `out/episode/episode.enhanced.srt`.

## Améliorer un SRT existant (commande à part)

`enhance.py` fonctionne sur n'importe quel `.srt` déjà produit (ou un autre) :

```bash
.venv/bin/python enhance.py out/episode/episode.srt
# -> out/episode/episode.enhanced.srt
.venv/bin/python enhance.py out/episode/episode.srt --in-place   # réécrit l'original
```

Règles appliquées : suppression des bulles vides, fusion des bulles séparées de
moins de 0,4 s, durée minimale 1,2 s / maximale 7 s par bulle, découpe des longues
bulles **sur la ponctuation** (jamais au milieu d'un mot si possible), lignes de
max 42 caractères.

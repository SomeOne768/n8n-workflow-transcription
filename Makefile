# Variables surchargeables en ligne de commande, ex:
#   make transcript FILE=episode.mp4 SEGMENT_MIN=5 WORKERS=8
FILE        ?= episode.mp4
SEGMENT_MIN ?= 10
WORKERS     ?= 4
NAME        := $(basename $(notdir $(FILE)))

.PHONY: transcript enhance_transcription clean

# Étape 1 : vidéo -> SRT arabe avec harakat
transcript:
	.venv/bin/python transcribe.py $(FILE) --segment-min $(SEGMENT_MIN) --workers $(WORKERS)

# Étape 2 : améliore le SRT produit (fusion, durées min/max, coupes sur ponctuation)
enhance_transcription:
	.venv/bin/python enhance.py out/$(NAME)/$(NAME).srt

clean:
	rm -rf out/

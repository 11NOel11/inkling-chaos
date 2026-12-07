# `make` rebuilds every number and figure from the raw replies in results/.
all: score site readme figures
score:   ; python3 code/score/score.py
site: probe/items/probe.jsonl ; python3 code/score/make_site_data.py
readme:  ; python3 code/score/make_readme.py
figures: ; python3 code/score/make_training_fig.py
# Probe follow-up (open models): `uv run --extra probe make probe` rebuilds probe/TABLES.md from data/results/probe/.
probe/items/probe.jsonl: ; python3 probe/gen_items.py --labels data/items/atlas_pilot/labels.jsonl --out-dir probe/items
probe: probe/items/probe.jsonl ; python3 probe/make_tables.py
.PHONY: all score site readme figures probe

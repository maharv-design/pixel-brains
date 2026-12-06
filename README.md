# Pixel Brains

An isometric pixel-art world where plants grow, spread, compete and (soon) evolve, and you hike
through it looking for them. Every plant starts out unknown: forage a sample, carry it back to
your lab, and study it to learn what it is. Calm, no fail state.

The machine learning is built from scratch in Python and numpy (no ML libraries): evolving
plants, plant brains, the underground network of roots and fungi, a field-guide classifier you
train yourself, and later animals. See [PLAN.md](PLAN.md) for the full plan and progress.

## Run it

Needs Python 3.12+.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py
```

On Windows you can also double-click `run.bat` once the `.venv` is set up.

## Layout

- `sim/` the world: terrain, plants, weather, fire, floods, trails, the journal
- `render/` drawing: the isometric ground, plant art, shadows, life and atmosphere
- `ui/` the HUD, inspector and journal screens
- `tools/` scripts that fetch and build the real plant data in `data/`

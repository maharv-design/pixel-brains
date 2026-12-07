# Sounds

The sound files the game plays. Which file plays for what, and how loud, is set in
`data/sounds.toml`; this folder just holds the files (`.wav` or `.ogg`).

The files here now are simple placeholders made by `tools/make_placeholder_sounds.py` (listed in
`placeholders.txt`). To use a real recording, save it here under the same name and take its name
out of `placeholders.txt` (so the tool never remakes it), or add it under a new name and point
the entry in `data/sounds.toml` at it.

## Adding a sound for something new

1. If the game doesn't announce the happening yet, add a line where it happens:
   `world.events.emit("kind", x, y, detail)`, and list the kind in `KINDS` in `sim/events.py`.
2. Add an `[events.kind]` entry to `data/sounds.toml` with its file(s).
3. For a background loop that depends on where you are (wind in the pines, surf on a beach), add
   a layer to `audio/ambience.py` and an `[ambient.name]` entry.

Tips: keep event sounds short and quiet (it's a calm game); give often-heard sounds (footsteps,
pages) two or three versions so they don't get repetitive; loops should be 8-20 seconds and loop
without a click. M turns the sound off and on while playing; `SOUND = False` in `config.py`
turns it off for good.

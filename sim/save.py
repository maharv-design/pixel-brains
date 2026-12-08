"""Saving and loading the game: the world, where you are, and your journal.

One save file (config.SAVE_PATH), written when you quit, every few minutes while you play
(config.AUTOSAVE_MINUTES) and when you press F5. The next time you start the game it carries
on from there. F9, pressed twice, deletes it and starts over: a new world and an empty journal.

The journal and the world are kept as two separate parts of the file. The journal is yours
(it already carries over to a new world), so it's the part that must never be lost: if the
world can't be read back (say the game's code changed a lot since it was saved), you keep
your journal and start a fresh world with the same seed.

A save that can't be read back (out of date or damaged) is deleted straight away: there's no
point keeping it. Whatever could be read (usually the journal) is saved again in the new file.

Everything is saved whole with pickle, compressed. Before saving, the day's waiting chores are
finished (some are half-run generators, which can't be saved), and the two links from the
simulation to the screen (the renderer's perch finder, the field guide's eyes) are left out;
main.py puts them back.
"""
import os
import pickle
import time
import zlib

import config

VERSION = 1                  # the file layout (not the game's version)


def exists(path=None):
    return os.path.exists(path or config.SAVE_PATH)


def save(world, journal, player, settings, path=None):
    """Write the game to disk (safely: a half-written file never replaces a good one).
    settings: small things to restore (speed, overlay, zoom...). Returns seconds taken."""
    path = path or config.SAVE_PATH
    start = time.perf_counter()
    world._run_chores(None)                       # (finish the day's half-done chores first)
    perch, look, names = world.critters.perch_spot, journal.look, journal._names
    world.critters.perch_spot, journal.look, journal._names = None, None, {}
    try:
        parts = {
            "version": VERSION,
            "saved_at": time.time(),
            "seed": world.seed,
            "journal": pickle.dumps(journal, protocol=5),
            "world": pickle.dumps((world, player, settings), protocol=5),
        }
    finally:
        world.critters.perch_spot, journal.look, journal._names = perch, look, names
    data = zlib.compress(pickle.dumps(parts, protocol=5), 1)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return time.perf_counter() - start


def delete(path=None):
    """Delete the saved game (and any half-written one). Returns whether there was one."""
    path = path or config.SAVE_PATH
    had = os.path.exists(path)
    for p in (path, path + ".tmp"):
        if os.path.exists(p):
            os.remove(p)
    return had


def load(path=None):
    """Read a saved game. Returns (journal, world, player, settings, problem): journal is None
    if there is no usable save at all; world, player and settings are None if only the
    journal could be read back. problem says what went wrong, if anything."""
    path = path or config.SAVE_PATH
    journal, world, player, settings, problem = _read(path)
    if problem:
        delete(path)                              # (an outdated or broken save: no use keeping it)
    return journal, world, player, settings, problem


def _read(path):
    try:
        with open(path, "rb") as f:
            parts = pickle.loads(zlib.decompress(f.read()))
        if parts.get("version") != VERSION:
            return None, None, None, None, "the save file is from a different version"
        journal = pickle.loads(parts["journal"])
    except Exception as e:                        # (missing, damaged, or unreadable)
        return None, None, None, None, f"couldn't read the save ({type(e).__name__})"
    try:
        world, player, settings = pickle.loads(parts["world"])
    except Exception as e:
        return journal, None, None, None, f"couldn't read the saved world ({type(e).__name__})"
    return journal, world, player, settings, None

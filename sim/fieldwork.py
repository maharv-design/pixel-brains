"""Animal research out in the field (PLAN.md 19b): watching animals, recording their calls,
and taking the signs they leave. Everything goes in your field notebook (sim/journal.py) to be
studied at the lab, which names the animal once it has a few records of it.

  Watching (hold Q, pointing at an animal): you have to be close enough without spooking it.
    Closer is quicker; walking about while you watch is slow going (and animals notice
    movement). Once you've watched long enough your notes go in the notebook, and as long as you
    keep watching, every new thing it does is added to them: its behaviors to witness.
  Calls (C): the calls you hear are real animals nearby. Press C within a few seconds of one to
    record it (the nearest, newest call in earshot).
  Signs (E on tracks, droppings, feathers, a pellet, a kill, a midden): sim/signs.py.

The animal field guide (sim/guide.py, ANIMAL_FEATURES) learns from the animals you watched:
what you could see of each one (animal_look) and what the lab said it was.
"""
import math
from collections import deque

import numpy as np

from sim import critter_brain as CB
from sim import signs as SG
from sim.critters import (EVENT_CALL, FEMALE, FLY, GROWN, KINDS, behaviors, event_behavior)
from sim.journal import REACH, AnimalRecord
from sim.things import compass

WATCH_REACH = 14.0           # tiles: farther than this you can't make it out
CLOSE = 5.0                  # tiles: at this distance or closer, watching is quickest
WATCH_TIME = 4.0             # seconds of watching close up, standing still, for your notes
MOVING = 0.3                 # ...walking about while you watch, this much as quick
DARK = 0.5                   # ...in the dark
RECORD_WINDOW = 5.0          # seconds after a call you can still catch it with C
HEAR = 18.0                  # tiles: calls farther off are too faint to record
SPOOKED = 1.2                # an animal fleeing within this many flight distances fled from you

SEASONS = ("spring", "summer", "autumn", "winter")


def season_of(world):
    phase = world.climate.phase(world.time)
    return SEASONS[min(3, int(((phase + 0.06) % 1) * 4))]


def time_of(world):
    hour = (world.time % 1) * 24
    if 5 <= hour < 8 or 18 <= hour < 21:
        return "dusk"
    return "day" if 8 <= hour < 18 else "night"


def animal_look(world, s, rng=None):
    """What the animal field guide sees of animal s (in the order of guide.ANIMAL_FEATURES):
    its size, its colors (a hen mallard, a white winter hare), where it is and when. A little
    noise: light and distance change how a color looks."""
    rng = rng or np.random.default_rng()
    c = world.critters
    k = c.kinds[c.kind[s]]
    phase = world.climate.phase(world.time)
    colors = k.colors
    if k.winter_colors and (phase >= 0.72 or phase < 0.06):
        colors = k.winter_colors
    if k.female_colors and c.sex[s] == FEMALE and c.age[s] >= GROWN * 0.5:
        colors = k.female_colors
    third = colors.get("head", colors.get("tail", colors["back"]))
    size = k.size * (0.6 + 0.4 * min(1.0, float(c.age[s]) / GROWN))
    tx = min(world.width - 1, max(0, int(c.x[s])))
    ty = min(world.height - 1, max(0, int(c.y[s])))
    flying = int(c.mode[s]) == FLY and k.moves == "fly"
    out = [size + rng.normal(0, 0.3),
           *[v + rng.normal(0, 8) for v in colors["back"]],
           *[v + rng.normal(0, 8) for v in colors["belly"]],
           *[v + rng.normal(0, 8) for v in third],
           1.0 if float(c.alt[s]) >= 2.5 and not flying else 0.0,
           1.0 if world.terrain.is_water[ty, tx] and not flying else 0.0,
           1.0 if flying else 0.0,
           float(c._dark()),
           float(world.shade[ty, tx]),
           float(world.moisture[ty, tx])]
    return np.array(out, np.float32)


class Fieldwork:
    """What you're watching, and the calls you've just heard."""

    def __init__(self):
        self.target = None           # the animal you're watching (a Critter handle)
        self.progress = 0.0
        self.record = None           # your notes on it, once they're in the notebook
        self.seen = []               # what you've seen it do this watch
        self.guess = None
        self.look = None
        self.calls = deque(maxlen=24)   # (real time, event) of calls heard
        self.recorded = set()        # (real time) of calls already recorded

    @property
    def watching(self):
        return self.target is not None

    def status(self, world):
        """For the HUD: (text, progress 0..1), or None."""
        if self.target is None:
            return None
        c = world.critters
        if self.record is None:
            return f"Watching the {c.looks(self.target.slot)}...", self.progress
        return f"Watching: {c.doing(self.target.slot)}", 1.0

    def hear(self, world, events, now):
        """Every frame: the calls ringing out (for C), and what the animal you're watching does."""
        for e in events:
            if e.kind in EVENT_CALL and e.x is not None:
                self.calls.append((now, e))
            if self.target is not None and self.target.alive and e.x is not None and e.detail == self.target.kind.key:
                c = world.critters
                s = self.target.slot
                if math.hypot(e.x - c.x[s], e.y - c.y[s]) < 1.5:
                    self._saw(event_behavior(self.target.kind, e.kind))

    def _saw(self, b):
        if b and b not in self.seen:
            self.seen.append(b)
            if self.record is not None and b not in self.record.behaviors:
                self.record.behaviors.append(b)
                return b
        return None

    # --- watching ---

    def start(self, world, player, journal, pointed, live):
        """Q pressed. Returns a message if you can't start watching, else None."""
        self.stop()
        if not getattr(pointed, "critter", False) or not pointed.alive:
            return "Point at an animal with the mouse and hold Q to watch it"
        if not live:
            return "Animals only go about their lives at the live speed: press 1 to watch them"
        c = world.critters
        s = pointed.slot
        d = math.hypot(c.x[s] - player.x, c.y[s] - player.y)
        if d > WATCH_REACH:
            return "Too far off to make out: creep closer (slowly)"
        self.target = pointed
        self.progress = 0.0
        self.seen = []
        self.record = journal.notes_on(pointed.id)
        if self.record is not None:
            self.progress = 1.0
        self.look = animal_look(world, s)
        key, conf, _, sure = journal.field_animal(world, pointed, self.look)
        self.guess = None if sure else key
        self._saw(c.doing(s))
        return None

    def stop(self):
        """Q let go (or the watch broke off). Returns a message, or None."""
        was = self.target is not None and self.record is None and self.progress > 0.05
        self.target, self.record, self.progress = None, None, 0.0
        return "You stop watching before you've noted much" if was else None

    def update(self, dt, world, player, journal, date, live):
        """Every frame while Q is held. Returns a message when something happens."""
        t = self.target
        if t is None:
            return None
        c = world.critters
        if not t.alive:
            self.stop()
            return "It's gone"
        if not live:
            self.stop()
            return "Time sped up: the animals went back to their daily round"
        s = t.slot
        k = t.kind
        d = math.hypot(c.x[s] - player.x, c.y[s] - player.y)
        if d > WATCH_REACH + 3:
            self.stop()
            return f"The {c.looks(s)} has gone out of sight"
        if int(c.act[s]) == CB.FLEE and d < k.flight * SPOOKED and self.record is None:
            self.stop()
            return f"The {c.looks(s)} saw you and fled: come slower, or stand still"
        new = self._saw(c.doing(s))
        if self.record is not None:
            return f"Noted: {new}" if new else None
        rate = 1 / WATCH_TIME * max(0.3, min(1.0, (WATCH_REACH - d) / (WATCH_REACH - CLOSE)))
        if player.moving:
            rate *= MOVING
        if c._dark() > 0.5:
            rate *= DARK
        self.progress += rate * dt
        if self.progress < 1:
            return None
        tile = (int(c.x[s]), int(c.y[s]))
        rec = AnimalRecord("watch", k.key, date, world.terrain.biome_name(*tile), tile, season_of(world),
                           c.looks(s), list(self.seen), self.look, self.guess, t.id, time=time_of(world))
        full = journal.note(rec)
        if full:
            self.stop()
            return full
        self.record = rec
        return (f"Your notes on the {c.looks(s)} go in your notebook ({len(journal.notebook)}): "
                "keep watching to see what else it does")

    # --- calls ---

    def record_call(self, world, player, journal, date, now):
        """C: record the newest call in earshot. Returns the message."""
        best = None
        for t, e in reversed(self.calls):
            if now - t > RECORD_WINDOW:
                break
            if t in self.recorded or math.hypot(e.x - player.x, e.y - player.y) > HEAR:
                continue
            best = (t, e)
            break
        if best is None:
            return "Nothing calling just now: listen, and press C as soon as you hear one"
        t, e = best
        k = KINDS[e.detail]
        call = EVENT_CALL[e.kind]
        words = (k.calls or {}).get(call)
        if words is None:
            return "Too faint to make anything of"
        tile = (int(e.x), int(e.y))
        rec = AnimalRecord("call", k.key, date, world.terrain.biome_name(*tile), tile, season_of(world),
                           words, [event_behavior(k, e.kind)], time=time_of(world))
        full = journal.note(rec)
        if full:
            return full
        self.recorded.add(t)
        d = math.hypot(e.x - player.x, e.y - player.y)
        where = compass(e.x - player.x, e.y - player.y)
        off = "close by" if d < 4 else f"to the {where}, about {d:.0f} tiles off"
        return f"You record {words}, {off} ({len(journal.notebook)} in your notebook)"


def take_sign(world, journal, player, sign, date):
    """E on a sign: into the notebook for the lab. Returns (message, event kind)."""
    if math.hypot(sign.x + 0.5 - player.x, sign.y + 0.5 - player.y) > REACH + 0.5:
        return "Too far away: walk closer", "nothing"
    if any(r.how == "sign" and r.tile == (sign.x, sign.y) and r.sign == sign.type for r in journal.notebook):
        return "You already have this one in your notebook", "nothing"
    k = KINDS[sign.who]
    ate = []
    if sign.prey:
        ate.append(sign.prey)
    if sign.type == "scat":
        ate += [f for f, v in k.diet.items() if v >= 0.5]
    elif sign.type == "midden":
        ate.append("cones")
    rec = AnimalRecord("sign", k.key, date, world.terrain.biome_name(sign.x, sign.y), (sign.x, sign.y),
                       season_of(world), sign.name().lower(), [], sign=sign.type, ate=ate, time="")
    full = journal.note(rec)
    if full:
        return full, "nothing"
    if sign.type not in ("tracks", "midden"):              # (a sketch leaves it where it is)
        world.critters.signs.pop((sign.x, sign.y), None)
    return f"{SG.TYPES[sign.type][2]} ({len(journal.notebook)} in your notebook)", "sample"


def possible_behaviors(k):
    return behaviors(k)

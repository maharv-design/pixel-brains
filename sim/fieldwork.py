"""Animal research out in the field (PLAN.md 19b): watching animals, recording their calls,
and taking the signs they leave. Everything goes in your field notebook (sim/journal.py) to be
studied at the lab, which names the animal once it has a few records of it.

  Watching (hold Q, pointing at an animal): you have to be close enough without spooking it.
    Closer is quicker; walking about while you watch is slow going (and animals notice
    movement). Once you've watched long enough your notes go in the notebook, and as long as you
    keep watching, every new thing it does is added to them: its behaviors to witness.
  Calls (C): the calls you hear are real animals nearby. Press C within a few seconds of one to
    record it (the nearest, newest call in earshot).
  Signs (E on tracks, droppings, feathers, a pellet, a kill, a midden, bitten twigs, wood
    chips, a chewed cone, a nest or den): sim/signs.py.
  Choices (PLAN.md 19f): while you watch, every choice the animal makes (feed, rest, flee, join
    others) goes in your notes with how things were: how hungry it looked, how close you were,
    the dark, an alarm call. The lab fits a brain to them (sim/critter_brain.py fit): the
    journal's Brains page, G for animals. The longer you watch, the closer the reading.
  Binoculars: the lab lends you a pair once it has named an animal. You can watch from twice as
    far off, well outside an animal's flight distance.
  Counts (V to start, V again to finish): walk a route and every animal you see (within
    COUNT_SEE) or hear calling is tallied, each one once. Start where you started before and
    it's the same route again: walk it over the seasons and years for a population chart of
    your own, on each animal's page (beside the real numbers, faintly).

The animal field guide (sim/guide.py, ANIMAL_FEATURES) learns from the animals you watched:
what you could see of each one (animal_look) and what the lab said it was.
"""
import math
from collections import deque

import numpy as np

from sim import critter_brain as CB
from sim import signs as SG
from sim.critters import (CELL, EVENT_CALL, FEMALE, FLY, GROWN, KINDS, behaviors, event_behavior)
from sim.journal import REACH, RECORDINGS_KEPT, AnimalRecord, Count
from sim.things import compass

WATCH_REACH = 14.0           # tiles: farther than this you can't make it out
CLOSE = 5.0                  # tiles: at this distance or closer, watching is quickest
WATCH_TIME = 4.0             # seconds of watching close up, standing still, for your notes
MOVING = 0.3                 # ...walking about while you watch, this much as quick
DARK = 0.5                   # ...in the dark
RECORD_WINDOW = 5.0          # seconds after a call you can still catch it with C
HEAR = 18.0                  # tiles: calls farther off are too faint to record
SPOOKED = 1.2                # an animal fleeing within this many flight distances fled from you
BINOCULARS = 2.0             # with binoculars you can watch from this many times as far
COUNT_SEE = 12.0             # tiles: on a count, animals this close are counted (the same every time)
COUNT_MIN = 40.0             # tiles you must walk for a count to be kept
COUNT_EVERY = 0.25           # seconds between looks around while counting
LOOKS_OFF = 0.08             # how far off your guess of its hunger (and the food about) can be
ROUTE_NEAR = 12.0            # start a count this close to an earlier route's start: the same route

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


def watch_reach(journal):
    """(how far off you can watch, how close is quickest), in tiles."""
    if journal is not None and getattr(journal, "binoculars", False):
        return WATCH_REACH * BINOCULARS, CLOSE * BINOCULARS
    return WATCH_REACH, CLOSE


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
        self.count = None            # the count you're walking (a dict), or None
        self.choices = []            # choices you've seen the animal you're watching make
        self._critters = None

    @property
    def watching(self):
        return self.target is not None

    def status(self, world):
        """For the HUD: (text, progress 0..1), or None."""
        if self.target is None:
            if self.count is not None:
                n = len(self.count["seen"]) + len(self.count["heard"])
                return (f"Counting: {self.count['walked']:.0f} tiles walked, {n} animal{'s' if n != 1 else ''} "
                        f"so far   V to finish", min(1.0, self.count["walked"] / COUNT_MIN))
            return None
        c = world.critters
        if self.record is None:
            return f"Watching the {c.looks(self.target.slot)}...", self.progress
        n = len(self.choices)
        noted = f"   ({n} choice{'s' if n != 1 else ''} noted)" if n else ""
        return f"Watching: {c.doing(self.target.slot)}{noted}", 1.0

    def hear(self, world, events, now):
        """Every frame: the calls ringing out (for C), and what the animal you're watching does."""
        for e in events:
            if e.kind in EVENT_CALL and e.x is not None:
                self.calls.append((now, e))
                if self.count is not None and e.detail in KINDS:
                    self._heard(world, e)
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
        if d > watch_reach(journal)[0]:
            return "Too far off to make out: creep closer (slowly)"
        self.target = pointed
        self.progress = 0.0
        self.seen = []
        self.record = journal.notes_on(pointed.id)
        if self.record is not None:
            self.progress = 1.0
        self.look = animal_look(world, s)
        self._critters = c
        c.observe.add(s)
        c.observed.pop(s, None)
        key, conf, _, sure = journal.field_animal(world, pointed, self.look)
        self.guess = None if sure else key
        self._saw(c.doing(s))
        return None

    def stop(self):
        """Q let go (or the watch broke off). Returns a message, or None."""
        was = self.target is not None and self.record is None and self.progress > 0.05
        if self._critters is not None and self.target is not None:
            self._critters.observe.discard(self.target.slot)
            self._critters.observed.pop(self.target.slot, None)
        self.target, self.record, self.progress, self.choices = None, None, 0.0, []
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
        reach, close = watch_reach(journal)
        if d > reach + 3:
            self.stop()
            return f"The {c.looks(s)} has gone out of sight"
        if int(c.act[s]) == CB.FLEE and d < k.flight * SPOOKED and self.record is None:
            self.stop()
            return f"The {c.looks(s)} saw you and fled: come slower, or stand still"
        new = self._saw(c.doing(s))
        self._take_choices(c, s)
        if self.record is not None:
            return f"Noted: {new}" if new else None
        rate = 1 / WATCH_TIME * max(0.3, min(1.0, (reach - d) / (reach - close)))
        if player.moving:
            rate *= MOVING
        if c._dark() > 0.5:
            rate *= DARK
        self.progress += rate * dt
        if self.progress < 1:
            return None
        tile = (int(c.x[s]), int(c.y[s]))
        rec = AnimalRecord("watch", k.key, date, world.terrain.biome_name(*tile), tile, season_of(world),
                           c.looks(s), list(self.seen), self.look, self.guess, t.id, time=time_of(world),
                           choices=list(self.choices), hunters=self._hunters(c, s))
        full = journal.note(rec)
        if full:
            self.stop()
            return full
        self.record = rec
        return (f"Your notes on the {c.looks(s)} go in your notebook ({len(journal.notebook)}): "
                "keep watching to see what else it does")

    def _take_choices(self, c, s):
        """The choices it made since the last frame, into your notes (with your guess of how
        hungry it is, from how it looks: a little off)."""
        log = c.observed.pop(s, None)
        if not log:
            return
        rng = c.rng
        got = []
        for x, choice, _ in log:
            x = x.copy()
            x[[0, 4]] = np.clip(x[[0, 4]] + rng.normal(0, LOOKS_OFF, 2), 0, 1)
            got.append((x, choice))
        self.choices += got
        if self.record is not None:
            self.record.choices = (self.record.choices or []) + got

    def _hunters(self, c, s):
        fear = getattr(c, "_fear", None)
        if fear is None:
            return 0.0
        cy = min(fear.shape[1] - 1, max(0, int(c.y[s]) // CELL))
        cx = min(fear.shape[2] - 1, max(0, int(c.x[s]) // CELL))
        return float(fear[int(c.kind[s]), cy, cx])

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
        words = (k.calls or {}).get(EVENT_CALL[e.kind])
        if words is None:
            return "Too faint to make anything of"
        full = self._keep(world, journal, date, k, e.kind, e.x, e.y, words)
        if full:
            return full
        self.recorded.add(t)
        return self._recorded(player, journal, words, e.x, e.y)

    def _keep(self, world, journal, date, k, event, x, y, words):
        """A call into the notebook, and into your recordings. Returns a reason it won't go in."""
        tile = (int(x), int(y))
        rec = AnimalRecord("call", k.key, date, world.terrain.biome_name(*tile), tile, season_of(world),
                           words, [event_behavior(k, event)], time=time_of(world), event=event)
        full = journal.note(rec)
        if not full:
            journal.recordings.append(rec)
            del journal.recordings[:-RECORDINGS_KEPT]
        return full

    def _recorded(self, player, journal, words, x, y):
        d = math.hypot(x - player.x, y - player.y)
        off = "close by" if d < 4 else f"to the {compass(x - player.x, y - player.y)}, about {d:.0f} tiles off"
        return (f"You record {words}, {off} ({len(journal.notebook)} in your notebook; "
                f"listen again in the journal, Animals)")


    # --- counts ---

    def toggle_count(self, world, player, journal, date, live, now):
        """V: start a count, or finish the one you're walking. Returns the message."""
        if self.count is not None:
            return self._finish_count(world, journal, date, now)
        if not live:
            return "Counts are walked at the live speed: press 1"
        self.count = {"start": player.tile, "at": (player.x, player.y), "walked": 0.0, "seen": {}, "heard": {},
                      "t0": now, "next": 0.0, "day": float(world.time), "season": season_of(world)}
        route = self._route_of(journal, player.tile)
        again = f"route {route + 1} again" if route is not None else f"a new route ({len(journal.routes) + 1})"
        return (f"You start a count on {again}: walk it, and every animal you see or hear is tallied. "
                "V to finish")

    def _route_of(self, journal, tile):
        for i, r in enumerate(journal.routes):
            if math.hypot(r[0] - tile[0], r[1] - tile[1]) <= ROUTE_NEAR:
                return i
        return None

    def update_count(self, dt, world, player, live):
        """Every frame while counting: the ground walked, and the animals in sight."""
        n = self.count
        if n is None or not live:
            if n is not None:
                n["at"] = (player.x, player.y)
            return
        n["walked"] += math.hypot(player.x - n["at"][0], player.y - n["at"][1])
        n["at"] = (player.x, player.y)
        n["next"] -= dt
        if n["next"] > 0:
            return
        n["next"] = COUNT_EVERY
        c = world.critters
        live_ = c.living()
        near = live_[c.realized[live_]]
        near = near[np.hypot(c.x[near] - player.x, c.y[near] - player.y) <= COUNT_SEE]
        for s in near.tolist():
            i = int(c.id[s])
            if i not in n["seen"] and i not in n["heard"]:
                n["seen"][i] = c.kinds[c.kind[s]].key

    def _heard(self, world, e):
        """A call during a count: whoever made it (each animal counted once)."""
        c = world.critters
        n = self.count
        if math.hypot(e.x - n["at"][0], e.y - n["at"][1]) > HEAR:
            return
        live_ = c.living()
        same = live_[c.kind[live_] == c.kind_index[e.detail]]
        if not len(same):
            return
        s = int(same[np.argmin(np.hypot(c.x[same] - e.x, c.y[same] - e.y))])
        i = int(c.id[s])
        if i not in n["seen"] and i not in n["heard"]:
            n["heard"][i] = e.detail

    def _finish_count(self, world, journal, date, now):
        n, self.count = self.count, None
        if n["walked"] < COUNT_MIN:
            return (f"Count called off: walk at least {COUNT_MIN:.0f} tiles of a route for it to count "
                    f"(you walked {n['walked']:.0f})")
        route = self._route_of(journal, n["start"])
        if route is None:
            journal.routes.append(n["start"])
            route = len(journal.routes) - 1
        tally = lambda d: {k: list(d.values()).count(k) for k in dict.fromkeys(d.values())}
        cnt = Count(route, date, n["day"], n["season"], n["start"], n["walked"], (now - n["t0"]) / 60,
                    tally(n["seen"]), tally(n["heard"]))
        journal.route_counts.append(cnt)
        kinds = set(cnt.seen) | set(cnt.heard)
        named = [KINDS[k].name for k in sorted(kinds, key=lambda k: -cnt.total(k)) if journal.knows_animal(k)]
        unknown = len(kinds) - len(named)
        said = ", ".join(named[:3]) + (" and others" if len(named) > 3 else "")
        if unknown:
            said += (", " if said else "") + f"{unknown} kind{'s' if unknown != 1 else ''} you haven't named"
        walks = sum(1 for x in journal.route_counts if x.route == route)
        return (f"Count {walks} on route {route + 1}: {cnt.total()} animal{'s' if cnt.total() != 1 else ''} in "
                f"{cnt.walked:.0f} tiles ({said or 'nothing at all'}). Your counts are on each animal's page")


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
    elif sign.type in ("midden", "cone"):
        ate.append("cones")
    elif sign.type == "browse":
        ate.append("browse")
    elif sign.type == "chips":
        ate.append("grubs")
    rec = AnimalRecord("sign", k.key, date, world.terrain.biome_name(sign.x, sign.y), (sign.x, sign.y),
                       season_of(world), sign.name().lower(), [], sign=sign.type, ate=ate, time="")
    full = journal.note(rec)
    if full:
        return full, "nothing"
    if sign.type not in SG.SKETCHED:                       # (a sketch leaves it where it is)
        world.critters.signs.pop((sign.x, sign.y), None)
    return f"{SG.TYPES[sign.type][2]} ({len(journal.notebook)} in your notebook)", "sample"


def possible_behaviors(k):
    return behaviors(k)

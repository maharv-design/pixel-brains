"""What you know about the plants: the samples in your backpack, and the species you've
identified by studying samples at the field lab.

Every species starts unknown. Walk up to a plant, point at it and press E to take a sample
(a twig, a frond, a mushroom...); bring samples back to the lab door and press E to study them.
Studying one names the species and opens its page in the journal (J). The lab also reads the
plant's brain (sim/brain.py) from every sample, even of a species you already know, and files
it in the journal's Brains page: compare plants from different places to see how evolution has
shaped them.

Roots too: point at the ground under trees and press R to dig a root sample. Studied at the
lab, it shows whether fungal threads wrap the roots there, and whose: the first clue to the
underground network (sim/network.py). Trace enough of it and you can picture the network
itself (the map on the journal's Underground page).

Every plant sample you study also teaches your field guide (sim/guide.py): what the plant
looked like, and what the lab says it is. Out in the field the guide names plants for you,
with how sure it is, and only as well as your samples have taught it.

Water works the same way: point at a lake or river and press E to fill a sample jar. Studying
it at the lab names that water and adds the reading to its page, so you build up a record of
how each lake and river is doing over the years. The sea too (sim/ocean.py): a jar from a
stretch of coast tells you its currents, how salty and cold it is, and whether cold water is
welling up. Every jar goes under the microscope at the lab, and the small life in it is counted
(sim/plankton.py): diatoms and copepods, mayfly nymphs and bloodworms, krill and red-tide cells.

Animals (PLAN.md 19b) can't be sampled, so you learn them another way (sim/fieldwork.py):
watch one (hold Q), record a call you hear (C), or take a sign they've left (E on tracks,
droppings, feathers...). Each goes in your field notebook; study the notebook at the lab like
the backpack. A few records of one kind (NAME_AFTER) and the lab names it and opens its page in
the Animals part of the journal: what it eats, where and when you've found it, its calls and
signs, and a checklist of its behaviors to see for yourself. Every animal you watched also
teaches the animal field guide, which names animals out in the field like the plant one.

The journal belongs to you, not the world: a new world (N) has the same species, so what
you've learned carries over.
"""
import math
import random
import zlib
from dataclasses import dataclass, field

import numpy as np

from sim import plankton
from sim.guide import ANIMAL_FEATURES, ANIMAL_GROUPS, UNSURE, Guide

CAPACITY = 8                 # samples the backpack holds
BRAINS_KEPT = 60             # brain readings the journal keeps (the oldest go first)
ROOTS_KEPT = 40              # root sample readings kept
PICTURE_AFTER = 3            # root samples with threads before you can picture the network (overlay)
THREADS = 0.15               # (sim/network.py) thick enough to see in a sample
REACH = 2.2                  # tiles: how far you can reach to take a sample
LAB_REACH = 2.5              # tiles from the lab door to study samples
HOURS_PER_SAMPLE = 1         # time at the microscope
NOTEBOOK = 20                # records the field notebook holds
NAME_AFTER = 2               # records of one kind of animal before the lab can name it
RECORDINGS_KEPT = 300       # calls kept to play back (the oldest go)
CHOICES_KEPT = 600           # choices kept per animal brain reading (the newest)
CHECK_AFTER = 12             # choices before the lab judges a fitted brain on choices held back
SIGHTINGS_KEPT = 300         # places you've found each animal (for its page's map)

CATEGORIES = ["Trees", "Shrubs", "Cacti & succulents", "Grasses & sedges", "Wildflowers & ferns",
              "Wetland & water", "Mushrooms"]


def category(sp):
    """The journal chapter a species is in: its form's, except that flowers and herbs of wet
    ground go under "Wetland & water"."""
    if sp.fungus:
        return "Mushrooms"
    cat = sp.form_info.category
    if cat == "Wildflowers & ferns" and (sp.aquatic or sp.floating):
        return "Wetland & water"
    return cat


def unknown_name(sp):
    return sp.form_info.unknown


def visible(world, plant):
    """Can you see it at all? (A fungus is out of sight except while it's fruiting.)"""
    if plant.species.fungus and plant.stage in ("sprout", "young"):
        return False
    return world.season_look(plant) != "hidden"


def distance(player, plant):
    """From the player to the nearest edge of the plant's footprint, in tiles."""
    x0, y0 = plant.x, plant.y
    dx = max(x0 - player.x, 0, player.x - (x0 + plant.size))
    dy = max(y0 - player.y, 0, player.y - (y0 + plant.size))
    return math.hypot(dx, dy)


def forage_target(world, player, pointed):
    """The plant you'd take a sample from: always the one under the mouse, if it's in reach.
    Returns (plant or None, reason if none)."""
    if pointed is None:
        return None, "Point at a plant with the mouse to take a sample"
    if getattr(pointed, "species", None) is None:
        return None, "You can't take a sample from that: point at a plant"
    if not visible(world, pointed):
        return None, "Nothing to see there"
    if distance(player, pointed) <= REACH:
        return pointed, None
    return None, "Too far away: walk closer to take a sample"


def near_lab(world, player):
    dx, dy = world.trails.door
    return math.hypot(player.x - (dx + 0.5), player.y - (dy + 0.5)) <= LAB_REACH


@dataclass
class Sample:
    key: str
    date: str            # when you took it ("Year 3, autumn day 12")
    biome: str
    tile: tuple
    variety: tuple = None    # (species key, trait) if it belongs to a recognized variety
    brain: object = None     # the plant's brain weights, copied when the sample was taken
    senses: object = None    # what that brain was sensing then (its inputs)
    plant_id: int = None
    look: object = None      # what the field guide saw (sim/guide.py features)
    guess: str = None        # what the guide said it was, when you took it


@dataclass
class BrainReading:
    """One plant's brain, read at the lab from a sample (the Brains page of the journal)."""
    key: str
    variety: tuple           # (species key, trait), or None
    date: str                # when the sample was taken
    biome: str
    tile: tuple
    seed: int                # which world
    weights: object
    senses: object


@dataclass
class WaterSample:
    body: tuple          # ("lake", id), ("river", root) or ("sea", stretch)
    name: str
    date: str
    tile: tuple
    reading: dict        # how the water was when you took it
    key: str = None      # (not a plant)


@dataclass
class RootSample:
    tile: tuple
    date: str
    biome: str
    reading: dict        # sim/network.py Network.sample: threads per fungus, sugar, signal
    trees: list          # the host-tree species growing around it (keys)
    key: str = None      # (not a plant)


@dataclass
class RootReading:
    """A root sample, studied: which fungi's threads were in it."""
    tile: tuple
    date: str
    biome: str
    seed: int
    threads: dict        # fungus key -> how thick (only those thick enough to see)
    trees: list
    sugar: float
    signal: float


@dataclass
class WaterPage:
    name: str
    kind: str            # "lake", "river" or "sea"
    first_date: str
    readings: list = field(default_factory=list)   # [(date, reading)], oldest first


@dataclass
class AnimalBrain:
    """One animal's brain, worked out at the lab from the choices you watched it make
    (sim/critter_brain.py fit). Watch the same animal again and the reading grows."""
    key: str
    critter_id: int
    seed: int                 # which world
    date: str                 # first watched
    biome: str
    tile: tuple
    hunters: float            # hunters ranging where it lives, when you watched it
    xs: list = field(default_factory=list)    # what it sensed at each choice
    ys: list = field(default_factory=list)    # what it chose (critter_brain OUTPUTS)
    weights: object = None    # the fitted brain
    agree: float = 0.0        # how often the fitted brain guesses its next choice
    base_agree: float = 0.0   # ...and how often its species' instinct alone does
    updated: str = ""
    what: str = ""            # how it looked ("gray-brown bird with an orange breast")

    def refit(self, date):
        from sim import critter_brain as CB
        xs, ys = np.array(self.xs, np.float32), np.array(self.ys, np.int64)
        self.weights = CB.fit(xs, ys)
        if len(ys) >= CHECK_AFTER:                 # (judged on choices it wasn't fitted to)
            cut = len(ys) * 3 // 4
            part = CB.fit(xs[:cut], ys[:cut])
            self.agree = CB.agrees(part, xs[cut:], ys[cut:])
            self.base_agree = CB.agrees(CB.instinct(), xs[cut:], ys[cut:])
        else:
            self.agree = CB.agrees(self.weights, xs, ys)
            self.base_agree = CB.agrees(CB.instinct(), xs, ys)
        self.updated = date


@dataclass
class Count:
    """One count walked along a route (sim/fieldwork.py): every animal seen or heard on the way.
    `seen` and `heard` are kind key -> how many (the truth: the page shows only the names you
    know). Walk the same route again and again for a population chart of your own."""
    route: int
    date: str
    day: float
    season: str
    start: tuple
    walked: float                 # tiles
    minutes: float                # real minutes
    seen: dict = field(default_factory=dict)
    heard: dict = field(default_factory=dict)

    def total(self, key=None):
        if key is not None:
            return self.seen.get(key, 0) + self.heard.get(key, 0)
        return sum(self.seen.values()) + sum(self.heard.values())

    def per_100(self, key):
        """How many per 100 tiles walked: so a long count and a short one compare."""
        return self.total(key) * 100 / max(1.0, self.walked)


@dataclass
class AnimalRecord:
    """A page of the field notebook: an animal you watched, a call you recorded or a sign you
    took. `key` is the truth (what it really was): you only find out at the lab."""
    how: str                 # "watch", "call" or "sign"
    key: str
    date: str
    biome: str
    tile: tuple
    season: str
    what: str                # what you noted: how it looked, the call, the sign
    behaviors: list = field(default_factory=list)   # what you saw it doing (sim/critters.py behaviors)
    look: object = None      # watched: what the animal guide sees (sim/fieldwork.py animal_look)
    guess: str = None        # what the animal guide said it was
    critter_id: int = None
    sign: str = None         # a sign's type (sim/signs.py)
    ate: list = None         # a sign: what it ate (foods, or the animal kinds it caught)
    time: str = ""           # "day", "dusk" or "night"
    choices: list = None     # watched: [(what it sensed, what it chose)] for the lab to fit its brain
    hunters: float = 0.0     # watched: how many hunters of it range where it lives (the lab knows)
    event: str = ""          # a call: the sound it was (sim/events.py), to play it back

    def about(self):
        """What this record is of, before the lab names it: "the gray-brown bird with an orange
        breast", "the animal behind a sharp tut-tut-tut", "whoever left the droppings"."""
        if self.how == "watch":
            return f"the {self.what}"
        if self.how == "call":
            return f"the animal behind {self.what}"
        return "whoever left " + (self.what if self.what.startswith("a ") else f"the {self.what}")

    def line(self):
        """For the journal: "watched a ...", "heard ...", "found ..."."""
        if self.how == "watch":
            return f"watched a {self.what}"
        return ("heard " if self.how == "call" else "found ") + self.what


@dataclass
class AnimalEntry:
    key: str
    first_date: str
    identified: str
    records: int = 0
    watched: int = 0
    sightings: list = field(default_factory=list)    # [(tile, date)]
    biomes: list = field(default_factory=list)
    seasons: list = field(default_factory=list)
    times: list = field(default_factory=list)        # day, dusk, night
    behaviors: dict = field(default_factory=dict)    # what you've seen it do -> when you first did
    signs: dict = field(default_factory=dict)        # sign type -> how many you've taken
    ate: list = field(default_factory=list)          # foods and prey, from signs


@dataclass
class Entry:
    key: str
    first_date: str      # when you first took a sample of it
    first_biome: str
    identified: str      # when you studied it
    studied: int = 0     # samples studied
    biomes: list = field(default_factory=list)   # everywhere you've sampled it
    varieties: dict = field(default_factory=dict)   # (species key, trait) -> when you identified it


class Journal:
    def __init__(self):
        self.backpack = []
        self.entries = {}            # species key -> Entry, for identified species
        self.waters = {}             # (world seed, body) -> WaterPage: lakes and rivers sampled
        self.brains = []             # BrainReading, oldest first
        self.roots = []              # RootReading, oldest first
        self.traced = {}             # fungus key -> root samples it's shown up in
        self.guide = Guide()         # your field guide: learns from every plant sample you study
        self.confirmed = set()       # (world seed, plant id): plants the lab has named for certain
        self.look = None             # what the guide sees of a plant: set by main.py (render/looks.py)
        self.last_check = None       # the guide's marks on the last trip: (right, total, [(was, guessed)])
        self._names = {}             # plant id -> (guide version, day, answer): field_name cache
        # Animals (see the module notes)
        self.notebook = []           # AnimalRecord: waiting to be studied at the lab
        self.animals = {}            # kind key -> AnimalEntry, for named animals
        self.pending = {}            # kind key -> [AnimalRecord] studied, not yet enough to name it
        self.animal_guide = Guide(ANIMAL_FEATURES, ANIMAL_GROUPS)
        self.animal_check = None     # the animal guide's marks on the last trip
        self.animal_confirmed = set()  # (world seed, animal id): animals the lab has named for certain
        self.just_named = []         # names given on the last trip to the lab
        self.animal_brains = []      # AnimalBrain: animals whose brains the lab has worked out
        self.brains_read = 0         # ...how many on the last trip to the lab
        self.binoculars = False      # lent by the lab once it has named an animal (sim/fieldwork.py)
        self.route_counts = []       # Count: your counts along routes, oldest first
        self.recordings = []         # AnimalRecord: every call you've recorded, oldest first (to play back)
        self.routes = []             # where each route starts (tile)
        self.fresh = set()           # what the lab just taught you, not looked at in the journal yet:
                                     # ("species", key), ("variety", vkey), ("water", (seed, body)), ("animal", key)

    def __setstate__(self, state):
        """Loading a saved journal (sim/save.py): anything added to the journal since it was
        saved starts out empty, as in a new one."""
        self.__init__()
        if isinstance(state.get("counts"), list):   # saved before it was renamed route_counts
            state = dict(state); state["route_counts"] = state.pop("counts")
        self.__dict__.update(state)
        if not self.recordings:                       # (saved before recordings were kept: the calls still about)
            self.recordings = [r for r in self.notebook + [r for rs in self.pending.values() for r in rs]
                               if r.how == "call"]

    def known(self, key):
        return key in self.entries

    def carrying(self, key):
        return any(s.key == key for s in self.backpack)

    def field_name(self, world, plant):
        """What your field guide calls this plant: (species key or None, how sure 0..1, top three
        [(key, share)], confirmed). A plant the lab has named is just that (confirmed)."""
        if (world.seed, plant.id) in self.confirmed and self.known(plant.species.key):
            return plant.species.key, 1.0, [(plant.species.key, 1.0)], True
        day = int(world.time)
        hit = self._names.get(plant.id)
        if hit is not None and hit[0] == (self.guide.version, self.guide.kind, self.guide.boldness, day, plant.stage):
            return hit[1]
        look = self.look(world, plant) if self.look else None
        key, conf, tops = self.guide.guess(look, plant.species.form)
        answer = (key, conf, tops, False)
        if len(self._names) > 5000:
            self._names.clear()
        self._names[plant.id] = ((self.guide.version, self.guide.kind, self.guide.boldness, day, plant.stage), answer)
        return answer

    # --- animals ---

    def knows_animal(self, key):
        return key in self.animals

    def field_animal(self, world, critter, look):
        """What your animal field guide calls it: (kind key or None, how sure, top three, confirmed)."""
        if (world.seed, critter.id) in self.animal_confirmed and self.knows_animal(critter.kind.key):
            return critter.kind.key, 1.0, [(critter.kind.key, 1.0)], True
        key, conf, tops = self.animal_guide.guess(look, critter.kind.group)
        return key, conf, tops, False

    def note(self, record):
        """Add a record to the notebook. Returns a reason if it won't go in, else None."""
        if len(self.notebook) >= NOTEBOOK:
            return f"Your notebook is full ({NOTEBOOK} pages): study it at the lab"
        self.notebook.append(record)
        return None

    def notes_on(self, critter_id):
        return next((r for r in self.notebook if r.critter_id == critter_id), None)

    def _file(self, e, r):
        """Fold one studied record into an animal's page. Returns how many new behaviors."""
        e.records += 1
        e.watched += r.how == "watch"
        e.sightings = (e.sightings + [(r.tile, r.date)])[-SIGHTINGS_KEPT:]
        for lst, v in ((e.biomes, r.biome), (e.seasons, r.season), (e.times, r.time)):
            if v and v not in lst:
                lst.append(v)
        new = 0
        for b in r.behaviors:
            if b not in e.behaviors:
                e.behaviors[b] = r.date
                new += 1
        if r.sign:
            e.signs[r.sign] = e.signs.get(r.sign, 0) + 1
        for a in r.ate or []:
            if a not in e.ate:
                e.ate.append(a)
        return new

    def study_notes(self, date, kinds, seed=None):
        """Study the notebook at the lab. Returns (names newly given, [(what it looked like,
        records so far)] for kinds not yet named, new behaviors filled in, hours)."""
        named, behaviors, touched = [], 0, []
        right, marked, misses = 0, 0, []
        for r in self.notebook:
            k = kinds[r.key]
            if r.look is not None:
                self.animal_guide.add(r.look, r.key, k.group)      # the lab's answer teaches it
                if r.critter_id is not None:
                    self.animal_confirmed.add((seed, r.critter_id))
            if r.guess is not None:
                marked += 1
                if r.guess == r.key:
                    right += 1
                else:
                    misses.append((k.name, kinds[r.guess].name))
            e = self.animals.get(r.key)
            if e is not None:
                behaviors += self._file(e, r)
                continue
            touched.append(r.key)
            waiting = self.pending.setdefault(r.key, [])
            waiting.append(r)
            if len(waiting) >= NAME_AFTER:
                e = self.animals[r.key] = AnimalEntry(r.key, waiting[0].date, date)
                for w in waiting:
                    behaviors += self._file(e, w)
                del self.pending[r.key]
                named.append(k.name)
                self.fresh.add(("animal", r.key))
        if marked:
            self.animal_check = (right, marked, misses)
        self.brains_read = self._read_brains(date, seed)
        hours = (len(self.notebook) + 1) // 2
        self.notebook.clear()
        self.animal_guide.fit()
        still = [(self.pending[key][-1].about(), len(self.pending[key])) for key in dict.fromkeys(touched)
                 if key in self.pending]
        return named, still, behaviors, hours

    def _read_brains(self, date, seed):
        """Fit a brain to every watched animal's choices (the same animal again: added to its
        reading). Returns how many brains were read or updated."""
        done = {}
        for r in self.notebook:
            if r.how != "watch" or not r.choices:
                continue
            b = next((b for b in self.animal_brains if b.seed == seed and b.critter_id == r.critter_id), None)
            if b is None:
                b = AnimalBrain(r.key, r.critter_id, seed, r.date, r.biome, r.tile, r.hunters, what=r.what)
                self.animal_brains.append(b)
            b.xs += [np.asarray(x, np.float32) for x, _ in r.choices]
            b.ys += [int(y) for _, y in r.choices]
            del b.xs[:-CHOICES_KEPT], b.ys[:-CHOICES_KEPT]
            b.hunters = max(b.hunters, r.hunters)
            done[id(b)] = b
        for b in done.values():
            b.refit(date)
        return len(done)

    def knows_variety(self, vkey):
        e = self.entries.get(vkey[0])
        return e is not None and vkey in e.varieties

    def take(self, world, plant, date):
        """Take a sample from a plant. Returns the message to show."""
        sp = plant.species
        var = world.varieties.of(plant)
        vkey = var.key if var is not None and not self.knows_variety(var.key) else None
        if any(s.plant_id == plant.id for s in self.backpack if isinstance(s, Sample)):
            return "You already have a sample of this plant in your backpack"
        if not self.known(sp.key) and any(s.key == sp.key and s.variety == vkey for s in self.backpack):
            return "You already have a sample of this one in your backpack"
        if plant.stage == "sprout":
            return "Too small to take a sample from yet"
        if len(self.backpack) >= CAPACITY:
            return f"Your backpack is full ({CAPACITY} samples): take them back to the lab"
        brain = None if sp.fungus else plant.brain
        guess, conf, _, sure = self.field_name(world, plant)
        look = self.look(world, plant) if self.look else None
        self.backpack.append(Sample(sp.key, date, world.terrain.biome_name(plant.x, plant.y), (plant.x, plant.y), vkey,
                                    None if brain is None else brain.copy(),
                                    None if brain is None else world.senses_of(plant), plant.id, look,
                                    None if sure else guess))
        bag = f"({len(self.backpack)}/{CAPACITY} in your backpack)"
        if sure:
            name = var.name if var is not None and vkey is None else sp.name
            return f"You take {sp.form_info.sample} of {name} (the lab has named this one)  {bag}"
        if guess is not None:
            names = {s.key: s.name for s in world.species_list}
            said = f"your guide says {names[guess]}" + ("?" if conf < UNSURE else "")
            return f"You take {sp.form_info.sample} ({said})  {bag}"
        return f"You take {sp.form_info.sample}  {bag}"

    @property
    def network_found(self):
        """Have you found fungal threads linking roots (the underground network)?"""
        return bool(self.traced)

    @property
    def can_picture(self):
        """Enough root samples to picture the network (the Underground overlay)."""
        return self.samples_with_threads >= PICTURE_AFTER

    @property
    def samples_with_threads(self):
        return sum(1 for r in self.roots if r.threads)

    def take_roots(self, world, tx, ty, date):
        """Dig a root sample here. Returns the message to show."""
        t = world.terrain
        if t.is_water[ty, tx]:
            return "That's water: dig a root sample on dry ground"
        if t.rocks[ty, tx] or t.wall[ty, tx]:
            return "Solid rock: nothing to dig here"
        if any(isinstance(s, RootSample) and abs(s.tile[0] - tx) + abs(s.tile[1] - ty) < 3 for s in self.backpack):
            return "You already have a root sample from right here"
        if len(self.backpack) >= CAPACITY:
            return f"Your backpack is full ({CAPACITY} samples): take them back to the lab"
        trees = set()
        for y in range(max(0, ty - 3), min(world.height, ty + 4)):
            for x in range(max(0, tx - 3), min(world.width, tx + 4)):
                p = world.grid[y][x]
                if p is not None and p.species.form_info.tree:
                    trees.add(p.species.key)
        self.backpack.append(RootSample((tx, ty), date, t.biome_name(tx, ty), world.network.sample(tx, ty),
                                        sorted(trees)))
        what = "roots and soil from under the trees" if trees else "a core of soil and roots"
        return f"You dig up {what}  ({len(self.backpack)}/{CAPACITY} in your backpack)"

    def water_page(self, world, body):
        return self.waters.get((world.seed, body))

    def world_waters(self, world):
        """[(body, page)] for this world, in the order you first sampled them."""
        return [(k[1], p) for k, p in self.waters.items() if k[0] == world.seed]

    def take_water(self, world, tx, ty, date):
        """Fill a jar from the lake or river here. Returns the message to show."""
        body = world.waters.body_at(tx, ty)
        sea = body is None and world.terrain.sea[ty, tx]
        if sea:
            k = world.ocean.stretch_at(tx, ty)
            if k is None:
                return "Nothing to sample here"
            body = ("sea", k)
        if body is None:
            return "Nothing to sample here"
        if not sea and world.rivers.dry[ty, tx]:
            return "The bed is dry here: nothing to sample"
        if any(isinstance(s, WaterSample) and s.body == body for s in self.backpack):
            return "You already have a jar from this water in your backpack"
        if len(self.backpack) >= CAPACITY:
            return f"Your backpack is full ({CAPACITY} samples): take them back to the lab"
        if sea:
            name, reading = world.ocean.name(body[1]), world.ocean.reading(world, tx, ty, world.time)
        else:
            name = world.waters.name(body)
            reading = dict(world.waters.reading(tx, ty), kind=body[0], phase=world.climate.phase(world.time))
        self.backpack.append(WaterSample(body, name, date, (tx, ty), reading))
        known = self.water_page(world, body)
        where = (f"the sea off {name}" if sea else name) if known else {
            "lake": "this lake", "river": "this river", "sea": "the sea"}[body[0]]
        return f"You fill a sample jar from {where}  ({len(self.backpack)}/{CAPACITY} in your backpack)"

    def study(self, date, species, seed=None, varieties=None):
        """Study every sample in the backpack. Returns the species (and variety) names newly
        identified, the hours it took, the names of waters studied (first ones marked new), how
        many brains were read, and per root sample "first" (the first threads ever found),
        "threads" or "none"."""
        new, waters, brains, roots = [], [], 0, []
        names = {sp.key: sp.name for sp in species}
        right, marked, misses = 0, 0, []
        for s in self.backpack:
            if isinstance(s, WaterSample):
                page = self.waters.get((seed, s.body))
                if page is None:
                    page = self.waters[(seed, s.body)] = WaterPage(s.name, s.body[0], s.date)
                    waters.append(s.name + " (new)")
                else:
                    waters.append(s.name)
                rng = random.Random(zlib.crc32(repr((seed, s.tile, s.date)).encode()))   # the microscope
                s.reading["life"] = plankton.count(s.reading, s.body[0] == "sea", rng)
                page.readings.append((s.date, s.reading))
                self.fresh.add(("water", (seed, s.body)))
                continue
            if isinstance(s, RootSample):
                seen = {k: v for k, v in s.reading["threads"].items() if v >= THREADS}
                first = not self.traced and seen
                for k in seen:
                    self.traced[k] = self.traced.get(k, 0) + 1
                self.roots.append(RootReading(s.tile, s.date, s.biome, seed, seen, s.trees,
                                              s.reading["sugar"], s.reading["signal"]))
                roots.append("first" if first else "threads" if seen else "none")
                continue
            self.guide.add(s.look, s.key, species[[x.key for x in species].index(s.key)].form)   # the lab's answer teaches it
            if s.plant_id is not None:
                self.confirmed.add((seed, s.plant_id))
            if s.guess is not None:
                marked += 1
                if s.guess == s.key:
                    right += 1
                else:
                    misses.append((names[s.key], names[s.guess]))
            e = self.entries.get(s.key)
            if e is None:
                e = self.entries[s.key] = Entry(s.key, s.date, s.biome, date)
                new.append(species[[x.key for x in species].index(s.key)].name)
                self.fresh.add(("species", s.key))
            if s.variety is not None and s.variety not in e.varieties:
                e.varieties[s.variety] = date
                self.fresh.add(("variety", s.variety))
                v = varieties.found.get(s.variety) if varieties is not None else None
                if v is not None:
                    new.append(v.name)
            e.studied += 1
            if s.biome not in e.biomes:
                e.biomes.append(s.biome)
            if s.brain is not None:
                self.brains.append(BrainReading(s.key, s.variety, s.date, s.biome, s.tile, seed, s.brain, s.senses))
                brains += 1
        self.last_check = (right, marked, misses)
        self.guide.fit()
        del self.brains[:-BRAINS_KEPT]
        del self.roots[:-ROOTS_KEPT]
        hours = len(self.backpack) * HOURS_PER_SAMPLE
        self.backpack.clear()
        return new, hours, waters, brains, roots

    def counts(self, species):
        """(identified, total) per category, in CATEGORIES order."""
        out = {c: [0, 0] for c in CATEGORIES}
        for sp in species:
            c = out[category(sp)]
            c[1] += 1
            c[0] += self.known(sp.key)
        return out

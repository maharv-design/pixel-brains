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
itself (the Underground overlay, O).

Every plant sample you study also teaches your field guide (sim/guide.py): what the plant
looked like, and what the lab says it is. Out in the field the guide names plants for you,
with how sure it is, and only as well as your samples have taught it.

Water works the same way: point at a lake or river and press E to fill a sample jar. Studying
it at the lab names that water and adds the reading to its page, so you build up a record of
how each lake and river is doing over the years.

The journal belongs to you, not the world: a new world (N) has the same species, so what
you've learned carries over.
"""
import math
from dataclasses import dataclass, field

from sim.guide import UNSURE, Guide

CAPACITY = 8                 # samples the backpack holds
BRAINS_KEPT = 60             # brain readings the journal keeps (the oldest go first)
ROOTS_KEPT = 40              # root sample readings kept
PICTURE_AFTER = 3            # root samples with threads before you can picture the network (overlay)
THREADS = 0.15               # (sim/network.py) thick enough to see in a sample
REACH = 2.2                  # tiles: how far you can reach to take a sample
LAB_REACH = 2.5              # tiles from the lab door to study samples
HOURS_PER_SAMPLE = 1         # time at the microscope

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
    body: tuple          # ("lake", id) or ("river", root)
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
    kind: str            # "lake" or "river"
    first_date: str
    readings: list = field(default_factory=list)   # [(date, reading)], oldest first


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

    def __setstate__(self, state):
        """Loading a saved journal (sim/save.py): anything added to the journal since it was
        saved starts out empty, as in a new one."""
        self.__init__()
        self.__dict__.update(state)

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
        if body is None:
            return "That's sea water: nothing to learn about the land from it"
        if world.rivers.dry[ty, tx]:
            return "The bed is dry here: nothing to sample"
        if any(isinstance(s, WaterSample) and s.body == body for s in self.backpack):
            return "You already have a jar from this water in your backpack"
        if len(self.backpack) >= CAPACITY:
            return f"Your backpack is full ({CAPACITY} samples): take them back to the lab"
        name = world.waters.name(body)
        self.backpack.append(WaterSample(body, name, date, (tx, ty), world.waters.reading(tx, ty)))
        known = self.water_page(world, body)
        where = name if known else ("this lake" if body[0] == "lake" else "this river")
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
                page.readings.append((s.date, s.reading))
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
            if s.variety is not None and s.variety not in e.varieties:
                e.varieties[s.variety] = date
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

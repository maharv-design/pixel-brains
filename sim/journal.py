"""What you know about the plants: the samples in your backpack, and the species you've
identified by studying samples at the field lab.

Every species starts unknown. Walk up to a plant, point at it and press E to take a sample
(a twig, a frond, a mushroom...); bring samples back to the lab door and press E to study them.
Studying one names the species and opens its page in the journal (J).

Water works the same way: point at a lake or river and press E to fill a sample jar. Studying
it at the lab names that water and adds the reading to its page, so you build up a record of
how each lake and river is doing over the years.

The journal belongs to you, not the world: a new world (N) has the same species, so what
you've learned carries over.
"""
import math
from dataclasses import dataclass, field

CAPACITY = 8                 # samples the backpack holds
REACH = 2.2                  # tiles: how far you can reach to take a sample
LAB_REACH = 2.5              # tiles from the lab door to study samples
HOURS_PER_SAMPLE = 1         # time at the microscope

# What you take from each kind of plant.
SAMPLE_WORDS = {
    "tree": "a twig and a few leaves", "conifer": "a sprig and a cone", "bush": "a sprig",
    "grass": "a few blades and a seed head", "sedge": "a few blades", "flower": "a stem and a flower",
    "fern": "a frond", "reed": "a stalk", "cushion": "a pinch of the cushion",
    "lily": "a pad and a flower", "emergent": "a leaf and a stalk", "mushroom": "a mushroom",
    "cactus": "a spine and a sliver of flesh (carefully)", "yucca": "the tip of a leaf",
}
# What an unidentified plant is called (just what you can see).
UNKNOWN_NAMES = {
    "tree": "Unknown tree", "conifer": "Unknown conifer", "bush": "Unknown shrub",
    "grass": "Unknown grass", "sedge": "Unknown grass-like plant", "flower": "Unknown flower",
    "fern": "Unknown fern", "reed": "Unknown reed", "cushion": "Unknown cushion plant",
    "lily": "Unknown floating plant", "emergent": "Unknown water plant", "mushroom": "Unknown mushroom",
    "cactus": "Unknown cactus", "yucca": "Unknown spiky plant",
}
CATEGORIES = ["Trees", "Shrubs", "Cacti & succulents", "Grasses & sedges", "Wildflowers & ferns",
              "Wetland & water", "Mushrooms"]


def category(sp):
    if sp.fungus:
        return "Mushrooms"
    if sp.form in ("tree", "conifer"):
        return "Trees"
    if sp.form == "bush":
        return "Shrubs"
    if sp.form in ("cactus", "yucca"):
        return "Cacti & succulents"
    if sp.form in ("grass", "sedge"):
        return "Grasses & sedges"
    if sp.aquatic or sp.floating or sp.form == "reed":
        return "Wetland & water"
    return "Wildflowers & ferns"


def unknown_name(sp):
    return UNKNOWN_NAMES.get(sp.form, "Unknown plant")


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


@dataclass
class WaterSample:
    body: tuple          # ("lake", id) or ("river", root)
    name: str
    date: str
    tile: tuple
    reading: dict        # how the water was when you took it
    key: str = None      # (not a plant)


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

    def known(self, key):
        return key in self.entries

    def carrying(self, key):
        return any(s.key == key for s in self.backpack)

    def knows_variety(self, vkey):
        e = self.entries.get(vkey[0])
        return e is not None and vkey in e.varieties

    def take(self, world, plant, date):
        """Take a sample from a plant. Returns the message to show."""
        sp = plant.species
        var = world.varieties.of(plant)
        vkey = var.key if var is not None and not self.knows_variety(var.key) else None
        if self.known(sp.key) and vkey is None:
            name = var.name if var is not None else sp.name
            return f"You already know this one: {name}"
        if any(s.key == sp.key and s.variety == vkey for s in self.backpack):
            return "You already have a sample of this one in your backpack"
        if plant.stage == "sprout":
            return "Too small to take a sample from yet"
        if len(self.backpack) >= CAPACITY:
            return f"Your backpack is full ({CAPACITY} samples): take them back to the lab"
        self.backpack.append(Sample(sp.key, date, world.terrain.biome_name(plant.x, plant.y), (plant.x, plant.y), vkey))
        odd = "  Something about it isn't quite like the others." if vkey and self.known(sp.key) else ""
        return f"You take {SAMPLE_WORDS.get(sp.form, 'a sample')}  ({len(self.backpack)}/{CAPACITY} in your backpack){odd}"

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
        identified, the hours it took, and the names of waters studied (first ones marked new)."""
        new, waters = [], []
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
        hours = len(self.backpack) * HOURS_PER_SAMPLE
        self.backpack.clear()
        return new, hours, waters

    def counts(self, species):
        """(identified, total) per category, in CATEGORIES order."""
        out = {c: [0, 0] for c in CATEGORIES}
        for sp in species:
            c = out[category(sp)]
            c[1] += 1
            c[0] += self.known(sp.key)
        return out

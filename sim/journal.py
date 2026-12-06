"""What you know about the plants: the samples in your backpack, and the species you've
identified by studying samples at the field lab.

Every species starts unknown. Walk up to a plant, point at it and press E to take a sample
(a twig, a frond, a mushroom...); bring samples back to the lab door and press E to study them.
Studying one names the species and opens its page in the journal (J).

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


@dataclass
class Entry:
    key: str
    first_date: str      # when you first took a sample of it
    first_biome: str
    identified: str      # when you studied it
    studied: int = 0     # samples studied
    biomes: list = field(default_factory=list)   # everywhere you've sampled it


class Journal:
    def __init__(self):
        self.backpack = []
        self.entries = {}            # species key -> Entry, for identified species

    def known(self, key):
        return key in self.entries

    def carrying(self, key):
        return any(s.key == key for s in self.backpack)

    def take(self, world, plant, date):
        """Take a sample from a plant. Returns the message to show."""
        sp = plant.species
        if self.known(sp.key):
            return f"You already know this one: {sp.name}"
        if self.carrying(sp.key):
            return "You already have a sample of this one in your backpack"
        if plant.stage == "sprout":
            return "Too small to take a sample from yet"
        if len(self.backpack) >= CAPACITY:
            return f"Your backpack is full ({CAPACITY} samples): take them back to the lab"
        self.backpack.append(Sample(sp.key, date, world.terrain.biome_name(plant.x, plant.y), (plant.x, plant.y)))
        return f"You take {SAMPLE_WORDS.get(sp.form, 'a sample')}  ({len(self.backpack)}/{CAPACITY} in your backpack)"

    def study(self, date, species):
        """Study every sample in the backpack. Returns the species keys newly identified and
        the hours it took."""
        new = []
        for s in self.backpack:
            e = self.entries.get(s.key)
            if e is None:
                e = self.entries[s.key] = Entry(s.key, s.date, s.biome, date)
                new.append(s.key)
            e.studied += 1
            if s.biome not in e.biomes:
                e.biomes.append(s.biome)
        hours = len(self.backpack) * HOURS_PER_SAMPLE
        self.backpack.clear()
        return new, hours

    def counts(self, species):
        """(identified, total) per category, in CATEGORIES order."""
        out = {c: [0, 0] for c in CATEGORIES}
        for sp in species:
            c = out[category(sp)]
            c[1] += 1
            c[0] += self.known(sp.key)
        return out

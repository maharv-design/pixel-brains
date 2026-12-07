"""Plant species: just data. Each one is a set of numbers that its rules and its art read from.

A seed sprouts best where the soil, moisture, temperature and light all suit its species. That is
all it takes for biomes to fill up with "their" plants: nobody places pines on mountains,
pine seeds just only manage to sprout where it's cold enough.

The species themselves live in data files, data/species/*.toml, one table per species (see
data/species/README.md for how to add one). This module reads them when the game starts and
checks every value, so a typo stops the game with a message saying which file, which species
and which field, instead of turning into a strange plant later.
"""
import difflib
import os
import tomllib
from dataclasses import dataclass, fields, MISSING

from sim.forms import FORMS

FOLDER = os.path.join(os.path.dirname(__file__), "..", "data", "species")
LEAVES = ("herb", "deciduous", "dieback", "evergreen", "fungus")
FRUITS = ("berries", "nuts", "cones", "seeds", "none")
BLOOMS = ("summer", "spring", "autumn")
FIRE = ("resprout", "bark", "killed", "none")
SPECIAL_HOSTS = ("log", "burn", "ring", "network")   # hosts that aren't species: logs, fresh burns,
                                                     # fairy rings, and (for a plant) the fungus network

@dataclass(frozen=True)
class Species:
    key: str
    name: str
    form: str            # how it's drawn: grass, sedge, flower, bush, tree, conifer, reed, fern,
                         # cushion, lily (floating pads), emergent (leafy water plants), mushroom
    size: int            # footprint when mature: 1 = one tile, 2 = a 2x2 block of tiles
    height: int          # a taller plant's seed can take over a tile from a shorter plant
    mature_age: int      # days until it can make seeds
    lifespan: tuple      # (shortest, longest) life in days
    seed_chance: float   # chance per day, once mature, to drop seeds
    seeds: int           # seeds per drop
    seed_range: int      # how far seeds land, in tiles
    soil: float          # favorite soil richness, 0 (poor) .. 1 (rich)
    water: float         # favorite moisture, 0 (dry) .. 1 (wet)
    temp: float          # favorite temperature, degrees C
    temp_range: float    # how many degrees away from its favorite it can still sprout
    shade: float         # shade tolerance, 0 (needs full sun) .. 1 (happy under a dense canopy)
    leaf_color: tuple
    flower_color: tuple = None   # flowers, or berries for bushes
    aquatic: bool = False        # can grow in shallow water as well as on wet ground (reeds)
    deep: bool = False           # aquatic and can also stand a level deeper than the shallows (bulrush)
    clear: float = 0.0           # water plants: +1 needs clear water (lilies), -1 thrives in muddy, rich water
    floating: bool = False       # only grows in lakes, rooted on the bottom, leaves on the water
                                 # (water lilies): one level deeper than the shallows, where
                                 # reeds can't reach, but not out in the deep middle
    bark_color: tuple = None     # trees: trunk color (default brown)
    crown: str = "round"         # trees: "round", "cloud" (oak: lumpy clumps), "oval" (maple: tall,
                                 # leafy texture), "narrow" (aspen), "weeping" (willow);
                                 # "gnarled" (juniper: twisted trunk, clumpy evergreen foliage);
                                 # conifers: "round" (a plain cone), "ponderosa" (pine: conical when
                                 # young, an open crown of tufts on a tall bare trunk when grown),
                                 # "spire" (spruce: narrow, drooping tiers);
                                 # bushes: "round", "spreading" (low mat), "arching" (canes), "stems";
                                 # emergent: "heart" (pickerelweed), "arrow" (arrowhead), "rush" (bulrush);
                                 # mushrooms: "agaric" (cap on a stalk), "funnel", "bracket" (on wood);
                                 # flowers: "round" (a few stems with a flower each), "spike" (fireweed);
                                 # grasses: "round" (a sod carpet), "short" (low sod), "bunch" (a tuft),
                                 # "tall", "turkeyfoot" (tall with 3-pronged heads), "plume"
    leaves: str = "herb"         # through the year: "deciduous" (autumn colors, bare in winter),
                                 # "herb" (goes straw-colored in winter), "dieback" (gone in winter),
                                 # "evergreen", or "fungus" (only shows when fruiting, in autumn)
    fall_color: tuple = None     # deciduous: autumn leaf color
    bloom: str = "summer"        # when its flowers show: "summer", "spring" (marsh marigold: early,
                                 # then just leaves) or "autumn" (rabbitbrush);
                                 # a fungus with "spring" fruits in spring instead of autumn (morel)
    annual: bool = False         # lives a single season: comes up in spring, flowers, seeds and dies
                                 # with the first frosts (its seeds wait in the soil over winter)
    bank: int = 0                # days its seeds can wait in the soil (the seed bank); 0 = they don't
    # Fungi: no light needed, and most can't live alone. Mycorrhizal ones live on the roots of
    # their host trees (and die if the trees are gone); wood rotters live in fallen logs
    # (and make them rot faster). Hosts are species keys, or "log".
    fungus: bool = False
    hosts: tuple = ()
    # Salt spray near the sea: 0 = can't take it at all (most plants), up to 1 = lives right in
    # the dunes. Plants with salt >= 0.6 are seaside specialists and only grow near the sea.
    salt: float = 0.0
    # Wetter than this and it can't take hold: its roots rot (cacti, yuccas). None: no limit.
    water_max: float = None
    # Drier than this and it can't take hold: it needs soaked ground (cattails). None: no limit.
    water_min: float = None

    # --- not used by the growth rules ---
    notes: str = ""              # field-guide text, shown in the journal once it's identified
    fuel: float = None           # fire: how easily it catches (default: its form's)
    fire: str = None             # fire: "resprout" (comes back from the roots), "bark" (grown ones
                                 # often survive), "killed", or "none" (default: from its form)
    fire_follower: bool = False  # its seeds blow in and take on fresh ash (fireweed)
    cutting: str = None          # a bank plant you can plant from a cutting: what you plant
    fruit: str = None            # what animals eat off it (sim/critters.py): "berries", "nuts",
                                 # "cones" or "seeds"; default from its form (grasses and flowers:
                                 # seeds, conifers: cones), "none" for nothing

    @property
    def food(self):
        """What animals can eat off it: "berries", "nuts", "cones", "seeds", "fungi" or None."""
        if self.fruit is not None:
            return None if self.fruit == "none" else self.fruit
        if self.fungus:
            return "fungi"
        return {"grass": "seeds", "sedge": "seeds", "flower": "seeds", "conifer": "cones"}.get(self.form)

    @property
    def form_info(self):
        return FORMS[self.form]

    @property
    def fire_response(self):
        """What fire does to it: "resprout", "bark", "killed" or "none" (doesn't burn)."""
        if self.fire is not None:
            return self.fire
        return "none" if self.fungus or FORMS[self.form].fuel is None else "resprout"

    @property
    def fire_fuel(self):
        if self.fire_response == "none":
            return 0.0
        return self.fuel if self.fuel is not None else FORMS[self.form].fuel


class SpeciesError(ValueError):
    pass


def _check(where, key, name, value, default):
    """One value from a data file, checked against the field it's for. Returns it as the
    Species wants it (lists become tuples)."""
    def bad(msg):
        raise SpeciesError(f"{where}, [{key}] {name}: {msg} (got {value!r})")
    if name in ("leaf_color", "flower_color", "bark_color", "fall_color"):
        if not (isinstance(value, list) and len(value) == 3
                and all(isinstance(v, int) and 0 <= v <= 255 for v in value)):
            bad("should be a color, three whole numbers 0..255 like [108, 148, 72]")
        return tuple(value)
    if name == "lifespan":
        if not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, int) for v in value)
                and 0 < value[0] <= value[1]):
            bad("should be [shortest, longest] in days, like [150, 300]")
        return tuple(value)
    if name == "hosts":
        if not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
            bad('should be a list of species keys, like ["pine", "spruce"]')
        return tuple(value)
    if isinstance(default, bool) or name in ("aquatic", "deep", "floating", "annual", "fungus"):
        if not isinstance(value, bool):
            bad("should be true or false")
        return value
    if name in ("key", "name", "form", "crown", "leaves", "bloom", "notes", "fire", "cutting", "fruit"):
        if not isinstance(value, str):
            bad("should be text in quotes")
        return value
    if name in ("size", "height", "mature_age", "seeds", "seed_range", "bank"):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            bad("should be a whole number, 0 or more")
        return value
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        bad("should be a number")
    return float(value)


def _make(where, key, table):
    """A Species from its table in a data file."""
    known = {f.name: f for f in fields(Species)}
    for name in table:
        if name not in known or name == "key":
            close = difflib.get_close_matches(name, known, 1)
            hint = f' Did you mean "{close[0]}"?' if close else ""
            raise SpeciesError(f"{where}, [{key}]: unknown field \"{name}\".{hint}")
    values = {"key": key}
    for name, f in known.items():
        if name == "key":
            continue
        if name in table:
            values[name] = _check(where, key, name, table[name],
                                  None if f.default is MISSING else f.default)
        elif f.default is MISSING:
            raise SpeciesError(f"{where}, [{key}]: missing \"{name}\" (every species needs it)")
    sp = Species(**values)
    def bad(msg):
        raise SpeciesError(f"{where}, [{key}]: {msg}")
    if sp.form not in FORMS:
        bad(f'form "{sp.form}" is not one the game knows: {", ".join(FORMS)}')
    if sp.crown not in FORMS[sp.form].crowns:
        bad(f'crown "{sp.crown}" is not one a {sp.form} can have: {", ".join(FORMS[sp.form].crowns)}')
    if sp.leaves not in LEAVES:
        bad(f'leaves "{sp.leaves}" should be one of: {", ".join(LEAVES)}')
    if sp.bloom not in BLOOMS:
        bad(f'bloom "{sp.bloom}" should be one of: {", ".join(BLOOMS)}')
    if sp.fire is not None and sp.fire not in FIRE:
        bad(f'fire "{sp.fire}" should be one of: {", ".join(FIRE)}')
    if sp.fruit is not None and sp.fruit not in FRUITS:
        bad(f'fruit "{sp.fruit}" should be one of: {", ".join(FRUITS)}')
    if sp.size not in (1, 2):
        bad("size should be 1 (one tile) or 2 (a 2 x 2 block)")
    if sp.water_min is not None and not 0 <= sp.water_min < sp.water:
        bad(f"water_min should be at least 0 and below water (got {sp.water_min})")
    if sp.water_max is not None and not sp.water < sp.water_max <= 1:
        bad(f"water_max should be above water and at most 1 (got {sp.water_max})")
    for name, lo, hi in (("soil", 0, 1), ("water", 0, 1), ("shade", 0, 1), ("salt", 0, 1),
                         ("seed_chance", 0, 1), ("clear", -1, 1)):
        if not lo <= getattr(sp, name) <= hi:
            bad(f"{name} should be between {lo} and {hi} (got {getattr(sp, name)})")
    if sp.temp_range <= 0:
        bad("temp_range should be more than 0")
    if sp.fungus and not sp.hosts:
        bad('a fungus needs hosts: tree species keys, or "log", "burn" or "ring"')
    if sp.hosts and not sp.fungus and tuple(sp.hosts) != ("network",):
        bad('a plant (not a fungus) can only have hosts = ["network"]: it lives off the fungus network')
    if sp.leaves == "fungus" and not sp.fungus:
        bad('leaves = "fungus" is only for fungi (fungus = true)')
    return sp


def load(folder=FOLDER):
    """Every species in the data folder, in file name order and then in the order they're
    written, as {key: Species}."""
    out = {}
    names = sorted(n for n in os.listdir(folder) if n.endswith(".toml"))
    for n in names:
        where = os.path.join("data", "species", n)
        try:
            with open(os.path.join(folder, n), "rb") as f:
                data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise SpeciesError(f"{where}: can't read it: {e}") from None
        for key, table in data.items():
            if not isinstance(table, dict):
                raise SpeciesError(f"{where}: \"{key}\" should be a [species] table")
            if key in out:
                raise SpeciesError(f"{where}: [{key}] is already used by another species")
            out[key] = _make(where, key, table)
    for sp in out.values():
        for h in sp.hosts:
            if h not in out and h not in SPECIAL_HOSTS:
                raise SpeciesError(f"[{sp.key}] hosts: no species called \"{h}\"")
    if not out:
        raise SpeciesError(f"no species found in {folder}")
    return out


SPECIES = load()

"""The small life in a jar of water: what the lab counts under the microscope. Pure data.

Every jar of water you study at the lab (lakes, rivers and the sea) is looked at under the
microscope, and the organisms in it are counted: algae and diatoms per mL, the tiny animals
per liter. The organisms are in data/plankton.toml. What's in the jar follows from how the
water was when you filled it, the way it does for real:

  Fresh water - cool, clear spring lakes: star diatoms. Warm, rich, still water: pond silk,
                and in a bloom the blue-green algae. Rotting, rich water: slipper animalcules.
                From the bed (a scoop of the bottom goes in too): mayfly and stonefly nymphs
                need clean, cold, oxygen-rich water, while bloodworms and sludge worms get by
                where little else can breathe. Scientists score a stream by those animals (a
                "biotic index"): it tells you how the water has been for months, not just today.
  The sea     - when cold water wells up in spring, chain diatoms bloom, then the copepods and
                krill that eat them. In a warm, calm spell at the end of summer the
                dinoflagellates take over, and some make toxins that build up in shellfish:
                monitoring those is one of the main reasons sea water is sampled.

Fields of an organism (data/plankton.toml):
  name, common     what it is, and its everyday name
  water            "fresh" or "sea"
  group            diatom, green alga, cyanobacterium, protozoan, rotifer, water flea, copepod,
                   insect larva, worm, dinoflagellate, krill, larva or jelly
  unit             counted per "mL" or per "L"
  base             how many in a jar when everything suits it
  temp             [low, high] degrees C it does best between
  nutr             -1 (likes poor water) .. 1 (likes rich water)
  oxygen           the oxygen it needs (0..1); below 0: it does best where there's little
  mud              -1 (needs clear water) .. 1 (does well in mud)
  algae            how much more of it in an algae bloom (fresh water)
  flow             "river", "lake", "still" (lakes, and a little in slow rivers) or "any"
  season           [from, to]: the part of the year (0 = start of spring .. 1) it's at its peak
  score            for the animals from the bed: 1 (lives in the dirtiest water) .. 10 (only
                   the cleanest)
  upwell, bloom, redtide, plume, deep, rocky
                   (the sea) how much it goes with cold upwelled water, a diatom bloom, a warm
                   calm red-tide spell, a river's fresh plume, deep water close by, a rocky shore
  harm             if it can make a toxin: what that means
  about            a line about it for the journal
"""
import math
import pathlib
import tomllib
from dataclasses import dataclass

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "plankton.toml"
GROUPS = ("diatom", "green alga", "cyanobacterium", "protozoan", "rotifer", "water flea", "copepod",
          "insect larva", "worm", "dinoflagellate", "krill", "larva", "jelly")
PLANTS = ("diatom", "green alga", "cyanobacterium", "dinoflagellate")   # (make food from light)
BULK = {"diatom": 1.0, "green alga": 2.0, "cyanobacterium": 0.3, "dinoflagellate": 6.0}   # (a dinoflagellate is a big cell)
HARMFUL = {"microcystis": 200, "pseudonitzschia": 150, "alexandrium": 8}   # per mL: enough to matter


@dataclass
class Organism:
    key: str
    name: str
    common: str
    water: str
    group: str
    unit: str
    base: float
    temp: tuple
    about: str
    nutr: float = 0.0
    oxygen: float = 0.0
    mud: float = 0.0
    algae: float = 0.0
    flow: str = "any"
    season: tuple = None
    score: int = 0
    upwell: float = 0.0
    bloom: float = 0.0
    redtide: float = 0.0
    plume: float = 0.0
    deep: float = 0.0
    rocky: float = 0.0
    harm: str = ""

    @property
    def plant(self):
        return self.group in PLANTS


def _load():
    with open(DATA, "rb") as f:
        data = tomllib.load(f)
    fields = set(Organism.__dataclass_fields__) - {"key"}
    out = {}
    for key, d in data.items():
        bad = set(d) - fields
        if bad:
            raise ValueError(f"data/plankton.toml [{key}]: unknown field {', '.join(sorted(bad))}")
        if d.get("water") not in ("fresh", "sea") or d.get("group") not in GROUPS or d.get("unit") not in ("mL", "L"):
            raise ValueError(f"data/plankton.toml [{key}]: water, group or unit isn't one of the allowed ones")
        if d.get("flow", "any") not in ("river", "lake", "still", "any"):
            raise ValueError(f"data/plankton.toml [{key}]: flow must be river, lake, still or any")
        d = dict(d, temp=tuple(d["temp"]), season=tuple(d["season"]) if "season" in d else None)
        out[key] = Organism(key=key, **d)
    return out


ORGANISMS = _load()


def _fit(o, r, sea):
    """How well the water in a reading suits an organism (1 = as at its base count)."""
    lo, hi = o.temp
    t = r["temp"]
    off = lo - t if t < lo else t - hi if t > hi else 0.0
    f = math.exp(-(off / 3.0) ** 2)
    f *= min(3.0, max(0.05, 1 + o.nutr * (r["nutr"] - 0.45) * 2.2))
    f *= min(3.0, max(0.05, 1 + o.mud * (r["mud"] - 0.3) * 2.0))
    ox = r["oxygen"]
    if o.oxygen >= 0:
        f *= min(1.0, max(0.0, (ox - o.oxygen) / 0.15 + 1))
    else:                                   # (does best where the others can't breathe)
        f *= 0.15 + (-o.oxygen) * (1 - ox) * 3
    if o.season:
        a, b = o.season
        p = r.get("phase", 0.3)
        inside = a <= p <= b if a <= b else (p >= a or p <= b)
        f *= 1.0 if inside else 0.2
    if sea:
        f *= max(0.05, 1 + o.upwell * (r["upwell"] - 0.3))
        f *= 1 + o.bloom * r["chl"] + o.redtide * r["redtide"] + o.plume * r["plume"]
        f *= max(0.1, 1 + o.deep * (r["deep"] - 0.3)) * max(0.1, 1 + o.rocky * (r["rocky"] - 0.3))
    else:
        f *= 1 + o.algae * r["algae"] ** 2
        river = r.get("kind") == "river"
        f *= {"any": 1.0, "river": 1.0 if river else 0.04, "lake": 0.1 if river else 1.0,
              "still": 0.3 if river else 1.0}[o.flow]
    return f


def count(reading, sea, rng):
    """{organism key: how many per its unit} in a jar of this water (only those found)."""
    out = {}
    for o in ORGANISMS.values():
        if (o.water == "sea") != sea:
            continue
        expect = o.base * _fit(o, reading, sea) * math.exp(rng.gauss(0, 0.45))
        if expect >= 1:
            out[o.key] = int(round(expect, -1 if expect >= 100 else 0))
        elif rng.random() < expect:
            out[o.key] = 1
    return out


def life_of(reading, sea, seed):
    """The jar's count (worked out again the same way if a reading from before the lab had a
    counting chamber is looked at)."""
    if "life" in reading:
        return reading["life"]
    import random
    return count(reading, sea, random.Random(seed))


def biotic_score(life):
    """Fresh water: the average cleanliness score of the bed animals found, the commoner ones
    counting a little more (None if none)."""
    got = [(ORGANISMS[k].score, math.log2(1 + n)) for k, n in life.items() if ORGANISMS[k].score]
    weight = sum(w for _, w in got)
    return sum(s * w for s, w in got) / weight if got else None


def score_words(score):
    if score is None:
        return "no bed animals in the jar"
    return ("excellent" if score >= 7.5 else "good" if score >= 5.5 else "fair" if score >= 3.5 else "poor") + \
        f" ({score:.1f} of 10)"


def harmful(life):
    """[(organism, count)] of toxin-makers found in numbers that matter."""
    return [(ORGANISMS[k], n) for k, n in life.items() if k in HARMFUL and n >= HARMFUL[k]]


def community(life):
    """Which kind of plant plankton leads by bulk, in words ("diatoms", "dinoflagellates"...),
    the way scientists compare them (one big cell is worth many small ones)."""
    by = {}
    for k, n in life.items():
        o = ORGANISMS[k]
        if o.plant and o.unit == "mL":
            by[o.group] = by.get(o.group, 0) + n * BULK[o.group]
    if not by:
        return "hardly any"
    g = max(by, key=by.get)
    return {"diatom": "diatoms", "green alga": "green algae", "cyanobacterium": "blue-green algae",
            "dinoflagellate": "dinoflagellates"}[g]

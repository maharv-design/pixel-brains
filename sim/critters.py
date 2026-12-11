"""Animals (PLAN.md 19): one store for every animal in the world, and how they live.

Every animal is a real individual with a home, an energy budget, an age and a brain
(sim/critter_brain.py), kept in numpy arrays like the plants (PlantStore). The kinds of animal
are data (data/critters/*.toml): what they eat, where they live, how jumpy they are.

Two levels of detail:
  * Live (near you, at the live speed): each animal acts moment to moment. Every second or
    so its brain picks an activity (forage, rest, flee, flock) from what it senses, and it
    does it the way its kind moves (`moves`): a bird flies, hops, perches and pecks; a
    squirrel scampers, bounds along the ground and runs up a trunk; a woodpecker clings to trunks
    and snags; a duck paddles about on the water and sleeps out on it; a heron stands still in
    the shallows; a rabbit or a deer walks
    and grazes, lies up in cover, and bolts (a rabbit for the nearest bush, a deer far off). It notices you (its flight distance: stand still
    and it lets you closer), and an alarm call makes every animal in earshot that heeds it dive
    for cover, whatever its kind.
  * Daily (everywhere else, and at the faster speeds): the same animals, one step a day. The
    brain's activity scores become how each animal splits its day, so the food it gets, the
    energy it spends, whether it breeds and whether it lives come from the same choices.

They're tied into the plants:
  * Food comes off the plants, patch by patch (4 x 4 tiles): bugs from grass and flowers in the
    warm months (more after rain: worms), berries from berry bushes in late summer and autumn,
    seeds from grasses and flowers, acorns from oaks, cones from conifers, mushrooms in
    autumn; and for the plant eaters, grass (grasses and flowers, green from spring to
    autumn) and browse (the twigs and leaves of shrubs and young trees). Animals eat it down;
    it grows back as the plants make more.
  * Woodpeckers dig grubs out of trees, and far more out of dead wood: snags left by a fire,
    and fallen logs, so a burned forest feeds a boom of them. Mallards dabble for water plants
    on lakes and slow rivers; herons wade the shallows for fish, and there are more fish
    where the water is healthy (sim/water.py, `life`).
  * Seeds ride along: a bird that eats berries drops the seeds later wherever it perches, so
    berry bushes come up under trees. Jays bury acorns and pine seeds in autumn, scattered
    about, and dig most of them up in winter; the forgotten ones sprout in spring. Red
    squirrels pile cones in one big cache by home (a midden) and forget few.
  * Browsing costs the plants: where deer and hares eat the twigs hard, young trees die, so
    many deer slow the forest growing back.

Newcomers fly in from beyond the map when the land could feed more of a kind than live there
(the "rescue effect": a kind that dies out here comes back from outside), with wild brains, so
evolution here always has some fresh blood to contend with.

Animals breed in spring when they're well fed (young inherit the parent's brain, a little
changed), starve when food runs short, and die of old age.
"""
import math
import os
import tomllib
from dataclasses import MISSING, dataclass, fields

import numpy as np

import config
from sim import critter_brain as B
from sim import signs as SG
from sim.terrain import BIOME_NAMES
from sim.critter_sea import DIVE, SEA_MOVES, SeaLife, sea_behaviors

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "critters")
CELL = 4                       # tiles per food patch (a side)
FOODS = ("bugs", "berries", "seeds", "nuts", "cones", "fungi", "grass", "browse", "grubs", "fish", "weed",
         "seafish", "shellfish")
BUGS, BERRIES, SEEDS, NUTS, CONES, FUNGI, GRASS, BROWSE, GRUBS, FISH, WEED, SEAFISH, SHELLFISH = range(len(FOODS))
# (seafish: fish out in the sea; shellfish: mussels, barnacles and sand hoppers along the shore, sim/shore.py)
FEEDS = ("ground", "bush", "tree", "graze", "browse", "trunk", "swim", "wade", "hunt", "sea", "shore")
# (trunk: clings to trunks and snags, digging out grubs; swim: dabbles on open water;
#  wade: stands in the shallows or on the shore, watching for fish; sea: hunts fish out in the sea;
#  shore: picks over the shore at the water's edge and in the tide pools)
ROOSTS = ("tree", "conifer", "cover", "water", "shore", "sea", "pool")
# (cover: under a bush (ground animals); water: out on the water; shore: on the land at the sea's edge
#  (gulls; seals haul out there); sea: out at sea (porpoises); pool: in a tide pool (sea stars))
ACTIVE = ("day", "dusk", "night", "tide")   # tide: out at low tide, hidden while the tide is in   # day: rests at night; dusk: feeds dawn, dusk and night, lies up at
                                    # midday; night: hunts in the dark, roosts by day (owls)
FLOCKS = ("never", "winter", "always")
GROUPS = {"bird": ("back", "belly", "head", "wing", "beak"), "mammal": ("back", "belly", "tail"),
          "shore": ("back", "belly")}   # (their colors; shore: crabs, sea stars and the like)
MOVES = ("fly", "climb", "run", "swim", "scuttle", "still")
# (fly: birds; climb: on the ground and up trees (squirrels); run: ground only; swim: in the sea
#  (seals haul out on the shore); scuttle: at the water's edge (crabs); still: stays put (sea stars):
#  sim/critter_sea.py)
GROUND, PERCH, FLY = range(3)  # where an animal is: on the ground, up in a plant, on the move (flying;
                               # for a climber, running and climbing)
SIT, RUN, CLIMB, GRAZE = range(4)   # (the pose of an animal that doesn't fly, for drawing)
SHAPES = ("bird", "squirrel", "rabbit", "deer", "woodpecker", "duck", "heron", "raptor", "owl", "canid", "cat",
          "gull", "sandpiper", "seal", "porpoise", "crab", "seastar")
HABITATS = ("Sea",)            # habitats that aren't biomes   # which sprite it's drawn with
CALLS = {"song": ("bird_song",), "alarm": ("bird_alarm", "mammal_alarm"), "call": ("mammal_call",),
         "drum": ("drum",)}            # a kind's calls, and the events (sim/events.py) that sound them
SNAG_PERCH = -10               # perch values at or below this: on a snag (SNAG_PERCH - its id), not a plant
CLIMB_SPEED = 14.0             # art pixels a second up or down a trunk
CANOPY = 4.0                   # tiles: tree to tree closer than this, a climber goes through the crowns

# The energy budget (energy 0..1; per day).
NEED = 1.0                     # meals a day it can eat, foraging all day
MEAL = 0.6                     # energy per meal
COST = 0.3                     # energy a day just living
COLD_COST = 0.15               # ...more in the cold
REST_SAVE = 0.12               # resting saves this much a day (at full rest)
FLEE_COST = 0.25               # flying off from things all day costs this
# Food: what each plant makes in a day, at its best season (meals), and how long it keeps.
MAKES = {BUGS: 0.035, BERRIES: 0.5, SEEDS: 0.02, NUTS: 1.6, CONES: 0.25, FUNGI: 0.4, GRASS: 0.02, BROWSE: 0.15,
         GRUBS: 0.04, FISH: 0.025, WEED: 0.06, SEAFISH: 0.004, SHELLFISH: 0.25}
KEEPS = {BUGS: 0.5, BERRIES: 0.97, SEEDS: 0.985, NUTS: 0.98, CONES: 0.985, FUNGI: 0.85, GRASS: 0.9, BROWSE: 0.95,
         GRUBS: 0.97, FISH: 0.8, WEED: 0.9, SEAFISH: 0.8, SHELLFISH: 0.9}
ON_GROUND = np.array([1, 0.3, 1, 1, 0.5, 1, 1, 1, 0.5, 1, 1, 1, 1], np.float32)   # how much of each food is down on the ground
WEED_FORMS = ("lily", "emergent", "reed")   # water plants: duck food
GRUBS_IN = {"tree": 1.0, "snag": 8.0, "log": 4.0}   # beetle grubs: a grown tree has a few, dead wood many
SEA_FISH = 0.4                 # fish in the sea shallows, against fresh water (herons fish the shore too)
GRASS_FORMS = ("grass", "sedge", "flower", "cushion")
BROWSE_KILL = 0.005            # a day: chance a young tree dies where its patch's twigs are all eaten
CONIFER_BROWSE = 0.5           # ...less for young conifers (deer and hares prefer broadleaf twigs)
STOCK = 12                     # a patch holds at most this many days of making
BUG_FORMS = ("grass", "sedge", "flower", "fern", "cushion", "emergent")

BREED = (0.08, 0.3)            # when in the year animals nest (spring)
NEST_DAYS = 22                 # eggs to fledglings (a kind can say otherwise: nest_days)
GROWN = config.DAYS_PER_YEAR * 0.8
DIE_EACH_DAY = 0.0006          # bad luck, all year
DIE_YOUNG = 0.008              # ...and much more in their first year (about 60% don't make it)
SEED_CHANCE = 0.25             # a berry meal's seed dropped somewhere (per meal)
CACHE = (0.45, 0.72)           # when animals store food (autumn)
CACHE_EACH_DAY = 3             # seeds or cones put away a day (each is a meal kept for winter)
STASH_MAX = 30                 # meals a jay can keep track of (a kind can say otherwise: stash)
FORGET = 0.2                   # buried seeds never dug up again (they sprout in spring; kinds: forgets)
MAX_CACHES = 4000
RANGE = 2                      # patches each way an animal forages over in a day (its home range)
ARRIVE = 0.02                  # newcomers a day, as a share of the room there is for more
ROOM = 0.6                     # newcomers come while there are fewer than this share of what the land feeds

OBSERVE_GAP = 0.5              # seconds: the choices of an animal you watch are noted at most this often
SING_RATE = 0.15              # songs (or drums) a second from a bird resting on a perch
DAWN_CHORUS = 3.0             # ...this many times as often in the two hours after sunrise
HISTORY_EVERY = 4              # days between counts of every kind kept in Critters.history
HISTORY_KEPT = 900             # ...this many (about 30 years)
LIVE_RANGE = 28                # tiles from you: animals this close act moment to moment
ALARM_REACH = 12               # tiles an alarm call carries (at alarm = 1)
ALARM_TIME = 4.0               # seconds animals stay alarmed
FEMALE, MALE = 0, 1
# Hunting (PLAN.md 19e). A predator takes prey up to its own size, and only the young of bigger
# kinds (coyotes take fawns; cougars, grown deer).
HUNT_REACH = 3                 # patches each way a predator hunts over in a day (at least: a third of
                               # its territory, so a hawk scans a wide stretch of country)
PAIR_TERRITORY = 60            # tiles: newcomers of kinds this spread out come as a pair (one of each sex)
WAIT_HUNT = 0.4                # hunters still hunt while resting: a hawk on a perch is watching the ground
HUNTER_COST = 0.5              # hunters live slower: they rest most of the day and can go days between meals
HUNT_TRIES = 5.0               # hunts a day, at full effort
HUNT_SUCCESS = 0.5             # chance one comes off, when prey is plentiful...
HUNT_HALF = 1.0                # ...and half that with this much (catchable, out in the open) prey about
PREY_YIELD = 0.05              # meals a day a predator's home can spare per meal of prey living there
FEAR_SCALE = 1.5               # predators about (weighted) that make prey feel fully in danger
CHASE_REACH = 14               # tiles: near you, a hunter goes for prey this close
CATCH_REACH = 1.3              # tiles: close enough at the end of a rush to grab
CATCH = 0.45                   # chance a rush ends in a catch (less in cover)
EAT_TIME = (20.0, 40.0)        # seconds a hunter sits eating after a catch
ANTLERS = (0.1, 0.85)          # when in the year males carry antlers (grown through summer, shed in late winter)
RUT = (0.55, 0.72)             # autumn: bucks join the does (the rest of the year they keep apart)


class CritterError(ValueError):
    pass


@dataclass
class Kind:
    key: str
    name: str
    looks: str                 # how it looks before you know what it is
    group: str                 # "bird" or "mammal"
    colors: dict               # bird: back, belly, head, wing, beak; mammal: back, belly, tail: [r, g, b]
    size: int                  # body length in art pixels
    diet: dict                 # food -> how much it likes it (0..1)
    feeds: str                 # where it feeds: "ground", "bush" or "tree"
    habitat: tuple             # biome names
    roost: str                 # where it sleeps: "tree" (any), "conifer" or "cover" (under bushes)
    flight: float              # tiles: flight distance (how close you can get)
    hop_speed: float           # tiles a second, pottering about (hops, scampers)
    alarm: float               # how far its alarm call carries, 0..1
    listens: float             # how much it heeds others' alarms, 0..1
    flock: str
    caches: tuple
    lifespan: tuple            # years
    clutch: int
    density: float             # per 100 tiles that suit it, at the start
    territory: float           # tiles: nests of its kind are at least this far apart; the rest wait
    notes: str = ""
    crest: bool = False
    moves: str = "fly"         # "fly" (birds) or "climb" (runs on the ground and up trees)
    fly_speed: float = 0.0     # tiles a second, flying
    run_speed: float = 0.0     # tiles a second, running (climbers)
    nest_days: int = NEST_DAYS # mating to young out of the nest
    stash: int = STASH_MAX     # stored meals it can keep track of
    forgets: float = FORGET    # share of stored food never fetched again (seeds of it sprout)
    cache_spread: float = 6.0  # tiles: how far from where it's foraging it hides food (small: one pile)
    active: str = "day"        # "day", or "dusk" (feeds at dawn, dusk and night; lies up at midday)
    litters: int = 1           # broods or litters a year
    shape: str = None          # its sprite: "bird", "squirrel", "rabbit", "deer" (default from how it moves)
    winter_colors: dict = None # a different coat in winter (snowshoe hare: white)
    bounds: float = 0.0        # art pixels: how high it springs as it runs off (mule deer stot)
    mixes: bool = False        # joins mixed flocks of other kinds that mix (chickadees in winter)
    female_colors: dict = None # how the females differ (any colors that change: a brown hen mallard)
    female_looks: str = None   # ...and how she looks before you know what she is
    antlers: bool = False      # the males grow antlers in summer and drop them in late winter (deer)
    prey: dict = None          # predators: kinds it hunts -> how much it goes for each (0..1)
    calls: dict = None         # what its calls sound like: song, alarm, call (a squirrel's rattle), drum


def load(folder=FOLDER):
    known = {f.name: f for f in fields(Kind)}
    out = {}
    for n in sorted(x for x in os.listdir(folder) if x.endswith(".toml")):
        where = os.path.join("data", "critters", n)
        with open(os.path.join(folder, n), "rb") as f:
            data = tomllib.load(f)
        for key, t in data.items():
            def bad(msg):
                raise CritterError(f"{where}, [{key}]: {msg}")
            for name in t:
                if name not in known or name == "key":
                    bad(f'unknown field "{name}"')
            missing = [name for name, f in known.items()
                       if name != "key" and name not in t and f.default is MISSING]
            if missing:
                bad(f"missing {', '.join(missing)}")
            t = dict(t)
            for name in ("habitat", "caches", "lifespan"):
                t[name] = tuple(t[name])
            k = Kind(key=key, **t)
            if k.feeds not in FEEDS:
                bad(f'feeds should be one of {", ".join(FEEDS)}')
            if k.flock not in FLOCKS:
                bad(f'flock should be one of {", ".join(FLOCKS)}')
            if k.group not in GROUPS:
                bad(f'group should be one of {", ".join(GROUPS)}')
            if k.moves not in MOVES:
                bad(f'moves should be one of {", ".join(MOVES)}')
            if (k.moves == "fly") != (k.fly_speed > 0):
                bad("a flier needs fly_speed (and only fliers have one)")
            if k.moves in ("climb", "run", "swim", "scuttle") and k.run_speed <= 0:
                bad(f"a {k.moves} animal needs run_speed")
            if k.roost not in ROOSTS:
                bad(f'roost should be one of {", ".join(ROOSTS)}')
            if k.active not in ACTIVE:
                bad(f'active should be one of {", ".join(ACTIVE)}')
            if k.shape is None:
                k.shape = {"fly": "bird", "climb": "squirrel", "run": "rabbit", "swim": "seal", "scuttle": "crab",
                           "still": "seastar"}[k.moves]
            if k.feeds in ("trunk", "swim", "wade") and k.moves != "fly":
                bad(f'only birds can feed "{k.feeds}"')
            if k.shape not in SHAPES:
                bad(f'shape should be one of {", ".join(SHAPES)}')
            for c in (k.winter_colors or {}):
                if c not in GROUPS[k.group]:
                    bad(f'winter_colors: "{c}" is not one of its colors')
            for c in (k.calls or {}):
                if c not in CALLS:
                    bad(f'calls: "{c}" should be one of {", ".join(CALLS)}')
            for c in (k.female_colors or {}):
                if c not in k.colors:
                    bad(f'female_colors: "{c}" is not one of its colors')
            for food in list(k.diet) + list(k.caches):
                if food not in FOODS:
                    bad(f'"{food}" is not a food: {", ".join(FOODS)}')
            for b in k.habitat:
                if b not in BIOME_NAMES and b not in HABITATS:
                    bad(f'habitat "{b}" is not a biome: {", ".join(BIOME_NAMES + list(HABITATS))}')
            for c in GROUPS[k.group]:
                if c not in k.colors:
                    bad(f'colors needs "{c}"')
            k.colors = {c: tuple(v) for c, v in k.colors.items()}
            if k.winter_colors:
                k.winter_colors = {**k.colors, **{c: tuple(v) for c, v in k.winter_colors.items()}}
            if k.female_colors:
                k.female_colors = {**k.colors, **{c: tuple(v) for c, v in k.female_colors.items()}}
            out[key] = k
    for key, k in out.items():
        for p in (k.prey or {}):
            if p not in out:
                raise CritterError(f'data/critters, [{key}]: prey "{p}" is not an animal')
    return out


def meal_of(prey, age):
    """Meals one catch is worth: by the prey's size (a young one, less)."""
    return (prey.size / 6) ** 2 * min(1.0, 0.3 + age / GROWN)


KINDS = load()

ACTIVITY_WORDS = {
    (B.FORAGE, "ground"): "hopping about, looking for food", (B.FORAGE, "bush"): "picking berries",
    (B.FORAGE, "tree"): "working through the branches for food", B.REST: "sitting quietly",
    (B.FORAGE, "trunk"): "hitching up a trunk, tapping for grubs", (B.FORAGE, "swim"): "dabbling for water plants",
    (B.FORAGE, "wade"): "standing still in the shallows, watching for fish",
    (B.FORAGE, "hunt"): "watching the ground from a high perch",
    B.FLEE: "flying off", B.FLOCK: "joining the others",
}
MAMMAL_WORDS = {
    (B.FORAGE, "ground"): "nosing about on the ground for food", (B.FORAGE, "tree"): "feeding up in the branches",
    (B.FORAGE, "bush"): "picking at the berries", B.REST: "sitting still, tail curled over its back",
    B.FLEE: "dashing for a tree", B.FLOCK: "chasing another",
}
GROUND_WORDS = {
    (B.FORAGE, "graze"): "grazing", (B.FORAGE, "browse"): "browsing on twigs and leaves",
    (B.FORAGE, "hunt"): "prowling, nose to the ground",
    B.REST: "lying up in cover", B.FLEE: "bolting", B.FLOCK: "moving with the others",
}


class Critter:
    """A handle on one animal in the store (for pointing at it and the inspector)."""
    __slots__ = ("store", "slot", "id")
    species = None             # (not a plant)
    critter = True

    def __init__(self, store, slot):
        self.store, self.slot, self.id = store, slot, int(store.id[slot])

    @property
    def alive(self):
        return bool(self.store.alive[self.slot]) and int(self.store.id[self.slot]) == self.id

    @property
    def kind(self):
        return self.store.kinds[self.store.kind[self.slot]]

    def __getattr__(self, name):
        if name in Critters.ARRAYS:
            return getattr(self.store, name)[self.slot]
        raise AttributeError(name)


class Critters(SeaLife):
    ARRAYS = ("alive", "kind", "id", "x", "y", "alt", "ox", "mode", "act", "energy", "age", "life", "hx", "hy",
              "perch", "tx", "ty", "talt", "tox", "sx", "sy", "salt", "sox", "prog", "dist", "timer", "hop",
              "facing", "gut", "gut_parent", "gut_at", "stash", "bred", "realized", "got", "alarm_at", "pose",
              "broods", "sex", "hunt", "meal_at")

    def __init__(self, world, capacity=256):
        self.world = world
        self.kinds = list(KINDS.values())
        self.kind_index = {k.key: i for i, k in enumerate(self.kinds)}
        self.rng = np.random.default_rng(world.seed * 53 + 1)
        self.n = 0
        self._next_id = 1
        self._alloc(capacity)
        self.h, self.w = -(-world.height // CELL), -(-world.width // CELL)
        self.food = np.zeros((len(FOODS), self.h, self.w), np.float32)    # meals there now
        self.make = np.zeros_like(self.food)                               # meals made a day
        self.caches = []           # [x, y, species index, parent plant slot, kind]: food put away
        self.nests = []            # [day due, parent slot, young]
        self.alarms = []           # [x, y, until (seconds), reach (tiles), kind index]: calls ringing out
        self.perch_spot = None     # set by the renderer: (plant, seed) -> (dx, alt) art pixels
        self.clock = 0.0           # live seconds
        self.signs = {}            # (x, y) -> signs.Sign: tracks, droppings, feathers... (sim/signs.py)
        self.observe = set()       # slots you're watching (sim/fieldwork.py)...
        self.observed = {}         # ...and their choices: slot -> [(senses, choice, time)]
        self.history = []          # [(day, [how many of each kind])], every HISTORY_EVERY days: the truth,
                                   # to set beside your own counts (sim/fieldwork.py)
        self._next_sign = 1
        self._kind_tables()
        self._scan()
        self.food = self.make * STOCK * 0.5           # the land starts with some food about
        self._scan()
        self._spawn()

    def __setstate__(self, state):
        """Loading a save (sim/save.py): the kinds come from today's data files (kinds added
        since then join with none living yet, and come in as newcomers), and anything new
        since the save starts empty."""
        self.__dict__.update(state)
        old = [k.key for k in self.kinds]
        self.kinds = [KINDS.get(key, k) for key, k in zip(old, self.kinds)] +                      [k for key, k in KINDS.items() if key not in old]
        self.kind_index = {k.key: i for i, k in enumerate(self.kinds)}
        self._kind_tables()
        for name in ("food", "make"):
            a = getattr(self, name)
            if a.shape[0] < len(FOODS):
                setattr(self, name, np.concatenate([a, np.zeros((len(FOODS) - a.shape[0],) + a.shape[1:], a.dtype)]))
        if "sex" not in state:                       # (saves from before animals had a sex)
            self.sex = (self.rng.random(len(self.alive)) < 0.5).astype(np.int8)
        if "hunt" not in state:
            self.hunt = np.full(len(self.alive), -1, np.int32)
            self.meal_at = np.full(len(self.alive), -1e9, np.float32)
        for name in self.ARRAYS:
            if not hasattr(self, name):
                setattr(self, name, np.zeros(len(self.alive), np.int8))
        self.__dict__.pop("_food_of", None)          # (the plants' foods: worked out again)
        if "signs" not in state:
            self.signs, self._next_sign = {}, 1
        if "history" not in state:
            self.history = []
        self.observe, self.observed = set(), {}

    def _kind_tables(self):
        k = self.kinds
        self._mammal_of = np.array([kd.group == "mammal" for kd in k], bool)
        self.diet = np.array([[kd.diet.get(f, 0.0) for f in FOODS] for kd in k], np.float32)
        self.prey = np.array([[(kd.prey or {}).get(o.key, 0.0) for o in k] for kd in k], np.float32)  # [hunter, prey]
        self.sizes = np.array([kd.size for kd in k], np.float32)
        self.hunter = self.prey.sum(1) > 0
        self.hunt_reach = np.array([max(HUNT_REACH, round(kd.territory / CELL / 3)) for kd in k])
        self.cost = np.where(self.hunter, HUNTER_COST, 1.0).astype(np.float32)

    # --- the store ---

    def _alloc(self, cap):
        f, i = np.float32, np.int32
        spec = {"alive": bool, "kind": np.int16, "id": i, "x": f, "y": f, "alt": f, "ox": f, "mode": np.int8,
                "act": np.int8, "energy": f, "age": f, "life": f, "hx": f, "hy": f, "perch": i, "tx": f, "ty": f,
                "talt": f, "tox": f, "sx": f, "sy": f, "salt": f, "sox": f, "prog": f, "dist": f, "timer": f,
                "hop": f, "facing": np.int8, "gut": np.int16, "gut_parent": i, "gut_at": f, "stash": f,
                "bred": np.int16, "realized": bool, "got": f, "alarm_at": f, "pose": np.int8, "broods": np.int8, "sex": np.int8,
                "hunt": i, "meal_at": f}
        for name, dt in spec.items():
            old = getattr(self, name, None)
            new = np.zeros(cap, dt)
            if old is not None:
                new[:len(old)] = old
            setattr(self, name, new)
        old = getattr(self, "brain", None)
        self.brain = np.zeros((cap, B.P), np.float32)
        if old is not None:
            self.brain[:len(old)] = old

    def add(self, kind, x, y, age, energy, brain):
        free = np.flatnonzero(~self.alive[:self.n])
        if len(free):
            s = int(free[0])
        else:
            if self.n == len(self.alive):
                self._alloc(len(self.alive) * 2)
            s = self.n
            self.n += 1
        for name in self.ARRAYS:
            getattr(self, name)[s] = 0
        k = self.kinds[kind]
        self.alive[s], self.kind[s], self.id[s] = True, kind, self._next_id
        self._next_id += 1
        self.x[s] = self.hx[s] = x
        self.y[s] = self.hy[s] = y
        self.age[s], self.energy[s] = age, energy
        self.life[s] = self.rng.uniform(*k.lifespan) * config.DAYS_PER_YEAR
        self.brain[s] = brain
        self.perch[s] = -1
        self.gut[s] = -1
        self.facing[s] = 1 if self.rng.random() < 0.5 else -1
        self.bred[s] = -1
        self.hunt[s] = -1
        self.meal_at[s] = -1e9
        self.sex[s] = MALE if self.rng.random() < 0.5 else FEMALE
        self._settle(s)
        return s

    def living(self):
        return np.flatnonzero(self.alive[:self.n])

    def handle(self, slot):
        return Critter(self, slot)

    def count(self, key):
        i = self.kind_index[key]
        return int((self.alive[:self.n] & (self.kind[:self.n] == i)).sum())

    # --- what the land offers ---

    def _scan(self):
        """Food the plants make today, patch by patch, and where there's somewhere to perch."""
        w = self.world
        st = w.store
        slots = st.living()
        sp = st.sp[slots]
        x, y = st.x[slots].astype(np.int64), st.y[slots].astype(np.int64)
        mature = st.age[slots] >= w.SP_MATURE[sp]
        sturdy = st.age[slots] >= w.SP_MATURE[sp] * 0.3          # big enough to perch in
        cell = (y // CELL) * self.w + x // CELL
        n = self.h * self.w
        if not hasattr(self, "_food_of"):
            sl = w.species_list
            self._food_of = np.array([FOODS.index(s.food) if s.food else -1 for s in sl], np.int8)
            self._bugs_of = np.array([s.form in BUG_FORMS for s in sl])
            self._tree_of = np.array([s.form_info.tree for s in sl])
            self._conifer_of = np.array([s.form == "conifer" for s in sl])
            self._bush_of = np.array([s.form == "bush" for s in sl])
            self._grass_of = np.array([s.form in GRASS_FORMS for s in sl])
            self._weed_of = np.array([s.form in WEED_FORMS for s in sl])
            self._water_places()
        phase = w.climate.phase(w.time)
        season = {
            BUGS: max(0.0, min(1.0, 0.2 + 1.1 * math.sin(2 * math.pi * phase))) * (1 + max(0.0, w.climate.wetness)),
            BERRIES: _bump(phase, 0.38, 0.5, 0.75, 0.85),
            SEEDS: _bump(phase, 0.33, 0.45, 0.7, 0.98),
            NUTS: _bump(phase, 0.45, 0.52, 0.65, 0.72),
            CONES: 0.4 + 0.6 * _bump(phase, 0.4, 0.5, 0.7, 0.8),
            FUNGI: _bump(phase, 0.52, 0.6, 0.78, 0.86),        # mushrooms come up in autumn
            GRASS: 0.15 + 0.85 * _bump(phase, 0.0, 0.1, 0.55, 0.72),   # green from spring to autumn
            BROWSE: 0.45 + 0.55 * _bump(phase, 0.04, 0.14, 0.58, 0.7),  # twigs all year, leaves in summer
            GRUBS: 0.7 + 0.3 * _bump(phase, 0.05, 0.2, 0.6, 0.75),
            FISH: 0.5 + 0.5 * _bump(phase, 0.05, 0.2, 0.65, 0.8),
            WEED: 0.2 + 0.8 * _bump(phase, 0.05, 0.15, 0.6, 0.75),     # green water plants spring to autumn
            SEAFISH: 0.7 + 0.3 * _bump(phase, 0.1, 0.25, 0.6, 0.8),      # (herring and smelt run in summer)
            SHELLFISH: 0.8 + 0.2 * _bump(phase, 0.05, 0.2, 0.65, 0.8),
        }
        young_tree = self._tree_of[sp] & (st.age[slots] < w.SP_MATURE[sp] * 0.6)   # (within reach of a deer)
        for f in range(len(FOODS)):
            if f == BUGS:
                sel = self._bugs_of[sp]
                weight = 0.6 + w.moisture[y[sel], x[sel]]
            elif f == GRASS:
                sel, weight = self._grass_of[sp], None
            elif f == BROWSE:
                sel, weight = self._bush_of[sp] | young_tree, None
            elif f == WEED:
                sel, weight = self._weed_of[sp], None
            elif f == GRUBS:
                sel, weight = self._tree_of[sp] & mature, None
            elif f in (FISH, SEAFISH, SHELLFISH):
                sel, weight = np.zeros(len(sp), bool), None
            else:
                sel = (self._food_of[sp] == f) & mature
                weight = None
            made = np.bincount(cell[sel], weight, n).reshape(self.h, self.w)
            if f == GRUBS:
                made = made + self._dead_wood(n)
            elif f == FISH:
                made = made + self._fish(n)
            elif f in (SEAFISH, SHELLFISH):
                made = made + self._shore_food(f, n)
            made = made * MAKES[f] * season[f]
            self.make[f] = made
            self.food[f] = np.minimum(self.food[f] * KEEPS[f] + made, np.maximum(made * STOCK, self.food[f] * KEEPS[f]))
        # Perches: grown trees (and bushes), sorted by patch, for finding one quickly.
        perch = (self._tree_of[sp] & sturdy) | (self._bush_of[sp] & mature)
        ps, pc = slots[perch], cell[perch]
        order = np.argsort(pc, kind="stable")
        self._perch_slots, self._perch_cells = ps[order], pc[order]
        self._perch_start = np.searchsorted(self._perch_cells, np.arange(n + 1))
        self._perch_ids = np.array([st.objs[p].id for p in ps], np.int64) if len(ps) else np.zeros(0, np.int64)
        self._trees_per_cell = np.bincount(cell[self._tree_of[sp] & sturdy], minlength=n).reshape(self.h, self.w)
        self._cover_per_cell = np.bincount(cell[perch], minlength=n).reshape(self.h, self.w)   # bushes and trees
        self._young_trees = (slots[young_tree], cell[young_tree])
        self._berry = _group(cell[(self._food_of[sp] == BERRIES) & mature], slots[(self._food_of[sp] == BERRIES) & mature], n)
        sel = np.isin(self._food_of[sp], (NUTS, CONES)) & mature
        self._nut = _group(cell[sel], slots[sel], n)
        self._biome_cell = self.world.terrain.biome[::CELL, ::CELL]
        self._homes = {}

    def _water_places(self):
        """Where the water birds go (the land and water don't change): open fresh water to
        swim on, and shallows and shores to wade along, with how much of each per patch."""
        t = self.world.terrain
        n = self.h * self.w
        H, W = t.is_water.shape
        fresh = t.is_water & ~t.sea
        water = t.is_water
        near = np.zeros_like(water)                         # land beside water: the shore
        near[1:] |= water[:-1]; near[:-1] |= water[1:]; near[:, 1:] |= water[:, :-1]; near[:, :-1] |= water[:, 1:]
        self._swim = fresh
        self._wade = (water & (t.depth <= 1)) | (near & ~water & ~t.wall)
        yy, xx = np.nonzero(water & (t.depth <= 1))
        self._fish_cells = (yy // CELL) * self.w + xx // CELL
        self._fish_tiles = (yy, xx)
        self._fish_sea = np.where(t.sea[yy, xx], SEA_FISH, 1.0).astype(np.float32)
        def per_cell(mask):
            y, x = np.nonzero(mask)
            return np.bincount((y // CELL) * self.w + x // CELL, minlength=n).reshape(self.h, self.w)
        self._swim_per_cell = per_cell(fresh)
        self._wade_per_cell = per_cell(self._wade)
        self._sea_places()

    def _fish(self, n):
        """Fish in the shallows, patch by patch: more where the water is healthy (water.life)."""
        life = self.world.water.life[self._fish_tiles] * self._fish_sea
        return np.bincount(self._fish_cells, life, n).reshape(self.h, self.w)

    def _dead_wood(self, n):
        """Grubs in snags and fallen logs (snags fresh from a fire are full of beetles)."""
        w = self.world
        things = [(t, GRUBS_IN["snag"] * (1.0 if t.rot < 2 else 0.4)) for t in w.snags] + \
                 [(t, GRUBS_IN["log"] * (1.0 if t.rot < 2 else 0.5)) for t in w.logs]
        if not things:
            return 0.0
        cells = np.array([min(self.h - 1, int(t.y) // CELL) * self.w + min(self.w - 1, int(t.x) // CELL) for t, _ in things])
        return np.bincount(cells, np.array([v for _, v in things]), n).reshape(self.h, self.w)

    def _roosts(self, k):
        """Per patch: places kind k can roost or lie up."""
        return {"cover": self._cover_per_cell, "water": self._swim_per_cell, "shore": self._shoreline_per_cell,
                "sea": self._deep_per_cell, "pool": self._pool_per_cell}.get(k.roost, self._trees_per_cell)

    def _home(self, i):
        """Patches kind i could live in: its biomes, with somewhere to roost (trees; bushes for
        ground animals; open water for ducks), and for waders, shallows close by. (Worked out
        once a day.)"""
        cache = self.__dict__.setdefault("_homes", {})
        if i not in cache:
            cache[i] = self._work_out_home(i)
        return cache[i]

    def _habitat_cells(self, k):
        """Patches of the biomes (or the sea) it lives in."""
        out = np.isin(self._biome_cell, [BIOME_NAMES.index(b) for b in k.habitat if b in BIOME_NAMES])
        if "Sea" in k.habitat:
            out |= self._sea_per_cell > 0
        return out

    def _work_out_home(self, i):
        k = self.kinds[i]
        if k.moves in SEA_MOVES:
            return self._habitat_cells(k) & self._sea_home(k)
        home = self._habitat_cells(k) & (self._roosts(k) > 0)
        if k.feeds == "wade":
            home &= _box((self._wade_per_cell > 0).astype(np.float32), 1) > 0
        if k.feeds == "swim" and k.roost != "water":
            home &= _box((self._swim_per_cell > 0).astype(np.float32), 1) > 0
        return home

    def perches_near(self, x, y, reach=1, trees_only=False, conifer=False, food=None):
        """Plant slots of perches in the patches around (x, y) (reach patches each way)."""
        st = self.world.store
        cx, cy = int(x) // CELL, int(y) // CELL
        out = []
        for yy in range(max(0, cy - reach), min(self.h, cy + reach + 1)):
            a = yy * self.w + max(0, cx - reach)
            b = yy * self.w + min(self.w - 1, cx + reach)
            out.extend(self._perch_slots[self._perch_start[a]:self._perch_start[b + 1]].tolist())
        if not out:
            return out
        out = np.array(out)
        keep = st.alive[out]
        spi = st.sp[out]
        if trees_only:
            keep &= self._tree_of[spi]
        if conifer:
            keep &= self._conifer_of[spi]
        if food is not None:
            keep &= self._food_of[spi] == food
        return out[keep].tolist()

    # --- starting out ---

    def _spawn(self):
        """A few of each kind where they'd live: their biomes, with trees to roost in."""
        w = self.world
        biome = self._biome_cell
        area = w.width * w.height
        for i in sorted(range(len(self.kinds)), key=lambda i: self.hunter[i]):   # (hunters last: prey first)
            k = self.kinds[i]
            cells = np.flatnonzero(self._home(i))
            if not len(cells):
                continue
            want = int(k.density / 100 * len(cells) * CELL * CELL)
            want = min(want, int(area / 60), int(self.capacity(i) * ROOM))
            pick = self.rng.choice(cells, want)
            for c in pick:
                cy, cx = divmod(int(c), self.w)
                x = (cx + self.rng.random()) * CELL
                y = (cy + self.rng.random()) * CELL
                age = self.rng.uniform(0, k.lifespan[1] * config.DAYS_PER_YEAR * 0.6)
                self.add(i, x, y, age, self.rng.uniform(0.5, 0.8), B.wild(1, self.rng)[0])

    def capacity(self, i):
        """About how many of kind i the land could feed right now (all of the food it likes,
        if nothing else ate it)."""
        habitat = self._home(i)
        meals = (self.make * self.diet[i][:, None, None]).sum(0)
        out = float(meals[habitat].sum()) / NEED
        if self.hunter[i]:                         # and what the prey living there can spare
            out += float(self._prey_map(i)[habitat].sum()) * PREY_YIELD / (NEED * 0.5)
        return out

    def _prey_map(self, i):
        """Per patch: the prey hunter i goes for living there, in meals (by size and liking)."""
        live = self.living()
        prey = live[self.prey[i, self.kind[live]] > 0]
        prey = prey[(self.sizes[self.kind[prey]] <= self.kinds[i].size) | (self.age[prey] < GROWN)]
        if not len(prey):
            return np.zeros((self.h, self.w), np.float32)
        cx = np.clip(self.x[prey].astype(np.int64) // CELL, 0, self.w - 1)
        cy = np.clip(self.y[prey].astype(np.int64) // CELL, 0, self.h - 1)
        worth = self.prey[i, self.kind[prey]] * (self.sizes[self.kind[prey]] / 6) ** 2
        return np.bincount(cy * self.w + cx, worth, self.h * self.w).reshape(self.h, self.w).astype(np.float32)

    def territories(self, i):
        """About how many nesting pairs of kind i its habitat has room for."""
        return float(self._home(i).sum()) * CELL * CELL / self.kinds[i].territory ** 2

    def _arrivals(self):
        """Newcomers flying in where there's room (see the module notes)."""
        for i, k in enumerate(self.kinds):
            room = min(self.capacity(i) * ROOM, self.territories(i) * 3) - self.count(k.key)
            if room <= 0:
                continue
            n = int(room * ARRIVE + self.rng.random())
            if not n:
                continue
            score = (self.food * self.diet[i][:, None, None]).sum(0)
            if self.hunter[i]:
                score = score + _box(self._prey_map(i), int(self.hunt_reach[i]))
            score = np.maximum(score * self._home(i), 0).ravel()
            if score.sum() <= 0:
                continue
            for c in self.rng.choice(len(score), n, p=score / score.sum()):
                cy, cx = divmod(int(c), self.w)
                x, y = (cx + self.rng.random()) * CELL, (cy + self.rng.random()) * CELL
                first = self.add(i, x, y, GROWN * self.rng.uniform(0.3, 1.5), 0.6, B.wild(1, self.rng)[0])
                if k.territory >= PAIR_TERRITORY:           # wide-ranging kinds settle in as a pair
                    mate = self.add(i, x + self.rng.normal(0, 2), y + self.rng.normal(0, 2),
                                    GROWN * self.rng.uniform(1.0, 1.5), 0.6, B.wild(1, self.rng)[0])
                    self.sex[mate] = 1 - self.sex[first]
                    self.hx[mate], self.hy[mate] = self.hx[first], self.hy[first]

    def _settle(self, s):
        """Put an animal on a perch near its home (how the daily schedule leaves them)."""
        k = self.kinds[self.kind[s]]
        self._home_in_sight(s)
        if k.moves in SEA_MOVES:
            self._settle_sea(s, k)
            return
        if k.roost == "shore":                     # a gull: standing on the shore near home
            spot = self.water_spot(self.hx[s], self.hy[s], 8, self._shoreline)
            self.x[s], self.y[s] = spot if spot else (self.hx[s], self.hy[s])
            self.mode[s], self.perch[s], self.alt[s], self.ox[s], self.pose[s] = GROUND, -1, 0.0, 0.0, SIT
            return
        if k.moves == "run":                       # on the ground, beside a bush or a tree
            cover = self.perches_near(self.hx[s], self.hy[s], 1)
            st, t = self.world.store, self.world.terrain
            self.x[s], self.y[s] = self.hx[s], self.hy[s]
            for p in self.rng.permutation(cover)[:6] if cover else ():
                x = st.x[p] + self.rng.uniform(-0.3, st.size[p] + 0.3)
                y = st.y[p] + st.size[p] + self.rng.uniform(0.05, 0.5)
                ix, iy = min(t.width - 1, int(x)), min(t.height - 1, int(y))
                if not t.is_water[iy, ix] and not t.hidden[iy, ix]:   # (dry ground beside it, not in the creek)
                    self.x[s], self.y[s] = x, y
                    break
            ix = min(t.width - 1, int(self.x[s])); iy = min(t.height - 1, int(self.y[s]))
            if t.is_water[iy, ix] or t.hidden[iy, ix]:
                self._aim_ground(s, self.x[s], self.y[s])
                self.x[s], self.y[s] = self.tx[s], self.ty[s]
            self.mode[s], self.perch[s], self.alt[s], self.ox[s], self.pose[s] = GROUND, -1, 0.0, 0.0, SIT
            return
        if k.roost == "water":                     # out on the water near home
            spot = self.water_spot(self.hx[s], self.hy[s], 8, self._swim)
            self.x[s], self.y[s] = spot if spot else (self.hx[s], self.hy[s])
            self.mode[s], self.perch[s], self.alt[s], self.ox[s], self.pose[s] = GROUND, -1, 0.0, 0.0, SIT
            return
        trees = self.perches_near(self.hx[s], self.hy[s], 1, trees_only=True, conifer=k.roost == "conifer") \
            or self.perches_near(self.hx[s], self.hy[s], 1, trees_only=True)
        if not trees:
            self.mode[s], self.perch[s], self.alt[s], self.ox[s] = GROUND, -1, 0.0, 0.0
            return
        p = int(trees[int(self.rng.integers(len(trees)))])
        self._perch_on(s, p)
        self.x[s], self.y[s], self.alt[s], self.ox[s] = self.tx[s], self.ty[s], self.talt[s], self.tox[s]
        self.mode[s], self.pose[s] = PERCH, SIT

    def _home_in_sight(self, s):
        """A home behind a rock wall (out of sight: terrain.hidden) moves out to the nearest
        ground you can see: nobody lives in no man's land."""
        t = self.world.terrain
        hid = t.hidden
        H, W = hid.shape
        hx, hy = min(W - 1, max(0, int(self.hx[s]))), min(H - 1, max(0, int(self.hy[s])))
        if not hid[hy, hx]:
            return
        y0, x0 = max(0, hy - 80), max(0, hx - 80)                   # (rare: just look nearby)
        land = np.argwhere(~hid[y0:hy + 81, x0:hx + 81] & ~t.wall[y0:hy + 81, x0:hx + 81]
                           & ~t.is_water[y0:hy + 81, x0:hx + 81]) + (y0, x0)
        if not len(land):
            return
        i = int(np.argmin((land[:, 0] - hy) ** 2 + (land[:, 1] - hx) ** 2))
        self.hx[s], self.hy[s] = land[i, 1] + self.rng.random(), land[i, 0] + self.rng.random()
        self.x[s], self.y[s] = self.hx[s], self.hy[s]

    def water_spot(self, x, y, reach, mask):
        """A tile of `mask` (open water, or shallows and shore) within reach tiles of (x, y):
        (x, y) in tiles, or None."""
        H, W = mask.shape
        for _ in range(24):
            tx = int(x + self.rng.uniform(-reach, reach))
            ty = int(y + self.rng.uniform(-reach, reach))
            if 0 <= tx < W and 0 <= ty < H and mask[ty, tx]:
                return tx + self.rng.uniform(0.2, 0.8), ty + self.rng.uniform(0.2, 0.8)
        return None

    def _aim_water(self, s, spot):
        self.tx[s], self.ty[s] = spot
        self.talt[s], self.tox[s] = 0.0, 0.0
        self.perch[s] = -1

    def _perch_trunk(self, s, x, y):
        """A woodpecker: onto the trunk of a tree, or a snag, in the patch around (x, y)."""
        cx, cy = int(x) // CELL, int(y) // CELL
        snags = [t for t in self.world.snags if int(t.x) // CELL == cx and int(t.y) // CELL == cy]
        if snags and self.rng.random() < 0.7:
            t = snags[int(self.rng.integers(len(snags)))]
            self.tx[s], self.ty[s] = t.x + 0.5, t.y + 0.5
            self.tox[s] = self.rng.choice([-1.0, 1.0])
            self.talt[s] = self.rng.uniform(4, 6 + 10 * t.height)
            self.perch[s] = SNAG_PERCH - int(t.id)
            return True
        trees = self.perches_near(x, y, 0, trees_only=True)
        if not trees:
            return False
        self._perch_on(s, int(trees[int(self.rng.integers(len(trees)))]))
        self.tox[s] = self.rng.choice([-1.0, 1.0])
        self.talt[s] = self.rng.uniform(3, max(4.0, min(12.0, float(self.talt[s]) * 0.7)))
        return True

    def _perch_on(self, s, p):
        """Aim at plant slot p: target = a spot in its crown."""
        st = self.world.store
        plant = st.objs[p]
        size = int(st.size[p])
        self.tx[s] = st.x[p] + size / 2
        self.ty[s] = st.y[p] + size / 2
        seed = (int(self.id[s]) * 7919 + p) % 1000 / 1000
        if self.perch_spot is not None and plant is not None:
            dx, alt = self.perch_spot(plant, seed)
        else:
            dx, alt = (seed - 0.5) * 8, 6.0 + 14.0 * self._tree_of[st.sp[p]]
        self.tox[s], self.talt[s] = dx, alt
        self.perch[s] = int(st.objs[p].id) if plant is not None else -1

    # --- once a day: the whole population ---

    def day_steps(self):
        """A day for every animal not acting live (a generator, for the world's chores)."""
        w = self.world
        self._scan()
        yield
        year = int(w.time // config.DAYS_PER_YEAR)
        phase = w.climate.phase(w.time)
        live = self.living()
        self.age[live] += 1
        far = live[~self.realized[live]]
        self._browsed = np.zeros((self.h, self.w), np.float32)
        self._fear_map()
        if len(far):
            shares = B.think(self.brain[far], self._senses(far, daily=True))
            self._feed_daily(far, shares)
            self._hunt_daily(far, shares)
            self.energy[far] = np.clip(self.energy[far] - (COST + COLD_COST * self._cold(far)) * self.cost[self.kind[far]]
                                       + REST_SAVE * shares[:, B.REST] - FLEE_COST * shares[:, B.FLEE], 0, 1)
        self._browse_saplings()
        self._leave_signs(live, phase)
        if w.day % HISTORY_EVERY == 0:
            self.history.append((float(w.time), np.bincount(self.kind[live], minlength=len(self.kinds)).tolist()))
            del self.history[:-HISTORY_KEPT]
        yield
        self._seasons(live, phase, year)
        yield
        # Deaths: starved, old, or just unlucky.
        live = self.living()
        risk = np.where(self.age[live] < config.DAYS_PER_YEAR, DIE_YOUNG, DIE_EACH_DAY)
        dead = live[(self.energy[live] <= 0) | (self.age[live] > self.life[live])
                    | (self.rng.random(len(live)) < risk)]
        self.alive[dead] = False
        self.died_today = len(dead)
        self._arrivals()
        # The young move out to find a place of their own, and the hungry move to better ground.
        live = self.living()
        far = live[~self.realized[live]]
        move = far[((self.age[far] >= 25) & (self.age[far] < 26))
                   | ((self.got[far] < 0.5) & (self.rng.random(len(far)) < 0.15))]
        for s in move:
            self._move_home(int(s), 4 if self.age[s] < 30 else 2)
            self._settle(int(s))
        # (the others stay on the perch the daily schedule last left them on, unless it's gone,
        # or they were in the air when you sped time up)
        snag_ids = np.array([SNAG_PERCH - t.id for t in w.snags], np.int64)
        gone = far[((self.perch[far] >= 0) & ~np.isin(self.perch[far], self._perch_ids))
                   | ((self.perch[far] <= SNAG_PERCH) & ~np.isin(self.perch[far], snag_ids)) | (self.mode[far] == FLY)]
        for s in gone:
            self._settle(int(s))
        hid, H, W = w.terrain.hidden, w.height, w.width      # (and nobody stays out of sight behind a wall)
        far = self.living()
        far = far[~self.realized[far]]
        out = far[hid[np.clip(self.y[far].astype(np.int64), 0, H - 1), np.clip(self.x[far].astype(np.int64), 0, W - 1)]
                  | hid[np.clip(self.hy[far].astype(np.int64), 0, H - 1), np.clip(self.hx[far].astype(np.int64), 0, W - 1)]]
        for s in out:
            self._settle(int(s))

    # --- signs (sim/signs.py) ---

    def _leave_signs(self, live, phase):
        """Old signs weather away; every animal has a small chance a day of leaving a new one
        near where it is: tracks (mammals, on snow or mud), droppings, molted feathers, owl
        pellets under the roost, and a red squirrel's midden by home."""
        today = self.world.time
        old = [t for t, sg in self.signs.items() if today - sg.day > sg.lasts]
        for t in old:
            del self.signs[t]
        if not len(live):
            return
        molt = 3.0 if SG.MOLT[0] <= phase < SG.MOLT[1] else 1.0
        kinds = self.kind[live]
        mammal = np.array([k.group == "mammal" for k in self.kinds])[kinds]
        owl = np.array([k.shape == "owl" for k in self.kinds])[kinds]
        sea = np.array([k.moves in SEA_MOVES for k in self.kinds])[kinds]   # (nothing left at sea)
        p_tracks = np.where(mammal & ~sea, SG.TRACKS_A_DAY, 0.0)
        p_scat = np.where(mammal & ~sea, SG.SCAT_A_DAY, 0.0)
        p_other = np.where(owl, SG.PELLETS_A_DAY, np.where(mammal | sea, 0.0, SG.FEATHERS_A_DAY * molt))
        r = self.rng.random(len(live))
        for i in np.flatnonzero(r < p_tracks + p_scat + p_other):
            s = int(live[i])
            k = self.kinds[self.kind[s]]
            x, y = float(self.x[s]), float(self.y[s])
            if r[i] < p_tracks[i]:
                self.leave_sign(x, y, "tracks", k.key)
            elif r[i] < p_tracks[i] + p_scat[i]:
                self.leave_sign(x, y, "scat", k.key, prey=self._a_prey(k))
            elif owl[i]:
                self.leave_sign(x, y, "pellet", k.key, prey=self._a_prey(k), spread=1)
            else:
                self.leave_sign(x, y, "feathers", k.key)
        # Bitten twigs (browsers), wood chips (woodpeckers), a chewed cone (squirrels away from home).
        browser = np.array([k.diet.get("browse", 0) >= 0.5 and k.shape in SG.BROWSE_WORDS for k in self.kinds], bool)
        chipper = np.array([k.feeds == "trunk" for k in self.kinds], bool)
        coner = np.array([k.shape == "squirrel" and "cones" in k.diet for k in self.kinds], bool)
        p = np.where(browser[kinds], SG.BROWSE_A_DAY, np.where(chipper[kinds], SG.CHIPS_A_DAY,
                                                               np.where(coner[kinds], SG.CONES_A_DAY, 0.0)))
        for i in np.flatnonzero(self.rng.random(len(live)) < p):
            s = int(live[i])
            k = self.kinds[self.kind[s]]
            what = "browse" if browser[kinds[i]] else "chips" if chipper[kinds[i]] else "cone"
            self.leave_sign(float(self.x[s]), float(self.y[s]), what, k.key, spread=1)
        # Nests and dens, at home while there are eggs or young in them.
        for n in self.nests:
            s = n[1]
            if not self.alive[s] or self.id[s] != n[2]:
                continue
            k = self.kinds[self.kind[s]]
            if k.shape not in SG.NEST_WORDS:
                continue
            t = (int(self.hx[s]), int(self.hy[s]))
            here = self.signs.get(t)
            if here is not None and here.type == "nest" and here.who == k.key:
                here.day = today
            else:
                self.leave_sign(t[0] + 0.5, t[1] + 0.5, "nest", k.key, spread=1)
        midden = np.array([k.cache_spread < 3 and "cones" in k.caches for k in self.kinds], bool)
        for s in live[midden[kinds]]:
            t = (int(self.hx[s]), int(self.hy[s]))
            here = self.signs.get(t)
            if here is not None and here.type == "midden":
                here.day = today
            else:
                self.leave_sign(t[0] + 0.5, t[1] + 0.5, "midden", self.kinds[self.kind[s]].key, spread=0)
        if len(self.signs) > SG.MAX_SIGNS:
            for t, _ in sorted(self.signs.items(), key=lambda kv: kv[1].day)[:len(self.signs) - SG.MAX_SIGNS]:
                del self.signs[t]

    def _a_prey(self, k):
        """What a hunter's droppings or pellet are full of: one of its prey that lives here."""
        if not k.prey:
            return None
        keys = [p for p in k.prey if self.count(p)]
        if not keys:
            return None
        w = np.array([k.prey[p] for p in keys], np.float64)
        return keys[int(self.rng.choice(len(keys), p=w / w.sum()))]

    def print_ground(self, tx, ty):
        """Does the ground here take a footprint? "snow", "mud" or ""."""
        w = self.world
        c = w.climate
        tx, ty = min(max(tx, 0), w.width - 1), min(max(ty, 0), w.height - 1)
        if w.terrain.temperature[ty, tx] + w._temp_offset + c.snow_bias(w.time) < 0.5:
            return "snow"
        if w.moisture[ty, tx] > 0.75:
            return "mud"
        return ""

    def leave_sign(self, x, y, type_, who, prey=None, spread=SG.SPREAD):
        """Put a sign down on a free tile near (x, y). Returns it, or None if there was no room
        (or, for tracks, the ground there doesn't take a print)."""
        w = self.world
        t = w.terrain
        k = KINDS.get(who)
        for _ in range(4):
            tx = int(x) + (int(self.rng.integers(-spread, spread + 1)) if spread else 0)
            ty = int(y) + (int(self.rng.integers(-spread, spread + 1)) if spread else 0)
            if not (0 <= tx < w.width and 0 <= ty < w.height) or t.is_water[ty, tx] or t.wall[ty, tx] or t.hidden[ty, tx] or w.things[ty][tx] is not None:
                continue
            here = self.signs.get((tx, ty))
            if here is not None and (here.type in SG.KEEP or type_ == "tracks") and type_ not in SG.KEEP:
                continue
            ground = ""
            if type_ == "tracks":
                ground = self.print_ground(tx, ty)
                if not ground:
                    return None
            color = (120, 110, 100)
            if type_ == "feathers" and k is not None:
                color = k.colors.get("wing", k.colors["back"])
            elif type_ == "remains" and prey in KINDS:
                color = KINDS[prey].colors["back"]
            sign = SG.Sign(tx, ty, type_, who, float(w.time), self._next_sign, prey, ground, tuple(color),
                           k.shape if k is not None else "")
            self._next_sign += 1
            self.signs[(tx, ty)] = sign
            return sign
        return None

    def sign_at(self, tx, ty):
        return self.signs.get((tx, ty))

    def _fear_map(self):
        """Per kind and patch: how many hunters of it range over there (weighted by how much
        they go for it)."""
        if not self.hunter.any():
            self._fear = self._prey_food = None
            return
        live = self.living()
        nk = len(self.kinds)
        fear = np.zeros((nk, self.h, self.w), np.float32)
        self._prey_food = np.zeros((nk, self.h, self.w), np.float32)
        for j in np.flatnonzero(self.hunter):
            self._prey_food[j] = _box(self._prey_map(j), 2) * 4
        for j in np.flatnonzero(self.hunter):
            sel = live[self.kind[live] == j]
            if not len(sel):
                continue
            cx = np.clip(self.hx[sel].astype(np.int64) // CELL, 0, self.w - 1)
            cy = np.clip(self.hy[sel].astype(np.int64) // CELL, 0, self.h - 1)
            there = _box(np.bincount(cy * self.w + cx, minlength=self.h * self.w).reshape(self.h, self.w).astype(np.float32), int(self.hunt_reach[j]))
            there /= max(1.0, (self.hunt_reach[j] / HUNT_REACH) ** 2) ** 0.5     # (a far-ranging hunter is spread thin)
            for i in np.flatnonzero(self.prey[j] > 0):
                fear[i] += self.prey[j, i] * there
        self._fear = fear

    def _hunt_daily(self, far, shares):
        """Hunters away from you catch prey away from you, more where prey is plentiful and out
        in the open: prey feeding in cover, or keeping watch, is harder to catch (see the module
        notes)."""
        if not self.hunter.any():
            return
        kinds = self.kind[far]
        hunters = np.flatnonzero(self.hunter[kinds])
        preyish = np.flatnonzero(self.prey.sum(0)[kinds] > 0)
        self.caught_today = {}
        if not len(hunters) or not len(preyish):
            return
        cand = far[preyish]
        sh = shares[preyish]
        ccx = np.clip(self.x[cand].astype(np.int64) // CELL, 0, self.w - 1)
        ccy = np.clip(self.y[cand].astype(np.int64) // CELL, 0, self.h - 1)
        cover = np.minimum(1.0, self._cover_per_cell[ccy, ccx] / 4)
        young = self.age[cand] < GROWN
        open_ = (0.3 + sh[:, B.FORAGE] + 0.5 * sh[:, B.FLOCK]) * (1 - 0.7 * cover) * (1 - 0.6 * sh[:, B.FLEE])
        vul = open_ * np.where(young, 2.0, 1.0)
        size_ok = self.sizes[self.kind[cand]]
        alive = np.ones(len(cand), bool)
        for j in self.rng.permutation(hunters):
            s = int(far[j])
            k = self.kinds[self.kind[s]]
            if self.energy[s] > 0.85 and self.stash[s] >= k.stash:
                continue
            pcx, pcy = int(self.hx[s]) // CELL, int(self.hy[s]) // CELL
            r = int(self.hunt_reach[self.kind[s]])
            near = (np.abs(ccx - pcx) <= r) & (np.abs(ccy - pcy) <= r) & alive
            w = self.prey[self.kind[s], self.kind[cand]] * near * vul * ((size_ok <= k.size) | young)
            total = float(w.sum())
            if total <= 0:
                continue
            tries = HUNT_TRIES * float(shares[j, B.FORAGE] + WAIT_HUNT * shares[j, B.REST])
            tries = int(tries) + (self.rng.random() < tries % 1)
            got = 0.0
            for _ in range(tries):
                if self.rng.random() >= HUNT_SUCCESS * total / (total + HUNT_HALF):
                    continue
                c = int(self.rng.choice(len(cand), p=w / total))
                q = int(cand[c])
                self.alive[q] = False
                alive[c] = False
                total -= float(w[c])
                w[c] = 0.0
                meals = meal_of(self.kinds[self.kind[q]], float(self.age[q]))
                eat = min(meals, (1 - self.energy[s]) / MEAL)
                self.energy[s] += eat * MEAL
                self.stash[s] = min(k.stash, self.stash[s] + meals - eat)    # the rest cached for later
                key = self.kinds[self.kind[q]].key
                self.caught_today[key] = self.caught_today.get(key, 0) + 1
                if self.rng.random() < SG.REMAINS_DAILY:
                    self.leave_sign(float(self.x[q]), float(self.y[q]), "remains", k.key, prey=key, spread=1)
                got += meals
                self.got[s] = max(float(self.got[s]), min(1.0, got * 2))
                if self.energy[s] > 0.85 and self.stash[s] >= k.stash or total <= 0:
                    break

    def _cold(self, slots):
        w = self.world
        tx = np.clip(self.x[slots].astype(np.int64), 0, w.width - 1)
        ty = np.clip(self.y[slots].astype(np.int64), 0, w.height - 1)
        t = w.terrain.temperature[ty, tx] + w._temp_offset
        return np.clip((6 - t) / 14, 0, 1).astype(np.float32)

    def _senses(self, slots, daily=False, player=None):
        """The brain's inputs for these animals, scaled 0..1."""
        cx = np.clip(self.x[slots].astype(np.int64) // CELL, 0, self.w - 1)
        cy = np.clip(self.y[slots].astype(np.int64) // CELL, 0, self.h - 1)
        food = (self.food[:, cy, cx].T * self.diet[self.kind[slots]]).sum(1)
        pf = getattr(self, "_prey_food", None)
        if pf is not None:                                   # hunters: prey about counts as food
            food = food + pf[self.kind[slots], cy, cx]
        x = np.zeros((len(slots), B.NI), np.float32)
        x[:, 0] = 1 - self.energy[slots]
        x[:, 2] = 0.0 if daily else self._off_hours(self.kind[slots])
        if daily and getattr(self, "_fear", None) is not None:     # hunters about: the danger of the day
            x[:, 1] = np.minimum(1.0, self._fear[self.kind[slots], cy, cx] / FEAR_SCALE)
        x[:, 3] = self._cold(slots)
        x[:, 4] = food / (food + 2.0)
        cover = np.where(self._ground_kind[self.kind[slots]], self._cover_per_cell[cy, cx], self._trees_per_cell[cy, cx])
        x[:, 5] = np.minimum(1.0, cover / 4)
        cells = cy * self.w + cx
        same = np.bincount(cells * len(self.kinds) + self.kind[slots], minlength=self.h * self.w * len(self.kinds))
        x[:, 6] = np.minimum(1.0, (same[cells * len(self.kinds) + self.kind[slots]] - 1) / 3)
        return x

    def _sing_rate(self, k):
        """How often a perched animal sings (or calls, or drums) right now: most of all at dawn."""
        if k.group == "mammal":
            return 0.04
        w = self.world
        rise = 0.5 - w.climate.day_length(w.time) / 2
        return SING_RATE * (DAWN_CHORUS if 0 <= (w.time % 1) - rise < 2 / 24 else 1.0)

    def _dark(self):
        w = self.world
        tod = w.time % 1.0
        length = w.climate.day_length(w.time)
        return float(tod < 0.5 - length / 2 or tod > 0.5 + length / 2)

    def _midday(self):
        """The quiet middle of the day, when the dusk feeders lie up (1), else 0."""
        tod = self.world.time % 1.0
        return float(0.4 < tod < 0.66)

    @property
    def _mixers(self):
        return np.array([k.mixes for k in self.kinds])

    @property
    def _ground_kind(self):
        return np.array([k.roost == "cover" for k in self.kinds])

    def _off_hours(self, kinds):
        """Per animal: 1 in the hours it lies low (night for most; midday for dusk feeders; the
        day for owls)."""
        active = np.array([ACTIVE.index(k.active) for k in self.kinds])[kinds]
        return np.choose(active, [self._dark(), self._midday(), 1.0 - self._dark(), self._tide_in()]).astype(np.float32)

    def _tide_in(self):
        """1 while the tide is in (the shore animals that come out at low tide are hidden)."""
        return float(self.world.shore.tide(self.world.time) > 0.55)

    def off_hours(self, s):
        k = self.kinds[self.kind[s]]
        if k.active == "tide":
            return self._tide_in() > 0.5
        if k.active == "night":
            return self._dark() < 0.5
        return self._midday() > 0.5 if k.active == "dusk" else self._dark() > 0.5

    def _feed_daily(self, slots, shares):
        """Each animal forages its share of the day over its home range (RANGE patches each way
        around home); others of its kind there share the food."""
        want = shares[:, B.FORAGE] * NEED
        cx = np.clip(self.hx[slots].astype(np.int64) // CELL, 0, self.w - 1)
        cy = np.clip(self.hy[slots].astype(np.int64) // CELL, 0, self.h - 1)
        cells = cy * self.w + cx
        n = self.h * self.w
        kinds = self.kind[slots]
        got = np.zeros(len(slots), np.float32)
        for i in range(len(self.kinds)):
            sel = kinds == i
            if not sel.any() or not self.diet[i].any():
                continue
            diet = self.diet[i][:, None, None]
            usable = _box((self.food * diet).sum(0), RANGE)             # food it can use, over its range
            need = _box(np.bincount(cells[sel], want[sel], n).reshape(self.h, self.w), RANGE)
            F = usable[cy[sel], cx[sel]]
            D = need[cy[sel], cx[sel]]
            g = np.minimum(want[sel] * np.minimum(1.0, F / np.maximum(D, 1e-6)), F)
            got[sel] = g
            # Take it off the land: each bird eats the same share of every patch in its range.
            frac = np.bincount(cells[sel], g / np.maximum(F, 1e-6), n).reshape(self.h, self.w)
            taken = np.minimum(1.0, _box(frac, RANGE))
            self.food *= 1 - taken[None] * diet
            if self.diet[i][BROWSE] > 0:
                self._browsed = np.minimum(1.0, self._browsed + taken * self.diet[i][BROWSE])
            # Berry seeds ride along, to come out somewhere near home.
            berries = g * (usable[cy[sel], cx[sel]] > 0) * self.diet[i][BERRIES]
            share = _box(self.food[BERRIES] * self.diet[i][BERRIES], RANGE)[cy[sel], cx[sel]] / np.maximum(F, 1e-6)
            for j in np.flatnonzero(self.rng.random(int(sel.sum())) < SEED_CHANCE * berries * share):
                s_ = int(slots[sel][j])
                ox, oy = self.rng.integers(-RANGE, RANGE + 1, 2)
                cell = int(min(self.h - 1, max(0, cy[sel][j] + oy)) * self.w + min(self.w - 1, max(0, cx[sel][j] + ox)))
                self._drop_seed(s_, cell)
        # Jays dig up their buried seeds when there's little else.
        dig = np.minimum(self.stash[slots], np.maximum(0, want - got))
        self.stash[slots] -= dig
        got = got + dig
        self.energy[slots] += got * MEAL
        self.got[slots] = np.where(want > 0, got / np.maximum(want, 1e-6), 1.0)

    def _browse_saplings(self):
        """Young trees in hard-browsed patches die now and then: many deer, less new forest."""
        slots, cells = self._young_trees
        if not len(slots) or not self._browsed.any():
            return
        w = self.world
        risk = self._browsed.ravel()[cells] * BROWSE_KILL
        risk *= np.where(self._conifer_of[w.store.sp[slots]], CONIFER_BROWSE, 1.0)
        for p in slots[self.rng.random(len(slots)) < risk].tolist():
            if w.store.alive[p]:
                w.remove_plant(w.store.objs[p])
        self.browsed_today = int((risk > 0).sum())

    def _drop_seed(self, s, cell):
        """A berry seed eaten in patch `cell` comes out where the bird is (or perches)."""
        parents = _members(self._berry, cell)
        if not parents:
            return
        p = parents[int(self.rng.integers(len(parents)))]
        w = self.world
        if not w.store.alive[p]:
            return
        tx = int(np.clip(self.x[s] + self.rng.normal(0, 1.5), 0, w.width - 1))
        ty = int(np.clip(self.y[s] + self.rng.normal(0, 1.5), 0, w.height - 1))
        w._sprout(np.array([w.store.sp[p]]), np.array([tx]), np.array([ty]), parents=np.array([p]))

    def _seasons(self, live, phase, year):
        w = self.world
        # Autumn: jays bury acorns and seeds about the place; red squirrels pile cones by home.
        if CACHE[0] <= phase < CACHE[1]:
            for s in live:
                k = self.kinds[self.kind[s]]
                if not k.caches or self.energy[s] < 0.4 or self.stash[s] >= k.stash:
                    continue
                stores = [FOODS.index(f) for f in k.caches]
                cx, cy = int(self.x[s]) // CELL, int(self.y[s]) // CELL
                for _ in range(CACHE_EACH_DAY):
                    nx, ny = cx + int(self.rng.integers(-1, 2)), cy + int(self.rng.integers(-1, 2))
                    if not (0 <= nx < self.w and 0 <= ny < self.h):
                        continue
                    f = max(stores, key=lambda f: self.food[f, ny, nx])
                    if self.food[f, ny, nx] < 1:
                        continue
                    self.food[f, ny, nx] -= 1
                    self.stash[s] += 1
                    if f not in (NUTS, CONES):
                        continue                   # (stored mushrooms don't come up again)
                    parents = _members(self._nut, ny * self.w + nx)
                    parents = [p for p in parents if w.store.alive[p] and self._food_of[w.store.sp[p]] == f]
                    if parents and len(self.caches) < MAX_CACHES:
                        p = parents[int(self.rng.integers(len(parents)))]
                        home = k.cache_spread < 3          # one pile, by home (a midden)
                        ax, ay = (self.hx[s], self.hy[s]) if home else (self.x[s], self.y[s])
                        bx = int(np.clip(ax + self.rng.normal(0, k.cache_spread), 0, w.width - 1))
                        by = int(np.clip(ay + self.rng.normal(0, k.cache_spread), 0, w.height - 1))
                        self.caches.append([bx, by, int(w.store.sp[p]), p, int(self.kind[s])])
        # Spring: the forgotten seeds come up.
        if self.caches and BREED[0] <= phase < BREED[0] + 1 / config.DAYS_PER_YEAR:
            keep = [c for c in self.caches
                    if self.rng.random() < (self.kinds[c[4]].forgets if len(c) > 4 else FORGET)]
            for bx, by, spi, p, *_ in keep:
                par = np.array([p]) if w.store.alive[p] else None
                w._sprout(np.array([spi]), np.array([bx]), np.array([by]), parents=par)
            self.planted_last = len(keep)
            self.caches = []
        # Nesting: well-fed adults lay eggs in spring; the young fledge a few weeks later.
        if BREED[0] <= phase < BREED[1]:
            # Territories: only so many pairs nest in a home range; the rest wait (floaters).
            cells = (np.clip(self.hy[live].astype(np.int64) // CELL, 0, self.h - 1) * self.w
                     + np.clip(self.hx[live].astype(np.int64) // CELL, 0, self.w - 1))
            nesting, reach, males = {}, {}, {}
            grown = self.age[live] >= GROWN
            for i, k in enumerate(self.kinds):
                sel = (self.kind[live] == i) & (self.bred[live] == year)
                reach[i] = max(0, round(k.territory / CELL) - 1)
                nesting[i] = _box(np.bincount(cells[sel], minlength=self.h * self.w).reshape(self.h, self.w).astype(np.float32), reach[i])
                sel = (self.kind[live] == i) & grown & (self.sex[live] == MALE)
                males[i] = _box(np.bincount(cells[sel], minlength=self.h * self.w).reshape(self.h, self.w).astype(np.float32), reach[i] + 1)
            busy = {n[1] for n in self.nests}
            for j, s in enumerate(live):
                if self.sex[s] != FEMALE or self.age[s] < GROWN or self.energy[s] < 0.55 or int(s) in busy:
                    continue
                if males[int(self.kind[s])].flat[int(cells[j])] < 1:
                    continue                       # no male of her kind about
                k = self.kinds[self.kind[s]]
                if self.bred[s] == year:
                    if self.broods[s] >= k.litters:
                        continue                   # (another litter this year: rabbits)
                else:
                    cy, cx = divmod(int(cells[j]), self.w)
                    held = nesting[int(self.kind[s])]
                    if held[cy, cx] >= 1:
                        continue                   # another pair's territory: wait for a gap
                    r = reach[int(self.kind[s])]
                    held[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] += 1
                    self.broods[s] = 0
                self.bred[s] = year
                self.broods[s] += 1
                self.energy[s] -= 0.2
                young = int(self.rng.integers(max(1, k.clutch - 1), k.clutch + 2))
                self.nests.append([w.day + k.nest_days, int(s), int(self.id[s]), young])
        due = [n for n in self.nests if n[0] <= w.day]
        self.nests = [n for n in self.nests if n[0] > w.day]
        for _, s, pid, young in due:
            if not self.alive[s] or self.id[s] != pid:
                continue                       # the parent died: the nest failed
            for _ in range(young):
                self.add(int(self.kind[s]), float(self.hx[s]), float(self.hy[s]), 0.0, 0.6,
                         B.mutate(self.brain[s][None], self.rng)[0])

    def _move_home(self, s, reach):
        """Find a better patch nearby: food it likes, and trees to roost in."""
        k = int(self.kind[s])
        cx, cy = int(self.hx[s]) // CELL, int(self.hy[s]) // CELL
        best, score = None, -1.0
        habitat = self._habitat_cells(self.kinds[k])
        for _ in range(8):
            nx = cx + int(self.rng.integers(-reach, reach + 1))
            ny = cy + int(self.rng.integers(-reach, reach + 1))
            roost = self._roosts(self.kinds[k])
            if not (0 <= nx < self.w and 0 <= ny < self.h) or roost[ny, nx] == 0:
                continue
            v = float((self.food[:, ny, nx] * self.diet[k]).sum()) * (1.0 if habitat[ny, nx] else 0.3)
            if v > score:
                best, score = (nx, ny), v
        if best is not None:
            self.hx[s] = (best[0] + self.rng.random()) * CELL
            self.hy[s] = (best[1] + self.rng.random()) * CELL

    # --- live: near you, moment to moment ---

    def _sitting_calm(self, player):
        """How wary they are of you sitting in your camp chair: much less than of someone
        standing, and less again at a spot where you've often sat quietly (sim/camp.py)."""
        camp = getattr(self.world, "camp", None)
        calm = camp.calm_at(player.x, player.y) if camp is not None and hasattr(camp, "calm_at") else 0.0
        return 0.3 * (1 - 0.5 * calm)

    def live(self, dt, player):
        """Move the animals near you on by dt real seconds (only at the live speed)."""
        w = self.world
        if not hasattr(self, "_food_of"):
            self._scan()                                    # (just loaded: the lookups aren't saved fresh)
        self.clock += dt
        now = self.clock
        gdt = dt * config.SPEEDS[0]                         # game days that passed
        live = self.living()
        near = (np.abs(self.x[live] - player.x) < LIVE_RANGE) & (np.abs(self.y[live] - player.y) < LIVE_RANGE)
        self.realized[live] = near
        act = live[near]
        self.alarms = [a for a in self.alarms if a[2] > now]
        if not len(act):
            return
        senses = self._senses(act, player=player)
        moving = abs(player.vx) + abs(player.vy) > 1
        dx, dy = self.x[act] - player.x, self.y[act] - player.y
        d = np.hypot(dx, dy)
        flight = np.array([k.flight for k in self.kinds], np.float32)[self.kind[act]] * (1.0 if moving else self._sitting_calm(player) if getattr(player, "sitting", False) else 0.55)   # (sitting quietly in a camp chair: they come close)
        danger = np.clip(1 - (d - flight) / flight, 0, 1)
        senses[:, 1] = danger
        self._threat = {}                                  # prey slot -> where the hunter after it is
        hunters = act[self.hunter[self.kind[act]] & ((self.act[act] == B.FORAGE) | (self.hunt[act] >= 0))]
        if len(hunters):
            D = np.hypot(self.x[act][:, None] - self.x[hunters][None], self.y[act][:, None] - self.y[hunters][None])
            wary = np.array([k.flight for k in self.kinds], np.float32)[self.kind[act]][:, None] * 1.6
            pd = np.clip(1 - (D - wary) / wary, 0, 1) * (self.prey[self.kind[hunters]][:, self.kind[act]].T > 0)
            worst, by = pd.max(1), pd.argmax(1)
            for j in np.flatnonzero(worst > senses[:, 1]):
                self._threat[int(act[j])] = (float(self.x[hunters[by[j]]]), float(self.y[hunters[by[j]]]))
            senses[:, 1] = np.maximum(senses[:, 1], worst)
        for a in self.alarms:
            ax, ay, _, reach, _ = a
            heard = np.clip(1 - np.hypot(self.x[act] - ax, self.y[act] - ay) / reach, 0, 1)
            listens = np.array([k.listens for k in self.kinds], np.float32)[self.kind[act]]
            senses[:, 7] = np.maximum(senses[:, 7], heard * listens)
        off = senses[:, 2] > 0.5                           # its hours for lying low (night, or midday)
        self.energy[act] = np.clip(self.energy[act] - gdt * (COST + COLD_COST * senses[:, 3]) * self.cost[self.kind[act]], 0, 1)
        self.timer[act] -= dt
        # Rethink now if the timer's up, or if something scary just turned up (a reflex).
        urgent = ((senses[:, 1] > 0.6) | (senses[:, 7] > 0.5)) & (self.act[act] != B.FLEE)
        think = act[(self.timer[act] <= 0) | urgent]
        if len(think):
            idx = np.searchsorted(act, think)
            shares = B.think(self.brain[think], senses[idx])
            for j, s in enumerate(think):
                order = np.argsort(-shares[j])
                choice = int(order[0] if self.rng.random() < 0.85 or shares[j][order[1]] < 0.15 else order[1])
                if off[idx[j]]:
                    choice = B.REST if choice != B.FLEE else choice
                elif int(s) in self.observe:                 # you're watching it: note what it chose
                    self._note_choice(int(s), senses[idx[j]], choice, now)
                self._start(int(s), choice, player, senses[idx[j]], now)
        for s in act:
            self._move(int(s), dt, gdt, now)
        self._live_tracks(act)

    def _note_choice(self, s, senses, choice, now):
        """A choice made by an animal you're watching, and what it sensed (sim/fieldwork.py: the lab
        fits a brain to these). At most one every OBSERVE_GAP seconds: a scared animal rethinks
        every moment, and those are all the same choice."""
        log = self.observed.setdefault(s, [])
        if log and now - log[-1][2] < OBSERVE_GAP:
            return
        log.append((np.array(senses, np.float32), int(choice), now))

    def _live_tracks(self, act):
        """Mammals walking near you on snow or mud leave a line of prints as they go."""
        last = self.__dict__.setdefault("_track_tile", {})
        mammal = self._mammal_of[self.kind[act]] & ~np.array([k.moves in SEA_MOVES for k in self.kinds])[self.kind[act]]
        for s in act[mammal & (self.alt[act] < 0.5)].tolist():
            t = (int(self.x[s]), int(self.y[s]))
            if last.get(s) == t:
                continue
            last[s] = t
            here = self.signs.get(t)
            if (here is None or here.type != "tracks") and self.rng.random() < SG.LIVE_TRACKS:
                self.leave_sign(t[0] + 0.5, t[1] + 0.5, "tracks", self.kinds[self.kind[s]].key, spread=0)
        if len(last) > 400:
            last.clear()

    def _start(self, s, choice, player, senses, now):
        """Begin an activity: pick where to go."""
        k = self.kinds[self.kind[s]]
        prev = int(self.act[s])
        self.act[s] = choice
        self.timer[s] = self.rng.uniform(1.5, 4.0) if k.moves == "fly" else self.rng.uniform(4.0, 10.0)
        if self.hunter[self.kind[s]]:
            if choice == B.FORAGE and not self.off_hours(s) and self._chase(s, k, now):
                return
            self.hunt[s] = -1
        if k.moves == "run":
            self._start_on_foot(s, k, choice, prev, player, senses, now)
            return
        if k.moves in SEA_MOVES:
            self._start_sea(s, k, choice, player, senses, now)
            return
        x, y = float(self.x[s]), float(self.y[s])
        w = self.world
        if choice == B.FLEE and k.moves == "climb":
            self._dash(s, k, x, y, senses, now)
            return
        if choice == B.FLEE:
            hx_, hy_ = self._threat_xy(s, player)
            fx, fy = x - hx_, y - hy_
            if senses[7] > senses[1]:                      # running from an alarm call, not you
                a = min(self.alarms, key=lambda a: (a[0] - x) ** 2 + (a[1] - y) ** 2, default=None)
                if a is not None:
                    fx, fy = x - a[0] + self.rng.normal(0, 1), y - a[1] + self.rng.normal(0, 1)
            n = math.hypot(fx, fy) or 1.0
            far = self.rng.uniform(7, 12) * (1.6 if k.feeds in ("swim", "wade") else 1.0)
            gx, gy = x + fx / n * far, y + fy / n * far
            trees = self.perches_near(gx, gy, 1, trees_only=True)
            spot = None
            if k.feeds == "swim" or (k.feeds == "wade" and (not trees or self.rng.random() < 0.5)):
                spot = self.water_spot(gx, gy, 6, self._feed_water(k))
            if spot:
                self._aim_water(s, spot)
            elif trees:
                self._perch_on(s, int(trees[int(self.rng.integers(len(trees)))]))
            else:
                self._aim_ground(s, gx, gy)
            self.timer[s] = self.rng.uniform(4, 7)
            if now - self.alarm_at[s] > 3:
                self.alarm_at[s] = now
                if k.alarm > 0 and senses[1] > 0.5:
                    self.alarms.append([x, y, now + ALARM_TIME, ALARM_REACH * k.alarm, int(self.kind[s])])
                    w.events.emit("bird_alarm", x, y, k.key)
                else:
                    w.events.emit("bird_flush", x, y, k.key)
            self._go(s)
            return
        if (choice == B.REST or self.off_hours(s)) and k.roost == "water":
            if self.mode[s] == GROUND and self._swim[int(y), int(x)] and self.rng.random() < 0.85:
                return                                     # already out on the water
            spot = self.water_spot(x, y, 5, self._swim)
            if spot:
                self._aim_water(s, spot)
                self._go(s)
            return
        if (choice == B.REST or self.off_hours(s)) and k.roost == "shore":   # a gull: stands on the shore
            if self.mode[s] == GROUND and self._shoreline[int(y), int(x)] and self.rng.random() < 0.85:
                return
            spot = self.water_spot(x, y, 5, self._shoreline)
            if spot:
                self._aim_water(s, spot)
                self._go(s)
            return
        if choice == B.REST or self.off_hours(s):
            if self.mode[s] == PERCH and prev in (B.REST, B.FORAGE) and self.rng.random() < 0.8:
                return                                     # already sitting somewhere fine
            trees = self.perches_near(x, y, 1, trees_only=True, conifer=k.roost == "conifer") \
                or self.perches_near(x, y, 1, trees_only=True)
            if trees:
                self._perch_on(s, int(trees[int(self.rng.integers(len(trees)))]))
                self._go(s)
            return
        if choice == B.FLOCK and k.flock == "never":
            choice = B.FORAGE
            self.act[s] = B.FORAGE
        if choice == B.FLOCK:
            same = self.living()
            kin = self.kind[same] == self.kind[s]
            if k.mixes:                                    # chickadees lead mixed flocks of small birds
                kin |= self._mixers[self.kind[same]]
            same = same[kin & self.realized[same] & (same != s)]
            if len(same):
                dd = np.hypot(self.x[same] - x, self.y[same] - y)
                close = same[dd < 12]
                if len(close):
                    gx = float(self.x[close].mean()) + self.rng.normal(0, 1.5)
                    gy = float(self.y[close].mean()) + self.rng.normal(0, 1.5)
                    self._forage_at(s, k, gx, gy)
                    return
            choice = B.FORAGE
            self.act[s] = B.FORAGE
        # Forage: somewhere near with food it likes.
        gx, gy = self._food_spot(s, x, y)
        self._forage_at(s, k, gx, gy)

    def _threat_xy(self, s, player):
        """Where the danger is: the hunter after it, if that's what it saw, else you."""
        return getattr(self, "_threat", {}).get(s, (player.x, player.y))

    def _chase(self, s, k, now):
        """A hunter near you goes after prey it can see: a fox or cougar stalks, then rushes;
        a hawk or owl swoops. False if there's nothing to go after."""
        x, y = float(self.x[s]), float(self.y[s])
        if now - self.meal_at[s] < EAT_TIME[1] * 2 and self.energy[s] > 0.7:
            return False                               # (just eaten)
        q = int(self.hunt[s])
        if not (q >= 0 and self.alive[q] and self.realized[q]
                and math.hypot(self.x[q] - x, self.y[q] - y) < CHASE_REACH * 1.5):
            live = self.living()
            c = live[self.realized[live] & (self.prey[self.kind[s], self.kind[live]] > 0)]
            c = c[(self.sizes[self.kind[c]] <= k.size) | (self.age[c] < GROWN)]
            if k.moves != "fly":                           # (up a tree is safe from a fox)
                c = c[self.alt[c] < 3]
            if not len(c):
                return False
            d = np.hypot(self.x[c] - x, self.y[c] - y)
            c, d = c[d < CHASE_REACH], d[d < CHASE_REACH]
            if not len(c):
                return False
            q = int(c[np.argmin(d / self.prey[self.kind[s], self.kind[c]])])
        self.hunt[s] = q
        gx, gy = float(self.x[q]), float(self.y[q])
        if self.mode[q] == FLY:                            # lead it a little
            gx += (float(self.tx[q]) - gx) * 0.3
            gy += (float(self.ty[q]) - gy) * 0.3
        dist = math.hypot(gx - x, gy - y)
        if k.moves == "fly":
            self._aim_ground(s, gx, gy)
            self.talt[s], self.tox[s] = float(self.alt[q]), float(self.ox[q])
            self.timer[s] = dist / (k.fly_speed * 1.4) + 0.3
        else:
            self._ground_target(s, gx, gy)
            self.timer[s] = 0.6 if dist < 5 else 1.2
        self._go(s)
        return True

    def _rush_ends(self, s):
        """The end of a rush or swoop: a catch, or (more often) a miss."""
        q = int(self.hunt[s])
        self.hunt[s] = -1
        k = self.kinds[self.kind[s]]
        if q < 0 or not self.alive[q] or math.hypot(self.x[q] - self.x[s], self.y[q] - self.y[s]) > CATCH_REACH:
            self.timer[s] = min(self.timer[s], 0.4)
            return
        if k.moves != "fly" and self.alt[q] >= 3:
            self.timer[s] = min(self.timer[s], 0.4)        # it made it up a tree
            return
        cx = min(self.w - 1, max(0, int(self.x[q]) // CELL))
        cy = min(self.h - 1, max(0, int(self.y[q]) // CELL))
        chance = CATCH * (1 - 0.6 * min(1.0, self._cover_per_cell[cy, cx] / 4))
        if self.act[q] == B.FLEE:
            chance *= 0.7                                  # it saw it coming
        if self.rng.random() >= chance:
            self.timer[s] = min(self.timer[s], 0.4)
            return
        self.alive[q] = False
        meals = meal_of(self.kinds[self.kind[q]], float(self.age[q]))
        eat = min(meals, (1 - self.energy[s]) / MEAL)
        self.energy[s] = min(1.0, self.energy[s] + eat * MEAL)
        self.stash[s] = min(k.stash, self.stash[s] + meals - eat)
        self.meal_at[s] = self.clock
        self.act[s] = B.REST
        self.timer[s] = self.rng.uniform(*EAT_TIME)
        self.mode[s], self.alt[s], self.pose[s] = GROUND, 0.0, SIT
        self.world.events.emit("catch", float(self.x[s]), float(self.y[s]), k.key)
        self.leave_sign(float(self.x[q]), float(self.y[q]), "remains", k.key, prey=self.kinds[self.kind[q]].key, spread=0)

    def _food_spot(self, s, x, y):
        k = int(self.kind[s])
        cx, cy = int(x) // CELL, int(y) // CELL
        best, score = (x, y), -1.0
        for _ in range(6):
            nx = min(self.w - 1, max(0, cx + int(self.rng.integers(-1, 2))))
            ny = min(self.h - 1, max(0, cy + int(self.rng.integers(-1, 2))))
            v = float((self.food[:, ny, nx] * self.diet[k]).sum()) + self.rng.random() * 0.3
            if v > score:
                best, score = ((nx + self.rng.random()) * CELL, (ny + self.rng.random()) * CELL), v
        return best

    def _forage_at(self, s, k, gx, gy):
        if k.feeds == "hunt" and k.moves == "fly":        # nothing in sight: watch from a high perch
            trees = self.perches_near(gx, gy, 1, trees_only=True)
            if trees:
                self._perch_on(s, int(trees[int(self.rng.integers(len(trees)))]))
                self._go(s)
            return
        if k.feeds in ("swim", "wade"):
            spot = self.water_spot(gx, gy, 4, self._feed_water(k)) \
                or self.water_spot(self.x[s], self.y[s], 6, self._feed_water(k))
            if spot:
                self._aim_water(s, spot)
                if math.hypot(self.tx[s] - self.x[s], self.ty[s] - self.y[s]) > 2.5 or self.mode[s] == PERCH:
                    self._go(s)
                return
        if k.feeds == "trunk" and self.rng.random() < 0.8 and self._perch_trunk(s, gx, gy):
            self._go(s)
            return
        if k.feeds in ("tree", "bush") and self.rng.random() < 0.7:
            food = {"bush": BERRIES}.get(k.feeds)
            spots = (self.perches_near(gx, gy, 0, food=BERRIES) if k.feeds == "bush"
                     else self.perches_near(gx, gy, 0, trees_only=True))
            if spots:
                self._perch_on(s, int(spots[int(self.rng.integers(len(spots)))]))
                self._go(s)
                return
        self._aim_ground(s, gx, gy)
        if math.hypot(self.tx[s] - self.x[s], self.ty[s] - self.y[s]) > 2.5 or self.mode[s] == PERCH:
            self._go(s)

    def _start_on_foot(self, s, k, choice, prev, player, senses, now):
        """Rabbits and deer: they never leave the ground."""
        x, y = float(self.x[s]), float(self.y[s])
        w = self.world
        if choice == B.FLEE:
            tx, ty = self._threat_xy(s, player)
            if senses[7] > senses[1]:                      # an alarm call, not you
                a = min(self.alarms, key=lambda a: (a[0] - x) ** 2 + (a[1] - y) ** 2, default=None)
                if a is not None:
                    tx, ty = a[0], a[1]
            fx, fy = x - tx, y - ty
            n = math.hypot(fx, fy) or 1.0
            fx, fy = fx / n, fy / n
            if (k.shape == "rabbit" and prev != B.FLEE and self.mode[s] == GROUND and senses[1] < 0.75
                    and senses[7] < 0.5 and self.rng.random() < 0.7):
                self.timer[s] = self.rng.uniform(0.8, 1.6)  # freeze first: it hopes you haven't seen it
                self.pose[s] = SIT
                return
            self.timer[s] = self.rng.uniform(5, 9)
            if k.shape == "rabbit":                        # for the nearest bush not toward you
                cover = self.perches_near(x, y, 1)
                st = w.store
                best = None
                for p in cover:
                    cx_, cy_ = st.x[p] + st.size[p] / 2, st.y[p] + st.size[p] / 2
                    dx, dy = cx_ - x, cy_ - y
                    d = math.hypot(dx, dy)
                    if d < 0.5 or (dx * fx + dy * fy) / max(d, 1e-6) < -0.3 or d > 10:
                        continue
                    if best is None or d < best[0]:
                        best = (d, cx_, cy_ + st.size[p] / 2)
                gx, gy = (best[1], best[2]) if best else (x + fx * 8, y + fy * 8)
            else:                                          # a deer: well away, then it stops to look back
                far = self.rng.uniform(14, 22)
                gx, gy = x + fx * far + self.rng.normal(0, 2), y + fy * far + self.rng.normal(0, 2)
            self._ground_target(s, gx, gy)
            if now - self.alarm_at[s] > 3:
                self.alarm_at[s] = now
                if k.alarm > 0 and senses[1] > 0.4:
                    self.alarms.append([x, y, now + ALARM_TIME, ALARM_REACH * k.alarm, int(self.kind[s])])
                    w.events.emit("mammal_alarm", x, y, k.key)
                else:
                    w.events.emit("mammal_flee", x, y, k.key)
            self._go(s)
            return
        if choice == B.REST or self.off_hours(s):
            if self.mode[s] == GROUND and prev == B.REST and self.rng.random() < 0.85:
                self.pose[s] = SIT
                return                                     # already lying up
            cover = self.perches_near(x, y, 1)
            if cover:
                st = w.store
                p = int(cover[int(self.rng.integers(len(cover)))])
                self._ground_target(s, st.x[p] + self.rng.uniform(0, st.size[p]), st.y[p] + st.size[p] + 0.2)
                self._go(s)
            return
        if choice == B.FLOCK and k.flock != "never":
            same = self.living()
            same = same[(self.kind[same] == self.kind[s]) & self.realized[same] & (same != s)]
            if k.antlers and not (RUT[0] <= w.climate.phase(w.time) < RUT[1]) and self.age[s] >= GROWN:
                same = same[(self.sex[same] == self.sex[s]) | (self.age[same] < GROWN)]   # bucks apart from does
            close = same[np.hypot(self.x[same] - x, self.y[same] - y) < 16] if len(same) else same
            if len(close):
                self._ground_target(s, float(self.x[close].mean()) + self.rng.normal(0, 2),
                                    float(self.y[close].mean()) + self.rng.normal(0, 2))
                self._go(s)
                return
        self.act[s] = B.FORAGE
        gx, gy = self._food_spot(s, x, y)
        if math.hypot(gx - x, gy - y) > 1.5:
            self._ground_target(s, gx, gy)
            self._go(s)

    def _ground_target(self, s, gx, gy):
        """Aim at dry ground near (gx, gy) that it can walk to in a straight line (no water in
        the way): try a few spots, each closer to where it is."""
        x, y = float(self.x[s]), float(self.y[s])
        for i in range(6):
            f = 1 - i / 6
            self._aim_ground(s, x + (gx - x) * f, y + (gy - y) * f)
            if self._clear(x, y, float(self.tx[s]), float(self.ty[s])):
                return
        self.tx[s], self.ty[s] = x, y                       # nowhere to go: stay put

    def _clear(self, x0, y0, x1, y1):
        w = self.world
        n = int(math.hypot(x1 - x0, y1 - y0) * 2) + 1
        for i in range(n + 1):
            t = i / n
            ix, iy = int(x0 + (x1 - x0) * t), int(y0 + (y1 - y0) * t)
            if not (0 <= ix < w.width and 0 <= iy < w.height) or w.terrain.is_water[iy, ix] or w.terrain.wall[iy, ix] or w.terrain.hidden[iy, ix]:
                return False
        return True

    def _on_foot_moves(self, s, k, dt):
        """A rabbit or deer on its way: a walk, or a run (with a bound in it) when fleeing."""
        fleeing = self.act[s] == B.FLEE
        speed = k.run_speed if fleeing else max(k.hop_speed, k.run_speed * 0.25)
        q = int(self.hunt[s])
        if q >= 0:                                         # stalking, then the rush
            close = math.hypot(self.x[q] - self.x[s], self.y[q] - self.y[s]) < 5
            speed = k.run_speed * (1.0 if close else 0.35)
            fleeing = close
        self.prog[s] = min(1.0, self.prog[s] + dt * speed / self.dist[s])
        u = float(self.prog[s])
        self.x[s] = self.sx[s] + (self.tx[s] - self.sx[s]) * u
        self.y[s] = self.sy[s] + (self.ty[s] - self.sy[s]) * u
        travelled = u * float(self.dist[s])
        if fleeing:
            spring = k.bounds if k.bounds > 0 else (1.2 if k.shape == "rabbit" else 0.6)
            self.alt[s] = spring * abs(math.sin(travelled * math.pi / 1.4))
        else:
            self.alt[s] = 0.8 * abs(math.sin(travelled * math.pi / 0.6)) if k.shape == "rabbit" else 0.0
        self.pose[s] = RUN
        if u >= 1:
            self.mode[s], self.alt[s] = GROUND, 0.0
            if self.hunt[s] >= 0:
                self._rush_ends(s)
                return
            self.pose[s] = GRAZE if self.act[s] == B.FORAGE else SIT

    def _on_foot_life(self, s, k, dt, gdt):
        """On the ground, not going anywhere: grazing with the odd step (or hop), or lying up."""
        if self.act[s] in (B.FORAGE, B.FLOCK):
            self._eat(s, k, gdt)
            self.pose[s] = GRAZE
            self.hop[s] -= dt
            if self.hop[s] <= 0:                           # a step or two on, or a look up
                if self.rng.random() < 0.35:
                    self.pose[s] = SIT
                else:
                    a = self.rng.uniform(0, 2 * math.pi)
                    step = self.rng.uniform(0.15, 0.4) * k.hop_speed
                    nx, ny = self.x[s] + math.cos(a) * step, self.y[s] + math.sin(a) * step
                    w = self.world
                    ix, iy = int(nx), int(ny)
                    if 0 <= ix < w.width and 0 <= iy < w.height and not w.terrain.is_water[iy, ix] and not w.terrain.hidden[iy, ix]:
                        if (nx - self.x[s]) - (ny - self.y[s]) != 0:
                            self.facing[s] = 1 if (nx - self.x[s]) - (ny - self.y[s]) > 0 else -1
                        self.x[s], self.y[s] = nx, ny
                self.hop[s] = self.rng.uniform(0.8, 2.5)
        else:
            self.pose[s] = SIT
        self.alt[s] = 0.0

    def _dash(self, s, k, x, y, senses, now):
        """A climber in a fright: up the nearest tree (even toward you), or if it's up one
        already, it stays put and scolds."""
        w = self.world
        self.timer[s] = self.rng.uniform(4, 7)
        if self.mode[s] != PERCH:
            trees = self.perches_near(x, y, 1, trees_only=True)
            if trees:
                st = w.store
                near = min(trees, key=lambda p: (st.x[p] - x) ** 2 + (st.y[p] - y) ** 2)
                self._perch_on(s, int(near))
                self._go(s)
            else:                                          # no tree: just run off
                self._aim_ground(s, x + self.rng.normal(0, 6), y + self.rng.normal(0, 6))
                self._go(s)
        if now - self.alarm_at[s] > 3:
            self.alarm_at[s] = now
            if k.alarm > 0 and senses[1] > 0.4:
                self.alarms.append([x, y, now + ALARM_TIME, ALARM_REACH * k.alarm, int(self.kind[s])])
                w.events.emit("mammal_alarm", x, y, k.key)
            elif self.mode[s] == FLY:
                w.events.emit("mammal_flee", x, y, k.key)

    def _aim_ground(self, s, gx, gy):
        w = self.world
        tx = int(np.clip(gx, 0, w.width - 1))
        ty = int(np.clip(gy, 0, w.height - 1))
        hid = w.terrain.hidden
        if w.terrain.is_water[ty, tx] or hid[ty, tx]:      # look for dry ground close by (that you can see)
            for r in range(1, 5 if not hid[ty, tx] else 60):
                ring = [(tx + i, ty + j) for i in range(-r, r + 1) for j in (-r, r)] +                        [(tx + i, ty + j) for i in (-r, r) for j in range(-r + 1, r)]
                dry = [(a, b) for a, b in ring if 0 <= a < w.width and 0 <= b < w.height
                       and not w.terrain.is_water[b, a] and not hid[b, a]]
                if dry:
                    tx, ty = dry[int(self.rng.integers(len(dry)))]
                    break
            else:
                tx, ty = int(self.x[s]), int(self.y[s])
        self.tx[s], self.ty[s] = tx + self.rng.random(), ty + self.rng.random()
        self.talt[s], self.tox[s] = 0.0, 0.0
        self.perch[s] = -1

    def _go(self, s):
        """Set off for the target (tx, ty, talt): a flier flies there in an arc; a climber climbs
        down (if it's up a tree), runs across and climbs up (if the target is up one)."""
        self.mode[s] = FLY
        self.sx[s], self.sy[s], self.salt[s], self.sox[s] = self.x[s], self.y[s], self.alt[s], self.ox[s]
        self.dist[s] = max(0.5, math.hypot(self.tx[s] - self.x[s], self.ty[s] - self.y[s]))
        self.prog[s] = 0.0
        self.facing[s] = 1 if (self.tx[s] - self.x[s]) - (self.ty[s] - self.y[s]) >= 0 else -1

    def _climber_moves(self, s, k, dt):
        """A climber on its way: down the trunk, a bounding run across the ground, up the next.
        (prog counts seconds here.)"""
        self.prog[s] += dt * (1.4 if self.act[s] == B.FLEE else 1.0)
        t = float(self.prog[s])
        if self.salt[s] > 4 and self.talt[s] > 4 and self.dist[s] < CANOPY:   # along the branches, leaping
            span = float(self.dist[s]) / (k.run_speed * 0.6)                  # the gaps between crowns
            u = min(1.0, t / span)
            self.x[s] = self.sx[s] + (self.tx[s] - self.sx[s]) * u
            self.y[s] = self.sy[s] + (self.ty[s] - self.sy[s]) * u
            self.ox[s] = self.sox[s] + (self.tox[s] - self.sox[s]) * u
            self.alt[s] = self.salt[s] + (self.talt[s] - self.salt[s]) * u + 2.5 * math.sin(math.pi * u)
            self.pose[s] = RUN
            if u >= 1:
                self.mode[s], self.pose[s] = PERCH, SIT
            return
        down = float(self.salt[s]) / CLIMB_SPEED
        run = float(self.dist[s]) / k.run_speed
        up = float(self.talt[s]) / CLIMB_SPEED
        if t < down:                                       # climbing down, onto the trunk
            u = 1 - t / down
            self.x[s], self.y[s] = self.sx[s], self.sy[s]
            self.alt[s], self.ox[s], self.pose[s] = self.salt[s] * u, self.sox[s] * u, CLIMB
        elif t < down + run:                               # bounding across the ground
            u = (t - down) / run
            self.x[s] = self.sx[s] + (self.tx[s] - self.sx[s]) * u
            self.y[s] = self.sy[s] + (self.ty[s] - self.sy[s]) * u
            self.alt[s] = 1.2 * abs(math.sin((t - down) * k.run_speed * 2.2))
            self.ox[s], self.pose[s] = 0.0, RUN
        elif t < down + run + up:                          # and up the trunk
            u = (t - down - run) / up
            self.x[s], self.y[s] = self.tx[s], self.ty[s]
            self.alt[s], self.ox[s], self.pose[s] = self.talt[s] * u, self.tox[s] * u, CLIMB
        else:
            self.mode[s] = PERCH if self.perch[s] >= 0 else GROUND
            self.x[s], self.y[s] = self.tx[s], self.ty[s]
            self.alt[s], self.ox[s], self.pose[s] = self.talt[s], self.tox[s], SIT

    def _move(self, s, dt, gdt, now):
        k = self.kinds[self.kind[s]]
        mode = self.mode[s]
        if k.moves in SEA_MOVES:
            self._move_sea(s, k, dt, gdt)
            return
        if k.shape == "sandpiper" and (mode != GROUND or not self._wade_or_swim(k, s)):
            self.pose[s] = SIT                             # (only runs on the wet sand)
        if k.shape in ("gull", "sandpiper") and mode == GROUND and not self._dark() and self.rng.random() < dt * 0.025:
            self.world.events.emit("bird_song", float(self.x[s]), float(self.y[s]), k.key)   # the laughing call
        if mode == FLY and k.moves == "climb":
            self._climber_moves(s, k, dt)
            return
        if k.moves == "run":
            if mode == FLY:
                self._on_foot_moves(s, k, dt)
            else:
                self._on_foot_life(s, k, dt, gdt)
            return
        if mode == FLY:
            speed = k.fly_speed * (1.4 if self.act[s] == B.FLEE else 1.0)
            self.prog[s] = min(1.0, self.prog[s] + dt * speed / self.dist[s])
            t = float(self.prog[s])
            e = t * t * (3 - 2 * t)
            self.x[s] = self.sx[s] + (self.tx[s] - self.sx[s]) * e
            self.y[s] = self.sy[s] + (self.ty[s] - self.sy[s]) * e
            self.ox[s] = self.sox[s] + (self.tox[s] - self.sox[s]) * e
            lift = min(14.0, 3 + self.dist[s] * 1.2)
            self.alt[s] = self.salt[s] + (self.talt[s] - self.salt[s]) * e + lift * math.sin(math.pi * t)
            if t >= 1:
                self.mode[s] = PERCH if self.perch[s] != -1 else GROUND
                self.alt[s], self.ox[s] = self.talt[s], self.tox[s]
                if self.hunt[s] >= 0:
                    self._rush_ends(s)
            return
        if self.act[s] in (B.FORAGE, B.FLOCK):
            self._eat(s, k, gdt)
        if mode == GROUND and k.feeds in ("swim", "wade") and self._wade_or_swim(k, s):
            self._paddle(s, k, dt)
        elif mode == GROUND:
            self.hop[s] -= dt
            if self.hop[s] <= 0:                           # a hop, then a pause to look
                step = self.rng.uniform(0.2, 0.5) * k.hop_speed
                a = self.rng.uniform(0, 2 * math.pi)
                nx = self.x[s] + math.cos(a) * step
                ny = self.y[s] + math.sin(a) * step
                if math.hypot(nx - self.tx[s], ny - self.ty[s]) < 2.0:
                    w = self.world
                    ix, iy = int(nx), int(ny)
                    if 0 <= ix < w.width and 0 <= iy < w.height and not w.terrain.is_water[iy, ix] and not w.terrain.hidden[iy, ix]:
                        if (nx - self.x[s]) - (ny - self.y[s]) != 0:
                            self.facing[s] = 1 if (nx - self.x[s]) - (ny - self.y[s]) > 0 else -1
                        self.x[s], self.y[s] = nx, ny
                self.hop[s] = self.rng.uniform(0.3, 1.1)
            self.alt[s] = 1.5 * max(0.0, math.sin(math.pi * min(1.0, (0.25 - min(0.25, self.hop[s])) / 0.25)))
            self.alt[s] = 0.0 if self.hop[s] > 0.25 else self.alt[s]
        elif mode == PERCH:
            if k.active == "night" and self._dark() > 0.5 and self.rng.random() < dt * 0.03:
                self.world.events.emit("bird_song", float(self.x[s]), float(self.y[s]), k.key)   # hoo-hoo
            self.hop[s] -= dt
            if self.hop[s] <= 0:                           # shuffle along the branch, look about
                if self.rng.random() < 0.4:
                    self.facing[s] = -self.facing[s]
                self.hop[s] = self.rng.uniform(1.0, 4.0)
            if self.act[s] == B.REST and not self._dark() and self.rng.random() < dt * self._sing_rate(k):
                phase = self.world.climate.phase(self.world.time)
                if k.group == "mammal":
                    if self.rng.random() < 0.4:            # a squirrel's rattle: "this tree is mine"
                        self.world.events.emit("mammal_call", float(self.x[s]), float(self.y[s]), k.key)
                elif k.feeds == "trunk":                   # a woodpecker drums on dead wood: "mine"
                    if phase < 0.35:
                        self.world.events.emit("drum", float(self.x[s]), float(self.y[s]), k.key)
                elif phase < 0.45:                         # spring and summer: singing
                    self.world.events.emit("bird_song", float(self.x[s]), float(self.y[s]), k.key)
        if mode == PERCH and k.feeds == "trunk" and self.act[s] == B.FORAGE and self.rng.random() < dt * 0.25:
            self.world.events.emit("peck", float(self.x[s]), float(self.y[s]), k.key)
        # A berry seed comes out where it sits.
        if self.gut[s] >= 0 and self.world.time >= self.gut_at[s] and mode != FLY:
            p = int(self.gut_parent[s])
            w = self.world
            tx, ty = int(self.x[s]), int(self.y[s])
            if w.store.alive[p] and 0 <= tx < w.width and 0 <= ty < w.height:
                w._sprout(np.array([w.store.sp[p]]), np.array([tx]), np.array([ty]), parents=np.array([p]))
            self.gut[s] = -1

    def _feed_water(self, k):
        """Where a duck swims, a wader wades, and a sanderling runs the wet sand."""
        if k.feeds == "swim":
            return self._swim
        return self._swash_sand if k.shape == "sandpiper" else self._wade

    def _wade_or_swim(self, k, s):
        ix, iy = int(self.x[s]), int(self.y[s])
        m = self._feed_water(k)
        return 0 <= iy < m.shape[0] and 0 <= ix < m.shape[1] and m[iy, ix]

    def _paddle(self, s, k, dt):
        """A duck drifting and paddling about on the water, or a heron standing in the
        shallows: very still, then a slow step or two."""
        self.alt[s] = 0.0
        if k.shape == "sandpiper":
            self._scurry(s, k, dt, feeding=self.act[s] == B.FORAGE)   # (resting: only keeping its feet dry)
            return
        self.hop[s] -= dt
        if self.hop[s] > 0:
            return
        m = self._feed_water(k)
        a = self.rng.uniform(0, 2 * math.pi)
        step = self.rng.uniform(0.2, 0.6) * k.hop_speed
        nx, ny = self.x[s] + math.cos(a) * step, self.y[s] + math.sin(a) * step
        ix, iy = int(nx), int(ny)
        if 0 <= iy < m.shape[0] and 0 <= ix < m.shape[1] and m[iy, ix]:
            if (nx - self.x[s]) - (ny - self.y[s]) != 0:
                self.facing[s] = 1 if (nx - self.x[s]) - (ny - self.y[s]) > 0 else -1
            self.x[s], self.y[s] = nx, ny
        self.hop[s] = self.rng.uniform(0.6, 1.8) if k.feeds == "swim" else self.rng.uniform(2.5, 7.0)
        if k.feeds == "wade" and k.shape == "heron" and self.act[s] == B.FORAGE and self.rng.random() < 0.15:
            self.world.events.emit("strike", float(self.x[s]), float(self.y[s]), k.key)   # a stab at a fish

    def _scurry(self, s, k, dt, feeding=True):
        """A sanderling chasing the waves (the same waves that are drawn: sim/shore.py): it
        keeps just above the water's edge, running down the sand after each wave as it slides
        back, jabbing at the sand there, and dashing back up ahead of the next one as it runs
        up the beach. Now and then a little run along the shore to a new spot. Resting, it
        only steps back from the water."""
        w = self.world
        shore, t = w.shore, w.terrain
        x, y = float(self.x[s]), float(self.y[s])
        sd, wet, water = shore.swash(t, x, y, w.time)
        keep = 0.15 + 0.3 * ((s * 0.618) % 1.0)           # each bird its own distance from the water
        e = 0.15                                           # which way is down the beach
        gx = shore.edge_at(t, x + e, y) - shore.edge_at(t, x - e, y)
        gy = shore.edge_at(t, x, y + e) - shore.edge_at(t, x, y - e)
        g = math.hypot(gx, gy)
        if g < 1e-4:
            self.pose[s] = SIT
            return
        nx, ny = gx / g, gy / g
        if feeding:
            gap = sd - (wet - keep)                        # + too low (the water's coming), - too high
        else:
            gap = max(0.0, sd - (min(wet, water) - 0.5 - keep))
        along = 0.0
        if feeding and self.hop[s] <= 0:                   # off along the shore to a new spot
            along = (self.tx[s] - x) * -ny + (self.ty[s] - y) * nx
            if abs(along) < 0.08:
                along, self.hop[s] = 0.0, self.rng.uniform(0.6, 2.5)
        if abs(gap) < 0.12 and along == 0.0:               # there: stopped, jabbing at the sand
            self.pose[s] = SIT
            if feeding:
                self.hop[s] -= dt
                if self.hop[s] <= 0:
                    side = self.rng.choice((-1.0, 1.0))
                    d = self.rng.uniform(0.3, 1.2)
                    self.tx[s], self.ty[s] = x - ny * side * d, y + nx * side * d
            return
        rush = feeding and sd > wet - 0.05                 # the wave's at its feet
        down = max(-1.0, min(1.0, -gap * 5))               # (+: down the beach)
        side = max(-1.0, min(1.0, along * 5))
        vx, vy = nx * down - ny * side, ny * down + nx * side
        v = math.hypot(vx, vy)
        step = k.hop_speed * (1.3 if rush else 1.0) * min(1.0, v) * dt
        mx, my = x + vx / v * step, y + vy / v * step
        m = self._swash_sand
        ix, iy = int(mx), int(my)
        if not (0 <= iy < m.shape[0] and 0 <= ix < m.shape[1] and m[iy, ix]):
            self.pose[s] = SIT                             # (the end of the sand: rocks, or deep water)
            self.hop[s] = max(self.hop[s], 0.4)
            return
        self.x[s], self.y[s] = mx, my
        if vx - vy != 0:
            self.facing[s] = 1 if vx - vy > 0 else -1
        self.pose[s] = RUN

    def _eat(self, s, k, gdt):
        cx = min(self.w - 1, max(0, int(self.x[s]) // CELL))
        cy = min(self.h - 1, max(0, int(self.y[s]) // CELL))
        kind = int(self.kind[s])
        here = self.food[:, cy, cx] * self.diet[kind]
        if self.mode[s] == GROUND:
            here = here * ON_GROUND                                     # fallen fruit, seeds, bugs, mushrooms
        avail = float(here.sum())
        if avail <= 0:
            return
        meals = min(avail, NEED * gdt * min(1.0, avail / 2))
        mix = here / avail
        self.food[:, cy, cx] = np.maximum(0, self.food[:, cy, cx] - meals * mix)
        self.energy[s] = min(1.0, self.energy[s] + meals * MEAL)
        if mix[BERRIES] > 0.2 and self.gut[s] < 0 and self.rng.random() < 0.3:
            parents = _members(self._berry, cy * self.w + cx)
            if parents:
                self.gut[s] = 0
                self.gut_parent[s] = parents[int(self.rng.integers(len(parents)))]
                self.gut_at[s] = self.world.time + self.rng.uniform(0.02, 0.08)

    # --- for the inspector ---

    def has_antlers(self, s):
        k = self.kinds[self.kind[s]]
        phase = self.world.climate.phase(self.world.time)
        return bool(k.antlers and self.sex[s] == MALE and self.age[s] >= GROWN * 0.9
                    and ANTLERS[0] <= phase < ANTLERS[1])

    def sex_text(self, s):
        """Male or female, if you can tell by looking (else None)."""
        k = self.kinds[self.kind[s]]
        male = self.sex[s] == MALE
        if self.age[s] < GROWN * 0.5:
            return None                            # (young ones all look alike)
        if k.antlers:
            if not male:
                return "Female (no antlers)"
            return "Male" if self.has_antlers(s) else "Male (antlers shed for the winter)"
        if k.female_colors:
            return "Male" if male else "Female"
        return None

    def looks(self, s):
        k = self.kinds[self.kind[s]]
        return k.female_looks if k.female_looks and self.sex[s] == FEMALE else k.looks

    def doing(self, s):
        k = self.kinds[self.kind[s]]
        if k.moves in SEA_MOVES:
            return self._sea_doing(s, k)
        a = int(self.act[s])
        mammal = k.group == "mammal"
        q = int(self.hunt[s])
        if q >= 0 and self.alive[q]:
            if k.moves == "fly":
                return "swooping at something"
            return "chasing something" if math.hypot(self.x[q] - self.x[s], self.y[q] - self.y[s]) < 5 else "stalking, low and slow"
        if a == B.REST and self.clock - self.meal_at[s] < EAT_TIME[1]:
            return "eating its catch"
        if k.active == "night" and a == B.REST and self.off_hours(s):
            return "roosting through the day, eyes half shut"
        if k.moves == "run":
            if self.off_hours(s) and a == B.REST:
                return "lying up for the day" if k.active == "dusk" else "bedded down for the night"
            if a == B.FLEE and self.mode[s] == GROUND:
                return "frozen still, watching you" if k.shape == "rabbit" else "standing still, watching you"
            if self.mode[s] == FLY and a != B.FLEE:
                return "walking"
            return GROUND_WORDS.get((a, k.feeds)) or GROUND_WORDS.get(a, "")
        if self._dark() and a == B.REST:
            if k.roost == "water":
                return "asleep on the water, head tucked under a wing"
            return "curled up in its nest for the night" if mammal else "roosting for the night"
        if k.feeds == "swim" and self.mode[s] == GROUND and a == B.REST:
            return "floating quietly"
        if k.roost == "shore" and self.mode[s] == GROUND and a in (B.REST, B.FLOCK):
            return "standing on the shore with the others" if a == B.FLOCK else "standing on the shore, resting"
        if k.shape == "gull" and a == B.FORAGE and self.mode[s] == GROUND:
            return "walking the tideline, picking at things"
        if k.shape == "sandpiper" and a == B.FORAGE and self.mode[s] == GROUND:
            return "running after the waves, probing the sand" if self.pose[s] == RUN else "jabbing at the wet sand"
        if self.mode[s] == FLY and a != B.FLEE:
            if k.moves == "climb":
                return "climbing" if self.pose[s] == CLIMB else "bounding along"
            return "flying"
        words = MAMMAL_WORDS if mammal else ACTIVITY_WORDS
        return words.get((a, k.feeds)) or words.get(a, "")


def _box(a, r):
    """Sum of a over the (2r+1) x (2r+1) patches around each patch (edges: what's there)."""
    p = np.pad(a, r)
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]).astype(np.float32)


def _group(cells, slots, n):
    """Slots grouped by patch, for looking up the plants in one patch: (sorted slots, starts)."""
    order = np.argsort(cells, kind="stable")
    return slots[order], np.searchsorted(cells[order], np.arange(n + 1))


def _members(group, cell):
    slots, start = group
    return slots[start[cell]:start[cell + 1]].tolist()


def _bump(phase, a, b, c, d):
    """0 before a, rising to 1 at b, 1 until c, falling to 0 at d."""
    if phase < a or phase > d:
        return 0.0
    if phase < b:
        return (phase - a) / (b - a)
    if phase <= c:
        return 1.0
    return (d - phase) / (d - c)


# --- what you can see each kind do (PLAN.md 19b: behaviors to witness) ---

EVENT_CALL = {e: c for c, evs in CALLS.items() for e in evs}


def call_behavior(k, call):
    """The behavior for hearing one of its calls: "heard: a cheery song"."""
    return f"heard: {k.calls[call]}" if k.calls and call in k.calls else None


def event_behavior(k, event):
    """The behavior an event (sim/events.py) shows, for this kind, or None."""
    if event in EVENT_CALL:
        return call_behavior(k, EVENT_CALL[event])
    if event == "strike":
        return "stabbing at a fish"
    if event == "catch":
        return "making a kill"
    return None


def behaviors(k):
    """Everything this kind can be seen (or heard) doing, as Critters.doing() and its calls
    put it: the checklist on its journal page."""
    if k.moves in SEA_MOVES:
        return sea_behaviors(k)
    out = []
    if k.shape == "gull":
        out += ["walking the tideline, picking at things", "standing on the shore, resting",
                "standing on the shore with the others"]
    if k.shape == "sandpiper":
        out += ["running after the waves, probing the sand", "jabbing at the wet sand",
                "standing on the shore, resting", "standing on the shore with the others"]
    if k.feeds == "hunt":
        out += ["swooping at something"] if k.moves == "fly" else ["stalking, low and slow", "chasing something"]
        out += ["making a kill", "eating its catch"]
    if k.active == "night":
        out.append("roosting through the day, eyes half shut")
    if k.moves == "run":
        out.append("lying up for the day" if k.active == "dusk" else "bedded down for the night")
        out.append("frozen still, watching you" if k.shape == "rabbit" else "standing still, watching you")
        out.append("walking")
        words = GROUND_WORDS
    else:
        words = MAMMAL_WORDS if k.group == "mammal" else ACTIVITY_WORDS
        if k.roost == "water":
            out.append("asleep on the water, head tucked under a wing")
        elif k.active != "night" and k.roost != "shore":
            out.append("curled up in its nest for the night" if k.group == "mammal" else "roosting for the night")
        if k.feeds == "swim":
            out.append("floating quietly")
        out += ["climbing", "bounding along"] if k.moves == "climb" else ["flying"]
    for a in (B.FORAGE, B.REST, B.FLEE, B.FLOCK):
        if a == B.FLOCK and k.flock == "never" and not k.mixes:
            continue
        phrase = words.get((a, k.feeds)) or words.get(a)
        if phrase and phrase not in out:
            out.append(phrase)
    if k.feeds == "wade" and k.shape == "heron":
        out.append("stabbing at a fish")
    if k.shape == "sandpiper":
        out = [o for o in out if "watching for fish" not in o]
    for c in (k.calls or {}):
        out.append(call_behavior(k, c))
    return out

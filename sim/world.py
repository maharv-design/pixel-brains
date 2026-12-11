"""The world as pure data, plus the rules that run once per day. Knows nothing about drawing.

1 tick = 1 day. Every day each plant gets one update: it ages, maybe drops seeds, and dies
when its time is up.

Smooth time: instead of updating every plant in the same instant at midnight (which makes
the whole map change in one jerk), time flows continuously and each plant gets its update
at its own moment during the day. Halfway through a day, half the plants have had theirs.
The rules are exactly the same; only *when* each plant's update happens is spread out.

Speed: plants live in numpy arrays (sim/plant.py), and each batch of plant updates is done with
array math in one go: aging, dying of old age, drought and frost, deciding who drops seeds today,
and where those seeds land and whether they can sprout. Only the handful of plants that actually
die or sprout go through ordinary Python code.

Light and shade: once a day the canopy (trees, and a little from bushes) is turned into a shade
map: the darker under and around a tree, the bigger the tree, shifted a little the way shadows
fall. Bare winter trees let most light through. Each species has a shade tolerance: sun-lovers
(grass, aspen and pine seedlings) rarely sprout under a canopy and slowly get shaded out, while
ferns and young oaks cope. Shade also keeps the soil a bit moister. Grown trees stand above it.
That's how forests succeed: aspens and pines pioneer in the open, and shade-tolerant oaks and
ferns take over beneath them.

Weather (sim/weather.py) changes once a day and nudges the rules, the way real weather does:
seeds don't sprout in the cold season, droughts and hard frosts kill some seedlings (and now
and then an older plant), and storms blow down some old trees, opening gaps for new growth.

Disturbances keep the landscape a patchwork instead of one closed forest:
  wildfire (sim/fire.py) - dry thunderstorms start fires that run with drought, wind and slope;
                           grasses and aspen resprout, thick-barked pines and oaks often live,
                           others die and stand as charred snags; burned ground is a seedbed.
  floods (sim/flood.py)  - after wet spells and snowmelt the rivers and lakes rise over low banks
                           for a few days, drowning dry-ground plants and leaving rich silt.
  low water (sim/rivers.py) - snow piles up on the mountains and melts into the rivers; after a
                           thin winter or a drought, small creeks run low and dry up.
  water health (sim/water.py) - storms wash mud off bare and burned ground into the rivers and
                           lakes; warm, still, rich water grows algae in late summer.
"""
import inspect
import math
import random
import time

import numpy as np

import config
from sim.plant import Plant, PlantStore
from sim.species import SPECIES
from sim.terrain import LAKE, LAND, MEADOW, Terrain, fractal_noise
from sim.events import Events
from sim.fire import Fires
from sim.flood import Floods
from sim.rivers import Rivers
from sim.water import WaterHealth
from sim.seedbank import SeedBank
from sim.shore import Shore
from sim.ocean import Ocean
from sim.census import Census
from sim.waters import Waters
from sim.varieties import CHECK_EVERY, Varieties
from sim.critters import Critters
from sim.network import HELP_SAVES, WATER_SAVES, Network, soil_gain
from sim import brain as B
from sim import genes as G
from sim.things import Boulder, Cairn, Lab, Log, Marker, Signpost, Snag
from sim.trails import FAINT, KEPT, LAB_SIZE, ROUGH, VERSION as TRAILS_VERSION, TrailNetwork, find_lab_site
from sim.weather import STORM, Climate

BARE_BED = 0.1           # lake beds poorer than this are bare sand and gravel: open water
SHADE_DAMP = 0.12        # shade keeps the soil this much moister (at full shade)
CHARRED = (54, 44, 40)   # bark of a burned tree
MOREL_DAYS = 130         # morels grow on burned ground until about the spring after the fire (a year is ~120 days)
# Where a plant's shade falls, relative to its tile (dx, dy): weight. Mostly right around it,
# a bit more toward +x, the way shadows fall (the light comes from the -x side).
SHADE_NEAR = {(0, 0): 1.0, (1, 0): 0.75, (-1, 0): 0.35, (0, 1): 0.5, (0, -1): 0.5,
              (1, 1): 0.4, (1, -1): 0.4, (-1, 1): 0.25, (-1, -1): 0.25}
SHADE_FAR = {(2, 0): 0.4, (2, 1): 0.25, (2, -1): 0.25, (-2, 0): 0.1, (0, 2): 0.15, (0, -2): 0.15}


CHORE_BUDGET = 0.004      # seconds per frame for the day's chores (each one runs whole)

SNOW_DEEP_AT = -0.75      # deg C (a tile's temperature now): the snow lies thick enough to bury the low plants
SNOW_BURIES = 0.5         # today's snow cover above which the low plants are buried (drawn hidden)
SAND_BARE = 4             # tiles from the sea: the sand this close is beach (bare, shifting), not dune
SNOWFIELD = 0.55          # share of the year under snow past which the summer is too short for much

class World:
    def __init__(self, width=config.MAP_W, height=config.MAP_H, seed=config.SEED):
        self.width = width
        self.height = height
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.random = random.Random(seed)

        # The landscape: heights, water, moisture, temperature, soil (numpy arrays indexed [y, x]).
        self.terrain = Terrain(width, height, self.rng)
        t = self.terrain
        # The field lab, on flat dry ground near the middle, and the trails that start at its door.
        lx, ly = find_lab_site(t, self.rng)
        t.rocks[max(0, ly - 2):ly + LAB_SIZE + 3, max(0, lx - 2):lx + LAB_SIZE + 2] = False
        self.trails = TrailNetwork(t, self.rng, (lx, ly))
        self._lake_bottoms(seed)
        self.shore = Shore(t, seed)                  # rocky points, tide pools, the tide, what washes up
        t.shore = self.shore                         # (so the inspector can say "Tide pool")
        self.fertility = self.terrain.fertility      # 0 (poor) .. 1 (rich)
        self.moisture = self.terrain.moisture        # 0 (dry) .. 1 (wet)
        # Plain-list copies: faster than numpy for one-tile-at-a-time lookups in the rules.
        self._fert = self.fertility.tolist()
        self._moist = self.moisture.tolist()
        self._water = (self.terrain.is_water | self.terrain.wall).tolist()   # (nothing grows on a rock wall)
        self._level = self.terrain.elevation.tolist()
        self._temp = self.terrain.temperature.tolist()
        self._rock = self.terrain.rocks.tolist()
        self._salt = self.terrain.salt.tolist()
        # Desert: roots spread wide for the little water there is, so plants keep their distance
        # (no seedling right next to another plant) and fewer seeds take at all. Dunes: only
        # no seedlings right beside a shrub or tree (low dune plants grow in drifts).
        self._dry = self.terrain.moisture < 0.12
        self._sparse = self._dry | self.terrain.dunes
        bed = ~self._bare_bed & ~t.sea
        self._shallow = ((t.kind == LAKE) & (t.depth == 1) & bed).tolist()   # where reeds can stand
        self._pond = ((t.kind == LAKE) & (t.depth == 2) & bed).tolist()      # ...and lilies, a level deeper

        self.grid = [[None] * width for _ in range(height)]   # grid[y][x] -> Plant or None
        self.plants = {}                                      # id -> Plant
        self.counts = {key: 0 for key in SPECIES}             # living plants per species
        self.store = PlantStore()                             # the plants' numbers, as arrays
        self._species_tables()
        self.network = Network(self)          # fungi linking tree roots underground (sim/network.py)
        # Per tile, for checking many seeds at once: the tallest plant allowed by the trail there,
        # what kind of water it is (0 land, 1 shallow lake: reeds, 2 a level deeper:
        # lilies only, 3 river or deep: nothing),
        # how tall the plant on it is (0 = empty), and whether a thing (boulder, log...) is on it.
        self._trail_limits()
        shallow = (t.kind == LAKE) & (t.depth == 1) & bed
        pond = (t.kind == LAKE) & (t.depth == 2) & bed
        # (nothing grows in the sea: these are freshwater plants)
        self._water_kind = np.where(t.wall | t.sea, 3, np.where(~t.is_water, 0, np.where(shallow, 1, np.where(pond, 2, 3)))).astype(np.int8)
        self._water_kind[self.shore.rock] = 3        # (bare rock on the points: nothing grows)
        self._shore_rock = self.shore.rock.tolist()
        self._occ = np.zeros((height, width), np.int8)
        self._plant_mask = np.zeros((height, width), bool)       # tiles a plant stands on
        self.shade = np.zeros((height, width), np.float32)      # 0 full sun .. 1 deep shade
        self.updated = []            # slots updated since the renderer last looked (arrays)
        self.updated_count = 0

        # Things that aren't plants (boulders, the lab, logs, cairns, signposts, markers), on a grid:
        # things[y][x] -> Thing or None. A big thing (the lab) is on every tile it covers.
        self.changed_things = []
        self._thing_mask = np.zeros((height, width), bool)
        self._log_mask = np.zeros((height, width), bool)          # where a fallen log lies
        # Per species and tile: is its host here? (Always for plants; fungi need their trees or a log.)
        self._host = np.ones((len(self.species_list), height, width), bool)
        self.things = [[None] * width for _ in range(height)]
        self._next_thing_id = -1
        self.logs = []
        self.snags = []
        self.markers = []
        self.stones = []                  # stepping stones you've laid at fords
        self.jams = []                    # log jams in the creeks
        for y, x in np.argwhere(t.rocks | self.shore.boulders):
            self.add_thing(Boulder(int(x), int(y), self._thing_id()))
        self.lab = self.add_thing(Lab(lx, ly, self._thing_id(), LAB_SIZE))
        self._place_trail_things()


        self.events = Events()                # happenings, for the sound board (sim/events.py)
        self.climate = Climate(random.Random(seed * 7 + 1))
        self.climate.events = self.events
        self.climate.start_day(0)
        self._temp_offset = self.climate.temp_offset()
        self._coldest = float(self.terrain.temperature.min())
        self._check_stress()
        self.fires = Fires(self)
        self.floods = Floods(self, np.random.default_rng(seed * 13 + 5))
        self.rivers = Rivers(self)
        self.terrain.rivers = self.rivers                # (so the inspector can say "Dry riverbed")

        self.day = 0          # the day in progress (whole number)
        self.time = 0.0       # continuous time in days, e.g. 12.5 = halfway through day 12
        self._chores = []                     # the day's chores not done yet (see _start_next_day)
        self._queue = np.zeros(0, np.int64)   # plant slots waiting for today's update...
        self._cursor = 0                      # ...and how far through them we are
        self.water = WaterHealth(self)        # how muddy, warm and green the rivers and lakes are
        self.seedbank = SeedBank(self)        # seeds waiting in the soil
        self.census = Census()                # plant counts over the years, for the graph
        self.waters = Waters(self)            # names, samples, stepping stones, log jams
        self.ocean = Ocean(self)              # the sea off the shore: currents, upwelling, plankton
        self.varieties = Varieties(self)      # local varieties and rare forms (sim/varieties.py)

        # Births and deaths since the renderer last looked (so it can fade them in and out),
        # and things (logs, markers) that appeared, changed or went away.
        self.added = []
        self.removed = []
        self.changed_things = []

        self.fairy_rings = []                 # [x, y, radius]: rare, slowly widening rings of mushrooms
        self.wear = np.zeros((height, width), np.float32)   # 0..1: ground worn by your camp spots (sim/camp.py)
        self.wear_version = 0
        self._ring_mask = np.zeros((height, width), bool)
        self._place_fairy_rings(np.random.default_rng(seed * 17 + 9))
        self._out_of_sight()
        self._snow_tables()
        self._scatter_starting_plants()
        self.added.clear()
        self.store.born[:self.store.n] = -1               # the starting plants are updated from day 0
        self._queue = self.store.living()
        self._update_shade()
        self._update_hosts()
        self.critters = Critters(self)        # the animals (sim/critters.py)

    # --- setup ---

    def _lake_bottoms(self, seed):
        """Lake and river beds aren't all the same: patches of rich, soft muck where reed beds and
        lilies root, between stretches of firm sand and gravel that stay open water. Stored as the
        fertility of water tiles. (Its own random stream, so the rest of the world is unchanged.)"""
        t = self.terrain
        rng = np.random.default_rng(seed * 31 + 7)
        n = fractal_noise(rng, self.height, self.width, cells=(10, 5, 2), weights=(1.0, 0.5, 0.2))
        t.fertility[t.is_water] = np.clip((n[t.is_water] - 0.38) * 1.5, 0.02, 0.95)
        # The barest beds (clean sand, gravel, rock, washed by waves) hold no rooted plants at all.
        self._bare_bed = t.is_water & (t.fertility < BARE_BED)

    def _species_tables(self):
        """Every species' numbers as arrays (indexed by species number), for the batch rules."""
        self.species_list = list(SPECIES.values())
        self.sp_index = {sp.key: i for i, sp in enumerate(self.species_list)}
        col = lambda f, dtype=np.float64: np.array([f(sp) for sp in self.species_list], dtype)
        self.SP_MATURE = col(lambda s: s.mature_age, np.int32)
        self.SP_SEED_CHANCE = col(lambda s: s.seed_chance)
        self.SP_SEEDS = col(lambda s: s.seeds, np.int32)
        self.SP_SEED_RANGE = col(lambda s: s.seed_range, np.int32)
        self.SP_SOIL = col(lambda s: s.soil)
        self.SP_WATER = col(lambda s: s.water)
        self.SP_WATER_MAX = col(lambda s: np.inf if s.water_max is None else s.water_max)
        self.SP_WATER_MIN = col(lambda s: -np.inf if s.water_min is None else s.water_min)
        self.SP_TEMP = col(lambda s: s.temp)
        self.SP_HAS_FLOWER = col(lambda s: s.flower_color is not None).astype(bool)
        self.SP_RANGE = col(lambda s: s.temp_range)
        self.SP_HEIGHT = col(lambda s: s.height, np.int8)
        self.SP_SIZE = col(lambda s: s.size, np.int8)
        self.SP_GRASS = col(lambda s: s.form == "grass", bool)
        self.SP_AQUATIC = col(lambda s: s.aquatic, bool)
        self.SP_FLOATING = col(lambda s: s.floating, bool)
        self.SP_DEEP = col(lambda s: s.deep, bool)
        self.SP_CLEAR = col(lambda s: s.clear)
        self.SP_ANNUAL = col(lambda s: s.annual, bool)
        self.SP_FUNGUS = col(lambda s: s.fungus, bool)
        self.SP_ON_LOG = col(lambda s: "log" in s.hosts, bool)
        self.fungi = [i for i, s in enumerate(self.species_list) if s.fungus]
        # Species that can only live where something else is: fungi (their trees, logs, burns)
        # and plants living off the underground network (Indian pipe).
        self.SP_HOSTED = col(lambda s: s.fungus or "network" in s.hosts, bool)
        self.hosted = [i for i in range(len(self.species_list)) if self.SP_HOSTED[i]]
        self.SP_TREE = col(lambda s: s.form_info.tree, bool)
        self.SP_COLD = self.SP_TEMP - self.SP_RANGE - 6              # far colder than it can stand
        self.SP_SHADE = col(lambda s: s.shade)
        self.SP_SALT = col(lambda s: s.salt)
        self.SP_SAND = self.SP_SALT >= 0.8                            # the sand plants: beachgrass, beach pea, sea rose
        self.SP_TENDER = np.clip((self.SP_TEMP - 8) / 8, 0, 1)        # warm-country plants: snow and cold harm them most
        self.SP_DECIDUOUS = col(lambda s: s.leaves == "deciduous", bool)
        # How much shade it casts: trees by size (worked out from growth), bushes a little.
        self.SP_CANOPY = col(lambda s: s.form_info.canopy)

    def __getstate__(self):
        """Saving (sim/save.py): the plants' id counter lives on the Plant class, so it goes
        along with the world (or new plants would reuse the ids of living ones after a load)."""
        state = dict(self.__dict__)
        state["_plant_next_id"] = Plant._next_id
        for name in ("snow", "snow_season"):                # (worked out again on loading)
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        """Loading a save (sim/save.py): the species take today's numbers from the data files
        (so tuning carries into saved worlds). A world whose species have changed (one added
        or removed) can't be read back: its plants are numbered by the old list."""
        next_id = state.pop("_plant_next_id", None)
        self.__dict__.update(state)
        if next_id is None:                                 # (a save from before the counter was kept)
            next_id = max(self.plants, default=0) + 1
        Plant._next_id = max(Plant._next_id, next_id)
        if [s.key for s in self.species_list] != list(SPECIES):
            raise ValueError("the species have changed since this world was saved")
        for p in self.plants.values():
            p.species = SPECIES[p.species.key]
        self._species_tables()
        if getattr(self.trails, "version", 1) < TRAILS_VERSION:     # a world saved under older trail rules
            for x, y in sorted(self.trails.refresh()):
                if self.things[y][x] is None and self._occ[y, x] == 0:
                    self.add_thing(Cairn(x, y, self._thing_id()))
            self._trail_limits()
        if "shore" not in state:                            # a world saved before the seashore: work it out
            self._add_shore()
        if "ocean" not in state:                            # ...or before you could sample the sea
            self.ocean = Ocean(self)
        if "wear" not in state:                             # ...or before camp spots wore the ground
            self.wear = np.zeros((self.height, self.width), np.float32)
            self.wear_version = 0
        self._out_of_sight()                                # (and before the ground behind walls was let be)
        self._snow_tables()

    def _snow_tables(self):
        """The snow the plants feel: `snow_season`, the share of an ordinary year a tile lies
        under snow (up high, most of it: too short a summer for much to grow), and `snow`,
        today's cover (0..1, the same snowline that's drawn: render/iso.py)."""
        t = self.terrain
        land = ~t.is_water & ~t.wall
        days = np.zeros(t.temperature.shape, np.float32)
        for d in range(config.DAYS_PER_YEAR):
            days += t.temperature + self.climate.seasonal_offset(d + 0.5) < SNOW_DEEP_AT
        self.snow_season = np.where(land, days / config.DAYS_PER_YEAR, 0).astype(np.float32)
        self._snow_today()

    def _snow_today(self):
        c, t = self.climate, self.terrain
        off = c.temp_offset() + c.snow_bias(self.day + 0.5)
        cover = np.clip((0.5 - t.temperature - off) / 2.5, 0, 1)
        self.snow = np.where(~t.is_water & ~t.wall, cover, 0).astype(np.float32)

    def _out_of_sight(self):
        """The ground hidden behind the rock walls (terrain.hidden) is no man's land: nothing
        grows there (and anything that did, in a world saved before, is gone)."""
        hid = self.terrain.hidden
        if not hid.any():
            return
        self._water_kind[hid] = 3
        for y, x in np.argwhere(hid).tolist():
            self._water[y][x] = True
        gone = {id(p): p for y, x in np.argwhere(hid & (self._occ > 0)).tolist()
                if (p := self.grid[y][x]) is not None}
        for p in gone.values():
            self.remove_plant(p)
        signs = getattr(getattr(self, "critters", None), "signs", {})   # (tracks left on a rock wall, in a world saved before)
        for key in [k for k in signs if self.terrain.wall[k[1], k[0]] or hid[k[1], k[0]]]:
            del signs[key]

    def _add_shore(self):
        """Give a saved world its seashore (the same one a new world with its seed gets): the
        plants on the new bare rock die back."""
        t = self.terrain
        self.shore = Shore(t, self.seed)
        t.shore = self.shore
        for wr in self.shore.wrack.values():          # (washed up lately, not on day 0)
            wr.day += self.time
        self._water_kind[self.shore.rock] = 3
        self._shore_rock = self.shore.rock.tolist()
        for y, x in np.argwhere(self.shore.rock):
            p = self.grid[y][x]
            if p is not None and p.id in self.plants:
                self.remove_plant(p)
        for y, x in np.argwhere(self.shore.boulders):
            if self.things[y][x] is None:
                self.add_thing(Boulder(int(x), int(y), self._thing_id()))

    def _trail_limits(self):
        """Per tile, the tallest plant the trail there lets grow."""
        cond = self.trails.grid
        self._trail_max = np.where(cond == KEPT, 0, np.where(cond == ROUGH, 1, np.where(cond == FAINT, 2, 99)))

    def _thing_id(self):
        self._next_thing_id -= 1                     # plants count up from 1, things down from -2
        return self._next_thing_id

    def _place_trail_things(self):
        """Cairns on the faint trails, and signposts at the lab and at forks on the kept trails."""
        tr = self.trails
        for x, y in tr.cairns:
            if self.things[y][x] is None:
                self.add_thing(Cairn(x, y, self._thing_id()))
        for tile in [tr.door] + sorted(f for f in tr.forks if tr.condition(*f) == KEPT):
            spot = self._beside_trail(tile)
            lines = tr.branches(tile)
            if spot and len(lines) > 1:
                self.add_thing(Signpost(spot[0], spot[1], self._thing_id(), lines))

    def place_windfall(self):
        """Old fallen trees across the rough trails, some fresh, some rotting already. Done once
        the world has grown in (main.py calls it after the warm-up), so they're there when you arrive.
        After that, new ones only come from trees that fall beside a trail."""
        for (x, y), axis in self.trails.log_sites:
            if self.things[y][x] is None:
                life = self.random.randint(250, 600)
                self._add_log(x, y, axis, None, None, life, age=self.random.randrange(life * 2 // 3))
        self.waters.start_jams(self.random)          # and a few old log jams in the creeks

    def _beside_trail(self, tile):
        """A free dry tile right next to a trail tile (for a signpost), or None."""
        x, y = tile
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            nx, ny = x + dx, y + dy
            if (self.in_bounds(nx, ny) and not self.trails.on_trail[ny, nx] and self.things[ny][nx] is None
                    and self.terrain.kind[ny, nx] == LAND):
                return nx, ny
        return None

    def _scatter_starting_plants(self):
        """A few of each species, in spots that suit them (better spots are more likely). The
        candidate spots are scored all at once with numpy; only the lucky ones are checked one by one."""
        area = self.width * self.height / (128 * 128)
        want = round(config.START_PLANTS * area)
        tries = int(4000 * area)
        rng = np.random.default_rng(self.seed * 7 + 3)
        for species in SPECIES.values():
            if self.SP_HOSTED[self.sp_index[species.key]]:
                self._update_hosts()                     # fungi start beside their trees
            tx = rng.integers(0, self.width, tries)
            ty = rng.integers(0, self.height, tries)
            shade = self.shade[ty, tx]
            soil = np.maximum(0, 1 - 1.8 * np.abs(self.fertility[ty, tx] - species.soil))
            moist = self.moisture[ty, tx] + self.climate.wetness + SHADE_DAMP * shade
            water = np.maximum(0, 1 - 1.8 * np.abs(moist - species.water))
            if species.water_max is not None:
                water = np.where(moist > species.water_max, 0, water)    # too wet: roots rot
            if species.water_min is not None:
                water = np.where(moist < species.water_min, 0, water)    # too dry for it
            temp = np.maximum(0, 1 - np.abs(self.terrain.temperature[ty, tx] - species.temp) / species.temp_range)
            light = 1 - shade * (1 - species.shade)
            sandy = species.salt >= 0.8
            dunes = self.terrain.dunes[ty, tx]
            beach = self.terrain.beach[ty, tx] | (dunes & (self.terrain.sea_dist[ty, tx] <= SAND_BARE))
            sand = np.where(beach, 0.04 if sandy else 0.003, np.where(dunes, 0.15 if sandy else 0.02, 1.0))
            summer = np.clip((0.7 - self.snow_season[ty, tx]) / 0.15, 0, 1) ** 2   # (snowfields: next to nothing)
            lucky = rng.random(tries) < (soil * water * temp * light) ** 2 * sand * summer
            placed = 0
            for x, y in zip(tx[lucky].tolist(), ty[lucky].tolist()):
                if self.grid[y][x] is None and self._can_take(species, x, y):
                    self.add_plant(species, x, y, age=self.random.randrange(species.mature_age))
                    placed += 1
                    if placed >= want:
                        break

    # --- helpers ---

    def in_bounds(self, tx, ty):
        return 0 <= tx < self.width and 0 <= ty < self.height

    def plant_at(self, tx, ty):
        return self.grid[ty][tx] if self.in_bounds(tx, ty) else None

    def is_water(self, tx, ty):
        return self._water[ty][tx]

    def surface_level(self, tx, ty):
        """Height (in levels) that things on this tile stand at."""
        return self.terrain.surface_level(tx, ty)

    def nearest_land(self, x, y):
        """The dry, boulder-free tile closest to (x, y), e.g. for placing the player."""
        land = np.argwhere(~self.terrain.is_water & ~self.terrain.rocks & ~self.terrain.wall)
        i = np.argmin((land[:, 0] - y) ** 2 + (land[:, 1] - x) ** 2)
        return int(land[i, 1]), int(land[i, 0])

    def add_plant(self, species, x, y, age=0, genes=None):
        # Vigor: some luck, and a good spot helps. A pine in perfect conditions grows huge,
        # one clinging on at the edge of its range stays small. Its genes (sim/genes.py) make it
        # bigger or smaller, and a heavy seeder lives a shorter life.
        if genes is None:
            genes = G.wild(1, self.rng)[0]
        vigor = (self.random.uniform(0.85, 1.15) * (0.7 + 0.45 * self.suitability(species, x, y))
                 * float(np.exp(genes[G.SIZE])))
        life = max(2, round(self.random.randint(*species.lifespan) * float(np.exp(-0.5 * genes[G.SEEDS]))))
        plant = Plant(species, x, y, life, vigor,
                      self.store, self.sp_index[species.key], self.day, age, genes)
        self.plants[plant.id] = plant
        if hasattr(self, "varieties") and plant.slot < len(self.varieties.var):
            self.varieties.var[plant.slot] = -1           # (a reused slot: not a variety until the next look)
        self.grid[y][x] = plant
        self._occ[y, x] = species.height
        self._plant_mask[y, x] = True
        self.counts[species.key] += 1
        self.added.append(plant)
        return plant

    def add_thing(self, thing):
        for tx, ty in thing.tiles():
            self.things[ty][tx] = thing
            self._thing_mask[ty, tx] = True
            self._log_mask[ty, tx] = thing.kind == "log"
        self.changed_things.append(thing)
        return thing

    def remove_thing(self, thing):
        for tx, ty in thing.tiles():
            if self.things[ty][tx] is thing:
                self.things[ty][tx] = None
                self._thing_mask[ty, tx] = False
                self._log_mask[ty, tx] = False
        self.changed_things.append(thing)
        if thing in self.logs:
            self.logs.remove(thing)
        if thing in self.markers:
            self.markers.remove(thing)
        if thing in self.snags:
            self.snags.remove(thing)

    def thing_at(self, tx, ty):
        return self.things[ty][tx] if self.in_bounds(tx, ty) else None

    def _add_log(self, x, y, axis, tree_name, bark, lifetime, age=0, solid=True):
        here = self.grid[y][x]
        if here is not None:
            self.remove_plant(here)                          # crushed under the trunk
        log = Log(x, y, self._thing_id(), axis, tree_name, bark, lifetime, age)
        log.solid = solid                                    # forest logs: you can step over them
        log = self.add_thing(log)
        self.logs.append(log)
        return log

    def remove_plant(self, plant):
        plant.died()
        for tx, ty in plant.tiles():
            if self.grid[ty][tx] is plant:
                self.grid[ty][tx] = None
                self._occ[ty, tx] = 0
                self._plant_mask[ty, tx] = False
        del self.plants[plant.id]
        self.counts[plant.species.key] -= 1
        self.removed.append(plant)

    def is_blocked(self, tx, ty):
        """A boulder, a fallen log or the lab is in the way (or the tile is on fire)."""
        thing = self.things[ty][tx]
        return (thing is not None and thing.solid) or self.fires.heat[ty, tx] > 0

    def is_wet(self, tx, ty):
        """Standing in water: a river, a lake's shallows, or floodwater."""
        return (self.terrain.depth[ty, tx] > 0 and not self.rivers.dry[ty, tx]) or self.floods.flooded[ty, tx]

    def on_stones(self, tx, ty):
        """Stepping stones here: you cross a ford dry-footed."""
        return getattr(self.things[ty][tx], "kind", "") == "stones"

    def add_snag(self, tree):
        """A tree killed by fire stays standing, charred, for a few years before it falls."""
        x, y = tree.x, tree.y
        if self.things[y][x] is not None or self._water[y][x]:
            return None
        snag = Snag(x, y, self._thing_id(), tree.species.name, tree.species.form,
                    min(1.6, tree.growth), self.random.randint(250, 700))
        self.add_thing(snag)
        self.snags.append(snag)
        return snag

    def _can_take(self, species, tx, ty):
        """Could a plant of this species grow on this tile? It must be empty, or hold a shorter plant.
        No plants under boulders, logs, cairns and the like; in water only reeds, and only where
        it's shallow. Nothing grows on the well-kept trail, only low plants on rough trails."""
        if not self.in_bounds(tx, ty):
            return False
        thing = self.things[ty][tx]
        if thing is not None and not (thing.kind == "log" and "log" in species.hosts):
            return False
        if self.SP_HOSTED[self.sp_index[species.key]] and not self._host[self.sp_index[species.key], ty, tx]:
            return False
        if self._shore_rock[ty][tx]:
            return False                                 # bare rock at the sea
        salt = self._salt[ty][tx]
        if salt > species.salt + 0.25 or (species.salt >= 0.6 and salt <= 0.1):
            return False                                 # too salty here, or not seaside enough
        trail = self.trails.condition(tx, ty)
        if trail == KEPT or (trail == ROUGH and species.height > 1) or (trail == FAINT and species.height > 2):
            return False
        if species.floating:
            if not self._pond[ty][tx]:
                return False
        elif self._water[ty][tx] and not ((species.aquatic and self._shallow[ty][tx])
                                           or (species.deep and self._pond[ty][tx])):
            return False
        here = self.grid[ty][tx]
        return here is None or here.species.height < species.height

    def fits(self, species, tx, ty):
        """How well soil, moisture, temperature and light here suit the species: four numbers,
        0..1 each."""
        shade = float(self.shade[ty, tx])
        soil = max(0.0, 1 - 1.8 * abs(self._fert[ty][tx] - species.soil))
        moist = self._moist[ty][tx] + self.climate.wetness + SHADE_DAMP * shade   # drier in a drought
        water = max(0.0, 1 - 1.8 * abs(moist - species.water))
        if species.water_max is not None and moist > species.water_max:
            water = 0.0                                  # too wet: its roots rot
        if species.water_min is not None and moist < species.water_min:
            water = 0.0                                  # too dry: it needs soaked ground
        temp = max(0.0, 1 - abs(self._temp[ty][tx] - species.temp) / species.temp_range)
        light = 1 - shade * (1 - species.shade)
        return soil, water, temp, light

    def suitability(self, species, tx, ty):
        """One number, 0..1: how good a home this tile is for the species."""
        soil, water, temp, light = self.fits(species, tx, ty)
        return soil * water * temp * light

    # --- time ---

    @property
    def day_progress(self):
        """How far through today we are, 0..1."""
        return self.time - self.day

    def advance(self, days, deadline=None):
        """Move time forward by `days` (fractions are fine: 0.016 days is one frame at 1 day/sec).
        If `deadline` (a time.perf_counter() value) passes, stop early and skip the rest,
        so a slow computer drops simulation speed instead of freezing."""
        target = self.time + days
        self._run_chores(deadline)
        while self.day < math.floor(target):            # finish whole days first
            self._update_until(len(self._queue))
            self.fires.run_until(float(self.day + 1), self.rng)
            self._start_next_day()
            if deadline is not None and time.perf_counter() > deadline:
                self.time = float(self.day)
                return
        frac = target - self.day                        # then part of today
        self._run_chores(deadline)
        self._update_until(int(frac * len(self._queue)))
        self.fires.run_until(target, self.rng)
        self.time = target

    def tick(self):
        """Finish the current day and move to the start of the next one."""
        self.advance(self.day + 1 - self.time)

    def season_look(self, plant):
        """How a plant looks at this time of year: "green", "leafy" (in leaf, not in flower),
        "budding", "turning", "autumn", "bare" or "dormant". Uses the season's temperature where it stands (not the day's weather,
        so it doesn't flicker), so trees up the mountain turn earlier and leaf out later."""
        kind = plant.species.leaves
        h = plant.species.height
        if h <= 2 and not plant.species.form_info.tree:          # low plants buried under the snow
            snow = self.snow[plant.y, plant.x]
            if snow > SNOW_BURIES if h <= 1 else snow >= 1 and self.snow_season[plant.y, plant.x] > 0.3:
                return "hidden"
        if kind == "evergreen" and plant.species.bloom != "autumn":
            return "green"
        t = self._temp[plant.y][plant.x] + self.climate.seasonal_offset(self.time)
        cooling = self.climate.phase(self.time) >= 0.5           # autumn and winter
        if plant.species.bloom == "autumn":      # in flower while it cools, before the frosts
            if cooling and 6 < t < 15:
                return "bloom"
            if kind == "evergreen":
                return "green"
        if kind == "fungus":                     # mushrooms come up as it cools in late summer and autumn
            fav = plant.species.temp
            if plant.species.bloom == "spring":  # (morels: as it warms in spring)
                return "fruiting" if not cooling and fav - 5 < t < fav + 5 else "hidden"
            return "fruiting" if cooling and fav - 5 < t < fav + 8 else "hidden"
        look = self._base_look(plant, kind, t, cooling)
        if look == "green":
            p = self.climate.phase(self.time)
            if plant.species.bloom == "spring" and p >= 0.2:
                return "leafy"                   # flowered in early spring; just leaves now
            if plant.species.form == "lily" and not (0.2 <= p < 0.5):
                return "leafy"                   # lilies flower in summer only
        return look

    @staticmethod
    def _base_look(plant, kind, t, cooling):
        if kind == "dieback":                    # gone in winter, back in spring
            if cooling:
                return "green" if t > 12 else "turning" if t > 8 else "hidden"
            return "hidden" if t < 8 else "green"
        if kind == "deciduous":
            if cooling:
                return "green" if t > 16 else "turning" if t > 13 else "autumn" if t > 10 else "bare"
            return "bare" if t < 11 else "budding" if t < 15 else "green"
        if cooling:
            return "green" if t > 12 else "turning" if t > 8 else "dormant"
        return "dormant" if t < 8 else "green"

    def temperature_now(self, tx, ty):
        """A tile's temperature today: its yearly average plus season and weather."""
        return self._temp[ty][tx] + self._temp_offset

    def _start_next_day(self):
        """A new day begins. The weather is decided now; the day's other chores (rivers, shade,
        seed bank...) wait in a queue and get done a few at a time over the next frames, so a
        new day doesn't make the game stutter (yesterday's leftovers are finished first)."""
        self._run_chores(None)
        self.day += 1
        self.events.emit("new_day")
        self.climate.start_day(self.day)
        self._temp_offset = self.climate.temp_offset()
        self._snow_today()
        self._check_stress()
        chores = [self._update_rivers, lambda: self.floods.day_steps(self.rng), lambda: self.water.new_day(self),
                  lambda: self.shore.day_step(self), lambda: self.ocean.new_day(self),
                  lambda: self.seedbank.day_steps(self.rng), lambda: self.census.record(self),
                  lambda: self.waters.new_day(self.random)]
        if self.day % CHECK_EVERY == 0:
            chores.append(self.varieties.update_steps)
        if self.day % (config.DAYS_PER_YEAR // 2) == 0:
            chores.append(self._grow_fairy_rings)
        chores += [self._weather_events, self._update_logs, self._shade_steps, self.network.day_steps,
                   self.critters.day_steps]
        if getattr(self, "camp", None) is not None:      # your camp spots wear the ground, or heal
            from sim.camp import camp_of
            chores.append(lambda: camp_of(self).day_step(self))
        if self.day % 4 == 0:                           # these change slowly: every few days is plenty
            chores += [self._update_hosts, self._spore_rain, lambda: self.fires.seed_rain(self.rng)]
        self._chores = chores
        self._queue = self.store.living()               # plants born today join tomorrow
        self._cursor = 0

    def _run_chores(self, deadline):
        """Do the day's waiting chores: all of them (deadline None), or at least one piece and
        then more while the frame has time (each frame does a little)."""
        chores = self._chores
        if not chores:
            return
        if deadline is None:
            while chores:
                self._chore_step()
            return
        # A new piece is only started early in the budget, since one piece can take a few ms.
        stop = min(deadline, time.perf_counter() + CHORE_BUDGET * 0.25)
        self._chore_step()
        while chores and time.perf_counter() < stop:
            self._chore_step()

    def _chore_step(self):
        """One piece of the first waiting chore. A chore that returns a generator is done a
        piece at a time (one per yield), so a slow one is spread over several frames."""
        chores = self._chores
        c = chores[0]
        if not inspect.isgenerator(c):
            c = c()
            if not inspect.isgenerator(c):
                chores.pop(0)
                return
            chores[0] = c
        try:
            next(c)
        except StopIteration:
            chores.pop(0)

    def _update_rivers(self):
        """Snow piles up and melts, and the rivers rise and fall with it (sim/rivers.py)."""
        rv, c = self.rivers, self.climate
        was_dry, was_low = rv.dry_share, rv.low_share
        bank = rv.bank_version
        rv.new_day(c, self.day)
        c.melt_in = rv.melt
        if rv.bank_version != bank:                     # banks drying out (or wet again)
            idx = rv.bank_changed
            if self.moisture is self.terrain.moisture:
                self.moisture = self.terrain.moisture.copy()
            m = self.moisture.ravel()
            m[idx] = np.clip(self.terrain.moisture.ravel()[idx] - rv.bank_loss.ravel()[idx], 0, 1)
            w, moist = self.width, self._moist
            for i, v in zip(idx.tolist(), m[idx].tolist()):
                moist[i // w][i % w] = v
            self._dry.ravel()[idx] = m[idx] < 0.12
            self._sparse.ravel()[idx] = self._dry.ravel()[idx] | self.terrain.dunes.ravel()[idx]
        if rv.dry_share >= 0.08 and was_dry < 0.08:
            c.note("Some of the creeks have dried up")
        elif rv.low_share >= 0.3 and was_low < 0.3:
            c.note("The rivers are running low")
        elif was_dry >= 0.04 and rv.dry_share < 0.02:
            c.note("The creeks are running again")

    def _update_until(self, end):
        if end > self._cursor:
            self._update_batch(self._queue[self._cursor:end])
        self._cursor = max(self._cursor, end)

    # --- weather ---

    def _weather_events(self):
        """Things the weather does to the whole map at the start of a day."""
        if self.climate.weather == STORM:
            self.fires.lightning(self.rng)              # (only catches when it's dry)
            # Strong wind blows down some old trees (and, rarely, a big mature one).
            st = self.store
            slots = st.living()
            sp, age = st.sp[slots], st.age[slots]
            grown = self.SP_TREE[sp] & (age >= self.SP_MATURE[sp])
            slots, sp, age = slots[grown], sp[grown], age[grown]
            growth = st.vigor[slots] * (0.3 + 1.3 * (1 - np.exp(-age / (self.SP_MATURE[sp] * 2.5))))
            risk = np.where(age > st.life[slots] * 0.85, 0.02, 0.002 * growth)
            fallen = 0
            for slot in slots[self.rng.random(len(slots)) < risk]:
                p = st.objs[slot]
                self.remove_plant(p)
                self._fall(p, 0.7)
                fallen += 1
            if fallen:
                self.climate.note(f"The storm blew down {fallen} tree{'s' if fallen != 1 else ''}")

    def _fall_across_trail(self, tree, chance=0.7):
        """A tree that falls right beside a trail often lands across it (tall trees reach 2 tiles)."""
        tr = self.trails
        if self.random.random() > chance * 0.4:           # most fall some other way
            return False
        reach = 2 if tree.growth > 0.9 else 1
        spots = [(tx + dx, ty + dy) for tx, ty in tree.tiles()
                 for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)]
        self.random.shuffle(spots)
        for x, y in spots:
            if (self.in_bounds(x, y) and tr.on_trail[y, x] and self.things[y][x] is None
                    and (x, y) != tr.door and (x, y) not in tr.forks and not self._water[y][x]):
                axis = "y" if tr.direction(x, y) == "x" else "x"        # across the trail
                kept = tr.condition(x, y) == KEPT
                life = self.random.randint(15, 40) if kept else self.random.randint(250, 600)
                self._add_log(x, y, axis, tree.species.name, tree.species.bark_color, life)
                return True
        return False

    def _fall(self, tree, trail_chance):
        """A dead or blown-down tree: across a nearby trail, or else (if it was big) it lies where
        it stood, a log rotting into the forest floor for years (where wood fungi move in)."""
        self.events.emit("tree_fall", tree.x, tree.y, tree.species.key)
        if self._fall_across_trail(tree, trail_chance) or tree.growth < 0.7:
            return
        if self.random.random() < 0.6 and self.things[tree.y][tree.x] is None and not self._water[tree.y][tree.x]:
            self._add_log(tree.x, tree.y, self.random.choice("xy"), tree.species.name, tree.species.bark_color,
                          self.random.randint(500, 1000), solid=False)
    def _update_logs(self):
        for snag in list(self.snags):                    # charred snags stand a few years, then fall
            rot = snag.rot
            snag.age += 1
            if snag.rot != rot:
                self.changed_things.append(snag)             # weathering silver
            if snag.age >= snag.lifetime:
                self.remove_thing(snag)
                if snag.height > 0.7:
                    self._add_log(snag.x, snag.y, self.random.choice("xy"), snag.tree_name, CHARRED,
                                  self.random.randint(500, 1000), solid=False)
        for log in list(self.logs):
            rot = log.rot
            here = self.grid[log.y][log.x]
            log.age += 2 if here is not None and here.species.fungus else 1   # fungi eat the wood
            if log.rot != rot:
                self.changed_things.append(log)              # looks mossier now
            if log.age >= log.lifetime:
                self.remove_thing(log)
                if self.trails.condition(log.x, log.y) == KEPT:
                    self.climate.note("A trail crew cleared a fallen tree near the lab")

    # --- markers ---

    def toggle_marker(self, tx, ty, direction, when):
        """Put a marker here (or pick it back up). Returns the marker, "removed", or None."""
        here = self.things[ty][tx]
        if isinstance(here, Marker):
            self.remove_thing(here)
            return "removed"
        if here is not None or self._water[ty][tx]:
            return None
        number = max((m.number for m in self.markers), default=0) + 1
        marker = self.add_thing(Marker(tx, ty, self._thing_id(), number, direction, when))
        self.markers.append(marker)
        return marker

    def _check_stress(self):
        """Once a day: is there a drought, and which species could be hit by a cold snap anywhere
        today? On calm days (most of them) the stress part of the rules is skipped entirely."""
        self._drought_today = self.climate.wetness < -0.15
        coldest = self._coldest + self._temp_offset
        self._stress_today = self._drought_today | (coldest < self.SP_COLD + 4)   # per species (+4: hardiness varies)

    def _update_hosts(self):
        """Where each fungus can live today: within 2 tiles of its grown host trees, or on a log."""
        st = self.store
        slots = st.living()
        sp, age = st.sp[slots], st.age[slots]
        h, w = self.height, self.width
        for f in self.hosted:
            hosts = self.species_list[f].hosts
            if "network" in hosts:               # lives off a mushroom fungus: deep shade, thick threads
                self._host[f] = self.network.thick_mask() & (self.shade > 0.55)
                continue
            if "log" in hosts:
                self._host[f] = self._log_mask
                continue
            if "ring" in hosts:                  # fairy rings: only at the ring's edge
                self._host[f] = self._ring_mask
                self._seed_rings(f)
                continue
            if "burn" in hosts:                  # ground burned since about last spring
                fires = getattr(self, "fires", None)
                if fires is None:
                    self._host[f] = False
                else:
                    ago = self.day - fires.burned_day
                    self._host[f] = (ago > 5) & (ago < MOREL_DAYS)
                continue
            idx = [self.sp_index[k] for k in hosts if k in self.sp_index]
            grown = np.isin(sp, idx) & (age >= self.SP_MATURE[sp] // 2)
            near = np.zeros((h + 4, w + 4), bool)
            near[st.y[slots[grown]] + 2, st.x[slots[grown]] + 2] = True
            rows = near[:, 0:w] | near[:, 1:w + 1] | near[:, 2:w + 2] | near[:, 3:w + 3] | near[:, 4:w + 4]
            self._host[f] = rows[0:h] | rows[1:h + 1] | rows[2:h + 2] | rows[3:h + 3] | rows[4:h + 4]
            if f in self.network.index:          # a tree fungus fruits only where its mycelium is thick
                self._host[f] &= self.network.fruit_mask(f)

    # --- fairy rings ---

    def _place_fairy_rings(self, rng, count=None):
        """A few rings in open meadow, away from water and trails (about one per 90,000 tiles)."""
        t = self.terrain
        if count is None:
            count = max(1, round(self.width * self.height / 90000))
        ok = ((t.biome == MEADOW) & (t.kind == LAND) & (t._water_dist > 5) & ~self.trails.on_trail
              & ~t.rocks & ~t.wall)
        ys, xs = np.nonzero(ok)
        for _ in range(count):
            for _try in range(40):
                if not len(xs):
                    return
                i = int(rng.integers(len(xs)))
                x, y = int(xs[i]), int(ys[i])
                if all(abs(x - r[0]) + abs(y - r[1]) > 40 for r in self.fairy_rings):
                    self.fairy_rings.append([x, y, float(rng.uniform(2.0, 4.0))])
                    break
        self._ring_mask = self._rings_now()

    def _rings_now(self):
        """Tiles at the edge of each ring (a band about a tile wide), on open land."""
        t = self.terrain
        mask = np.zeros((self.height, self.width), bool)
        for x, y, r in self.fairy_rings:
            R = int(r) + 2
            y0, y1 = max(0, y - R), min(self.height, y + R + 1)
            x0, x1 = max(0, x - R), min(self.width, x + R + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.hypot(xx - x, yy - y)
            mask[y0:y1, x0:x1] |= np.abs(d - r) <= 0.7
        return mask & (t.kind == LAND) & ~t.rocks & ~t.wall

    def _grow_fairy_rings(self):
        """Twice a year each ring widens by half a tile; the mushrooms inside it die off (their
        ground is used up) and new ones come up at the new edge. A ring that grows too big
        breaks up, and somewhere else a new one starts."""
        old = len(self.fairy_rings)
        for ring in self.fairy_rings:
            ring[2] += 0.5
        self.fairy_rings = [r for r in self.fairy_rings if r[2] <= 12]
        if len(self.fairy_rings) < old:
            self._place_fairy_rings(self.rng, count=old - len(self.fairy_rings))
        self._ring_mask = self._rings_now()
        f = self.sp_index.get("fairyring")
        if f is not None:
            self._host[f] = self._ring_mask

    def _seed_rings(self, f):
        """The ring's fungus pushes up through the turf all along its edge."""
        ys, xs = np.nonzero(self._ring_mask)
        if len(xs):
            self._sprout(np.full(len(xs), f, np.int64), xs.astype(np.int32), ys.astype(np.int32),
                         chance_scale=1 / config.OVERGROW_CHANCE, banked=False)

    def _spore_rain(self):
        """Fungus spores drift in on the wind from far away, so a new log or a young grove gets
        its fungi in time even if none grow nearby: a few random tries per fungus each day."""
        for f in self.hosted:
            n = 6
            tx = (self.rng.random(n) * self.width).astype(np.int32)
            ty = (self.rng.random(n) * self.height).astype(np.int32)
            if self.SP_ON_LOG[f] and self.logs:                  # aim some at logs
                for k in range(3):
                    log = self.logs[int(self.rng.random() * len(self.logs))]
                    tx[k], ty[k] = log.x, log.y
            if set(self.species_list[f].hosts) & {"burn", "network"} or f in self.network.index:
                # morels: only in fresh burns; tree fungi: where their mycelium is thick (the
                # spores that matter come from the fungus itself, already in the soil)
                bys, bxs = np.nonzero(self._host[f])
                if not len(bxs):
                    continue
                pick = (self.rng.random(n) * len(bxs)).astype(np.int64)
                tx, ty = bxs[pick].astype(np.int32), bys[pick].astype(np.int32)
            self._sprout(np.full(n, f), tx, ty, chance_scale=0.8)

    def _update_shade(self):
        """The shade map, all at once."""
        for _ in self._shade_steps():
            pass

    def _shade_steps(self):
        """The shade map, from every tree's and bush's canopy (once a day), in a few pieces."""
        st = self.store
        slots = st.living()
        sp = st.sp[slots]
        casts = self.SP_CANOPY[sp] > 0
        slots, sp = slots[casts], sp[casts]
        x, y, age = st.x[slots].astype(np.int64), st.y[slots].astype(np.int64), st.age[slots]
        growth = st.vigor[slots] * (0.3 + 1.3 * (1 - np.exp(-age / (self.SP_MATURE[sp] * 2.5))))
        tree = self.SP_TREE[sp]
        c = np.where(tree, np.clip(0.1 + 0.55 * growth, 0, 0.95), self.SP_CANOPY[sp])
        # Deciduous trees and bushes let most light through when they're bare (winter).
        t = self.terrain.temperature[y, x] + self.climate.seasonal_offset(self.time)
        c = np.where(self.SP_DECIDUOUS[sp] & (t < 10.5), c * 0.3, c)
        big = tree & (growth > 1.1)                    # big crowns shade farther
        h, w = self.height, self.width
        W4 = w + 4
        grids = []
        for mask in (np.ones(len(c), bool), big):
            idx = [(y[mask] + 2) * W4 + x[mask] + 2]
            val = [c[mask]]
            two = mask & (st.size[slots] > 1)          # an oak spread over 2 x 2 tiles
            for dx, dy in ((1, 0), (0, 1), (1, 1)):
                idx.append((y[two] + 2 + dy) * W4 + x[two] + 2 + dx)
                val.append(c[two] * 0.6)
            grid = np.bincount(np.concatenate(idx), np.concatenate(val), minlength=(h + 4) * W4)
            grids.append(grid.astype(np.float32).reshape(h + 4, W4))
            yield
        near, far = grids
        total = np.zeros((h, w), np.float32)
        for grid, kernel in ((near, SHADE_NEAR), (far, SHADE_FAR)):
            for (dx, dy), weight in kernel.items():
                total += weight * grid[2 - dy:2 - dy + h, 2 - dx:2 - dx + w]
            yield
        self.shade = (1 - np.exp(-1.2 * total)).astype(np.float32)

    # --- the rules: a batch of plants, one day each ---

    def senses_of(self, plant):
        """What one plant's brain senses right now: its inputs, as in _update_batch."""
        i = self.sp_index[plant.species.key]
        x, y, g = plant.x, plant.y, plant.genes
        shade = float(self.shade[y, x])
        moist = self.moisture[y, x] + self.climate.wetness + SHADE_DAMP * shade
        margin = self.terrain.temperature[y, x] + self._temp_offset - self.SP_COLD[i] - g[G.TEMP]
        one = lambda v: np.array([v], np.float32)
        heard = self.network.heard(np.array([i]), np.array([x]), np.array([y]))
        return B.senses(one(1 - shade), one(self.SP_WATER[i] + g[G.WATER] - moist), one(margin),
                        self.climate.phase(self.time), one(plant.age), one(self.SP_MATURE[i]), heard)[0]

    def _update_batch(self, slots):
        """Today's update for a batch of plants (slots in the store), all at once:
          1. everyone gets a day older; those past their lifespan die,
          2. drought and cold snaps kill some (the young are fragile, grown plants tough), and
             plants that can't stand the shade they're in slowly get shaded out,
          3. big plants (oaks) that just grew up spread over the tiles around them,
          4. grown plants drop seeds now and then (see _drop_seeds)."""
        st = self.store
        slots = slots[st.alive[slots] & (st.born[slots] < self.day)]     # (died earlier today / just born)
        if not len(slots):
            return
        self.updated.append(slots)
        self.updated_count += len(slots)
        if self.updated_count > 200_000:                   # nobody is looking (warm-up): forget them
            self.updated.clear()
            self.updated_count = 1_000_000
        st.age[slots] += 1
        age, sp = st.age[slots], st.sp[slots]
        mature = self.SP_MATURE[sp]

        old_age = age >= st.life[slots]
        # Annuals die with the first frosts of autumn, leaving their last seeds in the soil.
        annual = self.SP_ANNUAL[sp]
        if annual.any() and self.climate.phase(self.time) >= 0.5:
            cold = ((self.terrain.temperature[st.y[slots], st.x[slots]] + self.climate.seasonal_offset(self.time) < 9)
                    | (self.climate.phase(self.time) >= 0.75))      # (and by midwinter, even on the warm plains)
            frost = annual & cold & ~old_age
            if frost.any():
                grown = frost & (age >= mature)
                self.seedbank.deposit(sp[grown], st.x[slots[grown]], st.y[slots[grown]], n=2,
                                      genes=st.genes[slots[grown]], brains=st.brain[slots[grown]])
                old_age = old_age | frost
        dies = old_age.copy()
        young = age < mature
        px, py = st.x[slots], st.y[slots]
        shade = self.shade[py, px]
        g = st.genes[slots]
        # Its brain (sim/brain.py) senses the day and splits its effort; each response is then
        # stronger or weaker than the fixed rule (eff = 1: just the rule). Each plant rethinks
        # every few days (a hormone response takes days anyway), a share of them each day.
        temp = self.terrain.temperature
        think = np.flatnonzero((slots + self.day) % B.THINK_EVERY == 0)
        if len(think):
            ts, tg, tsp = slots[think], g[think], sp[think]
            moist = self.moisture[py[think], px[think]] + self.climate.wetness + SHADE_DAMP * shade[think]
            margin = temp[py[think], px[think]] + self._temp_offset - self.SP_COLD[tsp] - tg[:, G.TEMP]
            st.effort[ts] = B.think(st.brain[ts], B.senses(
                1 - shade[think], self.SP_WATER[tsp] + tg[:, G.WATER] - moist, margin,
                self.climate.phase(self.time), age[think], mature[think],
                self.network.heard(tsp, px[think], py[think])))
        eff = B.effects(st.effort[slots])
        rand = self.rng.random
        # The cost of reproduction: putting more than usual into seeds wears a plant out (its
        # life shortens by up to LIFE_COST days a day); holding back lets it live longer.
        lean = eff[:, B.SEEDS] - 1
        st.life[slots] -= (rand(len(slots)) < np.abs(lean) * B.LIFE_COST) * np.sign(lean).astype(np.int32)
        # Shaded out: too dark for this species. Grown trees are up in the canopy, out of it.
        dark = (np.clip(shade - self.SP_SHADE[sp] - g[:, G.SHADE], 0, 1) * ~(self.SP_TREE[sp] & ~young)
                * np.exp(-2 * g[:, G.SIZE]))                       # (a bigger plant stands above more of it)
        i = np.flatnonzero(dark > 0)
        if len(i):                                         # (growing up toward the light helps, and sugar
                                                           #  from the network, most on poor soil)
            fed = 1 - HELP_SAVES * self.network.helped(sp[i], px[i], py[i]) * soil_gain(self.fertility[py[i], px[i]])
            dies[i] |= rand(len(i)) < dark[i] * np.where(young[i], 0.005, 0.002) * eff[i, B.GROW] ** -1.5 * fed
        # A fungus whose host trees died (or whose log rotted away) starves; so does a plant
        # living off the network once the threads under it are gone.
        fungus = self.SP_HOSTED[sp]
        if fungus.any():
            lost = fungus & ~self._host[sp, py, px]
            dies |= lost & (rand(len(slots)) < 0.05)
        # Beside a river that has run low: the water-loving bank plants (willow, dogwood, sedge)
        # go thirsty as the water table drops; seedlings first (deep roots help).
        loss = self.rivers.bank_loss[py, px]
        i = np.flatnonzero((loss > 0.04) & (self.SP_WATER[sp] > 0.5) & ~dies)
        if len(i):
            dies[i] |= rand(len(i)) < (loss[i] * self.SP_WATER[sp[i]] * np.where(young[i], 0.03, 0.003)
                                       * eff[i, B.ROOTS] ** -1.5)
        i = np.flatnonzero(self._stress_today[sp] & ~dies)
        if len(i):
            wet = self.climate.wetness
            si = sp[i]
            if wet < -0.15:                                # drought: thirsty plants suffer most,
                frailty = np.where(age[i] < mature[i] * 0.25, 0.06, np.where(young[i], 0.015, 0.0015))
                thirst = np.clip(self.SP_WATER[si] + g[i, G.WATER], 0.05, 1)
                risk = (-wet - 0.15) * thirst * frailty * (1 - 0.5 * shade[i])   # less in shade
                risk *= eff[i, B.ROOTS] ** -1.5 * eff[i, B.GROW] ** 0.5   # (roots help; tall thin growth loses water)
                risk *= 1 - WATER_SAVES * (self.network.watered(si, px[i], py[i])   # (and water from the fungus,
                                           * soil_gain(self.fertility[py[i], px[i]]))   # worth most on poor soil)
                dies[i] |= rand(len(i)) < risk
            now = temp[py[i], px[i]] + self._temp_offset
            f = np.flatnonzero(now < self.SP_COLD[si] + g[i, G.TEMP])
            if len(f):                                     # frost (hardened off: much less harm)
                j = i[f]
                dies[j] |= rand(len(j)) < np.where(young[j], 0.02, 0.001) * eff[j, B.HARDEN] ** -1.5
        # Under the snow: most plants wait it out, kept from the worst cold by the snow above
        # them; the young and the warm-country plants don't all make it. And where the snow
        # lies most of the year, there isn't summer enough to live on.
        snow = self.snow[py, px]
        season = self.snow_season[py, px]
        frail = np.where(young, 3.0, 1.0)
        risk = (snow * 0.004 * (0.25 + self.SP_TENDER[sp]) * np.where(self.SP_TREE[sp] & ~young, 0.1, 1.0)
                + 0.08 * np.clip((season - SNOWFIELD + 0.05) / 0.2, 0, 1)) * frail   # (past the treeline: trees too)
        # Sand shifts and buries: near the water most of all, and only the sand plants hold on.
        t = self.terrain
        dunes = t.dunes[py, px]
        beach = t.beach[py, px] | (dunes & (t.sea_dist[py, px] <= SAND_BARE))
        risk += np.where(beach, np.where(self.SP_SAND[sp], 0.01, 0.03),
                         np.where(dunes, np.where(self.SP_SAND[sp], 0.004, 0.008), 0.0))
        dies |= rand(len(slots)) < risk
        for slot, natural in zip(slots[dies].tolist(), old_age[dies].tolist()):
            p = st.objs[slot]
            self.remove_plant(p)
            if natural and p.species.form_info.tree:
                self._fall(p, 0.5)                        # old trees topple when they die

        keep = ~dies
        slots, age, sp, mature = slots[keep], age[keep], sp[keep], mature[keep]
        seed_effort = eff[keep, B.SEEDS]
        spread = (age == mature) & (self.SP_SIZE[sp] > st.size[slots])
        for slot in slots[spread]:
            if st.alive[slot]:
                self._grow_footprint(st.objs[slot])

        g = st.genes[slots]
        seeding = (age >= mature) & (self.rng.random(len(slots)) < self.SP_SEED_CHANCE[sp]
                                     * np.exp(g[:, G.SEEDS] - 0.5 * g[:, G.SIZE]) * seed_effort)
        parents = slots[seeding]
        parents = parents[st.alive[parents]]               # (an oak spreading may have crushed some)
        if len(parents):
            self._drop_seeds(parents)

    def _grow_footprint(self, plant):
        """A maturing big plant (like an oak) spreads over neighboring tiles, crowding out
        smaller plants. If something as tall is in the way, or the ground isn't flat, it stays small."""
        size = plant.species.size
        new_tiles = [(plant.x + dx, plant.y + dy)
                     for dy in range(size) for dx in range(size) if (dx, dy) != (0, 0)]
        level = self._level[plant.y][plant.x]
        if not all(self._can_take(plant.species, tx, ty) and self._level[ty][tx] == level
                   for tx, ty in new_tiles):
            return
        for tx, ty in new_tiles:
            if self.grid[ty][tx] is not None:
                self.remove_plant(self.grid[ty][tx])
            self.grid[ty][tx] = plant
            self._occ[ty, tx] = plant.species.height
            self._plant_mask[ty, tx] = True
        plant.size = size
        self.store.size[plant.slot] = size

    def _drop_seeds(self, parents):
        """Seeds from many parents at once. Each lands a few tiles from its parent. It can only
        sprout where it's warm enough today, where soil, moisture AND temperature all suit its
        species at least a little (and its odds drop in shade it can't stand), and where nothing as tall already grows (no plants under
        boulders and logs, nothing on the kept trail, only reeds in the shallows).

        Sprouting is partly luck: odds are best where everything suits it, and there's always a
        small chance, so plants can creep into places that don't suit them very well. Pushing out
        a shorter plant that's already there is much harder (OVERGROW_CHANCE)."""
        st, rng = self.store, self.rng
        sp = np.repeat(st.sp[parents], self.SP_SEEDS[st.sp[parents]])
        par = np.repeat(parents, self.SP_SEEDS[st.sp[parents]])
        r = self.SP_SEED_RANGE[sp]
        span = 2 * r + st.size[par]                        # -r .. r + size - 1
        tx = st.x[par] - r + (rng.random(len(sp)) * span).astype(np.int32)
        ty = st.y[par] - r + (rng.random(len(sp)) * span).astype(np.int32)
        ok = (tx >= 0) & (tx < self.width) & (ty >= 0) & (ty < self.height)
        self._sprout(sp[ok], tx[ok], ty[ok], parents=par[ok])

    def _sprout(self, sp, tx, ty, chance_scale=1.0, banked=True, genes=None, parents=None):
        """Seeds (or spores) of species sp landing on tiles (tx, ty): which ones take. Seeds of
        seed-bank species that land on soil and don't take wait in the soil (sim/seedbank.py),
        unless they came out of the bank (banked=False).
        Their genes: given whole (genes), inherited from parent slots (parents), or else wild
        (spores blowing in). Most seeds never take, so a brain is only copied and mutated for
        the ones that do (or that wait in the soil)."""
        st, rng = self.store, self.rng
        if genes is not None:
            traits = genes[:, :G.N]
            brains = lambda m: genes[m, G.N:]
            whole = lambda m: genes[m]
        elif parents is not None:
            traits = G.mutate_traits(st.genes[parents], rng)
            brains = lambda m: st.brain[parents[m]]       # (waiting seeds: mutated when they come up)
            whole = lambda m: np.concatenate([traits[m], B.mutate(st.brain[parents[m]], rng)], 1)
        else:
            traits = G.wild_traits(len(sp), rng)
            brains = lambda m: B.wild(len(m), rng)
            whole = lambda m: np.concatenate([traits[m], B.wild(int(m.sum()), rng)], 1)
        pref_t = self.SP_TEMP[sp] + traits[:, G.TEMP]
        h = self.SP_HEIGHT[sp]
        wk = self._water_kind[ty, tx]
        occ = self._occ[ty, tx]
        floating = self.SP_FLOATING[sp]
        worn = self.wear[ty, tx]                         # (a camp spot: packed ground, only low grass)
        ok = ((~self._thing_mask[ty, tx] | (self._log_mask[ty, tx] & self.SP_ON_LOG[sp]))
              & (h <= self._trail_max[ty, tx]) & (occ < h) & self._host[sp, ty, tx]
              & ((worn < 0.45) | (h <= 1)) & (worn < 0.85)
              & np.where(floating, wk == 2, (wk == 0) | ((wk == 1) & self.SP_AQUATIC[sp])
                         | ((wk == 2) & self.SP_DEEP[sp])))
        temp = self.terrain.temperature[ty, tx]
        ok &= temp + self._temp_offset >= pref_t - self.SP_RANGE[sp]   # too cold today (winter)
        shade = self.shade[ty, tx]
        soil = 1 - 1.8 * np.abs(self.fertility[ty, tx] - self.SP_SOIL[sp])
        moist = self.moisture[ty, tx] + self.climate.wetness + SHADE_DAMP * shade
        water = 1 - 1.8 * np.abs(moist - self.SP_WATER[sp] - traits[:, G.WATER])
        warm = 1 - np.abs(temp - pref_t) / self.SP_RANGE[sp]
        light = 1 - shade * (1 - np.clip(self.SP_SHADE[sp] + traits[:, G.SHADE], 0, 1))   # sun-lovers hardly sprout under trees
        ok &= (soil > 0) & (water > 0) & (warm > 0)
        rots = (moist > self.SP_WATER_MAX[sp]) | (moist < self.SP_WATER_MIN[sp])   # too wet (cacti) or
                                                         # too dry (cattails): the seed just dies
        ok &= ~rots
        salt = self.terrain.salt[ty, tx]                 # salt spray: only the tough ones near the sea
        ok &= (salt <= self.SP_SALT[sp] + 0.25) & ((self.SP_SALT[sp] < 0.6) | (salt > 0.1))
        chance = (np.maximum(0.01, soil * water * warm) * light
                  * np.where(occ > 0, config.OVERGROW_CHANCE, 1.0) * chance_scale * (1 - worn))
        # Fresh ash and flood mud are good seedbeds; fire followers (fireweed) need the ash.
        burn = self.fires.recent(tx, ty, self.day)
        silt = self.floods.recent_silt(tx, ty, self.day)
        chance *= np.where(self.fires.SP_FOLLOWER[sp], 0.04 + 4 * burn, 1 + burn + 0.8 * silt)
        # Water plants and water quality (sim/water.py): lilies and bulrush need clear water,
        # cattails and pickerelweed do fine (or better) in muddy, rich water.
        pref = self.SP_CLEAR[sp]
        if pref.any():
            clear = self.water.clear_mean[ty, tx]
            chance = np.where((wk > 0) & (pref != 0), chance * np.clip(1 + pref * (clear - 0.7) * 2.5, 0.2, 1.8), chance)
        # Snow: nothing takes under today's snow, and up where the snow lies most of the year the
        # summer is too short for much to grow at all.
        chance = chance * (1 - self.snow[ty, tx]) * np.clip((0.7 - self.snow_season[ty, tx]) / 0.15, 0, 1) ** 2
        # Sand: bare and shifting, near the water most of all. Only the sand plants take there.
        t = self.terrain
        dunes = t.dunes[ty, tx]
        beach = t.beach[ty, tx] | (dunes & (t.sea_dist[ty, tx] <= SAND_BARE))
        if beach.any() or dunes.any():
            sandy = self.SP_SAND[sp]
            chance = chance * np.where(beach, np.where(sandy, 0.04, 0.003),
                                       np.where(dunes, np.where(sandy, 0.15, 0.02), 1.0))
        sparse = self._sparse[ty, tx]
        if sparse.any():
            occ_p = np.pad(self._occ, 1)
            crowd = np.zeros(len(sp), np.int8)
            for dy in (0, 1, 2):
                for dx in (0, 1, 2):
                    if dx != 1 or dy != 1:
                        crowd = np.maximum(crowd, occ_p[ty + dy, tx + dx])
            dry = self._dry[ty, tx]
            grass = self.SP_GRASS[sp]                    # grasses still knit a thin sod on dry ground;
            ok &= ~sparse | (crowd <= np.where(dry & ~grass, 0, np.where(dry, 1, 2)))  # shrubs keep apart
            chance = np.where(dry, chance * np.where(grass, 0.6, 0.3), chance)
        fit = (soil > 0) & (water > 0) & (warm > 0) & (wk == 0) & ~rots & ~self._thing_mask[ty, tx]
        ok &= rng.random(len(sp)) < chance
        if banked:
            wait = fit & ~ok
            if wait.any():
                w = np.flatnonzero(wait)
                self.seedbank.deposit(sp[w], tx[w], ty[w], genes=traits[w], brains=lambda i: brains(w[i]))

        species = self.species_list
        kept = whole(ok)
        for k, (s, x, y) in enumerate(zip(sp[ok].tolist(), tx[ok].tolist(), ty[ok].tolist())):
            sp_obj = species[s]
            if self._can_take(sp_obj, x, y):             # (an earlier seed may have just taken it)
                here = self.grid[y][x]
                if here is not None:
                    self.remove_plant(here)
                self.add_plant(sp_obj, x, y, genes=kept[k])

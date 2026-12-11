"""The seashore (PLAN.md, The beach and the sea): rocky points, tide pools, the tide, and what
the sea washes up. Worked out from the land itself (and the world's seed), so a world saved
before the shore existed gets the same one when it loads.

  Rocky points  - where the land juts out into the sea, the shore is bare rock instead of sand:
                  headlands that take the waves. Nothing grows on the rock.
  Tide pools    - hollows in the rock at the water's edge that keep the sea in them when the
                  tide goes out: sea stars, mussels, crabs. Best looked into at low tide.
  The tide      - the sea rises and falls twice a day (every 12.4 hours), with bigger tides
                  (lower lows) every two weeks or so: the spring tides.
  Washed up     - along the strandline, the high tide's edge: shells, bull kelp, driftwood, and
                  now and then trash from far away (a fishing float, a bottle, a tangle of
                  net). Storms bring in the most. Kelp rots in days, shells last weeks,
                  driftwood years; trash stays until someone carries it off (E).
  Shore food    - for the animals (sim/critters.py): shellfish and sand hoppers along the shore
                  (mussels on the rocks and in the pools, hoppers under the kelp), and fish out
                  in the sea.
"""
import math
from dataclasses import dataclass

import numpy as np

from sim.terrain import fractal_noise

TIDE_PERIOD = 12.42 / 24       # days from one high tide to the next
SPRING_NEAP = 14.77            # days from one spring tide (the biggest) to the next
LOW_TIDE = 0.3                 # tide level (0..1) below which the pools are out of the water
HIGH_TIDE = 0.68               # ...and above which waves wash over them
POINT_SHARE = 0.3              # share of the shoreline that's rocky points (where it juts out most)
POINT_REACH = 4                # tiles inland the rock of a point goes
BOULDERS = 0.12               # rock tiles back from the water with a boulder on them
POOL_SHARE = 0.32              # rock tiles at the water's edge that hold a tide pool
MAX_WRACK = 700                # things lying on the beach at once
DAILY_WRACK = 0.004            # new things a day per strandline tile (calm weather)
STORM_WRACK = 0.06             # ...on a stormy day
# What washes up: (odds on a calm day, odds after a storm, days it lasts (None: until picked up))
WRACK = {
    "shell": (0.55, 0.3, 40),
    "kelp": (0.3, 0.42, 6),
    "driftwood": (0.06, 0.16, 600),
    "float": (0.03, 0.04, None),
    "bottle": (0.03, 0.04, None),
    "net": (0.03, 0.04, None),
}
WAVE_PERIOD = 7.0              # seconds from one wave to the next
WAVE_FROM = 2.6                # tiles out to sea where a wave starts to show
RUN_UP = 0.7                   # tiles a wave runs up the beach past the waterline
LITTER = ("float", "bottle", "net")
SHELLS = ("a razor clam's shell", "a cockle shell", "a moon snail's shell", "half a mussel shell",
          "a sand dollar, bleached white", "a limpet shell")
WRACK_WORDS = {
    "kelp": "a tangle of bull kelp, its long stalk ending in a float",
    "driftwood": "a log of driftwood, worn silver and smooth",
    "float": "an old fishing float, faded orange",
    "bottle": "a glass bottle, scoured cloudy by the sand",
    "net": "a tangle of old fishing net",
}


@dataclass
class Wrack:
    """Something the sea left on the beach."""
    kind: str
    x: int
    y: int
    day: float
    lasts: float               # days (999999 for trash: it stays until carried off)
    look: int                  # which shell, which way the wood lies
    species = None             # (not a plant, not an animal: for the inspector and E)
    wrack = True

    def words(self):
        if self.kind == "shell":
            return SHELLS[self.look % len(SHELLS)]
        return WRACK_WORDS[self.kind]

    def tiles(self):
        """The tiles it covers (for the hover outline), like a plant's or a thing's."""
        return [(self.x, self.y)]

    @property
    def litter(self):
        return self.kind in LITTER

    def name(self):
        return {"shell": "Shell", "kelp": "Bull kelp", "driftwood": "Driftwood", "float": "Fishing float",
                "bottle": "Bottle", "net": "Old fishing net"}[self.kind]

    def age_text(self, today):
        days = today - self.day
        if self.kind == "kelp":
            return "Fresh and glossy" if days < 2 else "Drying out, flies buzzing over it"
        if self.litter:
            return "Washed up from somewhere far away"
        if self.kind == "driftwood":
            return "Washed up long ago" if days > 120 else "Washed up this year"
        return "Washed up by the tide"


def tide(time):
    """How high the tide is (0 low .. 1 high) at a time in days: two tides a day, the range
    swelling and shrinking over two weeks."""
    rng = 0.62 + 0.38 * math.cos(2 * math.pi * time / SPRING_NEAP)
    return 0.5 + 0.5 * rng * math.cos(2 * math.pi * time / TIDE_PERIOD)


def tide_words(time):
    """"Low tide, coming in: high in about 5 hours" and the like."""
    now = tide(time)
    rising = tide(time + 0.01) > now
    if now < LOW_TIDE:
        state = "Low tide"
    elif now > HIGH_TIDE:
        state = "High tide"
    else:
        state = "Mid tide"
    goal = "high" if rising else "low"
    step = 1 / 96                                       # (15 minutes)
    t = time
    for _ in range(96):
        t += step
        if (tide(t + step) > tide(t)) != rising:
            break
    hours = round((t - time) * 24)
    when = "within the hour" if hours < 1 else f"in about {hours} hour{'s' if hours != 1 else ''}"
    return f"{state}, {'coming in' if rising else 'going out'}: {goal} {when}"


class Shore:
    def __init__(self, terrain, seed):
        t = terrain
        h, w = t.is_water.shape
        rng = np.random.default_rng(seed * 31 + 7)
        sea = t.sea
        land = ~t.is_water & ~t.wall
        self.has_sea = bool(sea.any())
        # The shoreline: land beside the sea, and the sea beside land.
        near_sea = _touching(sea) & land
        near_land = _touching(land) & sea
        # Rocky points: where the shore juts out (lots of sea around it), in patches.
        share = _box_mean(sea.astype(np.float32), 3)
        noise = fractal_noise(rng, h, w, cells=(32, 12), weights=(1.0, 0.4))
        score = share + (noise - 0.5) * 0.8          # (mostly the noise: long stretches of rock)
        cut = np.quantile(score[near_sea], 1 - POINT_SHARE) if near_sea.any() else 1.0
        head = near_sea & (score >= cut)
        rock = head.copy()
        for _ in range(POINT_REACH - 1):                  # back into the land a little way
            rock |= _touching(rock) & land & ~near_sea & (t.sea_dist <= POINT_REACH) & (noise > 0.35)
        self.rock = rock & land
        inland = self.rock & ~near_sea
        self.boulders = inland & (rng.random((h, w)) < BOULDERS)   # big rocks up on the points
        edge = self.rock & near_sea
        h01 = rng.random((h, w))
        self.pool = edge & (h01 < POOL_SHARE)             # tide pools, at the water's edge
        self.shoreline = near_sea                          # land at the sea's edge (haul-outs, the strandline)
        self.surf = near_land                              # sea at the land's edge (where the waves break)
        self.strand = near_sea & ~self.rock                # the beach's high-tide line
        # Shore food (per tile): mussels and barnacles on the rocks, more in the pools; sand
        # hoppers and clams along the beach.
        self.shellfish = (np.where(self.pool, 1.0, 0.0) + np.where(edge & ~self.pool, 0.5, 0.0)
                          + np.where(self.strand, 0.2, 0.0)).astype(np.float32)
        deep = np.clip((t.depth - 1) / 2, 0, 1)
        self.seafish = np.where(sea, 0.4 + 0.6 * deep, 0.0).astype(np.float32)
        self.deep = sea & ~_touching(land) & ~_touching(_touching(land))   # open sea, 3+ tiles out
        self.wrack = {}                                     # (x, y) -> Wrack
        self.rng = np.random.default_rng(seed * 31 + 8)
        self._strand_tiles = np.argwhere(self.strand)
        self._kelp_tiles = np.argwhere(self.strand | edge)
        self.litter_found = 0                               # trash you've carried off
        self.storm_day = -99                                # the last day a storm washed things up
        if self.has_sea:
            for _ in range(int(len(self._strand_tiles) * 0.08)):   # what's lying about already
                self._wash_up(0.0, storm=False, age=True)

    # --- the tide ---

    @staticmethod
    def tide(time):
        return tide(time)

    def pools_out(self, time):
        """Are the pools out of the water (low enough to see into)?"""
        return tide(time) < 0.5

    # --- the waves (drawn by render/life.py; the sanderlings run after them) ---

    @property
    def wave_clock(self):
        """Real seconds of waves so far (the drawing and the birds both go by this)."""
        return getattr(self, "_wave_clock", 0.0)

    def roll_waves(self, dt):
        self._wave_clock = self.wave_clock + dt

    def edge_field(self, terrain):
        """Per tile: tiles out to sea from the shoreline (negative: up the beach), for the few
        tiles either side of it. Blended between tile centres (Terrain.upsample, edge_at)."""
        f = getattr(self, "_edge", None)
        if f is None:
            t = terrain
            sea, land = t.sea, ~t.is_water
            f = np.where(sea, 3.5, -3.0).astype(np.float32)
            ring = sea & _touching(land)
            out = sea & ~ring
            f[ring] = 0.5
            for d in (1.5, 2.5):                            # a few tiles out to sea
                ring = out & _touching(~out)
                f[ring] = d
                out &= ~ring
            near = land & (t.sea_dist <= 3)
            f[near] = -(t.sea_dist[near] - 0.5)
            self._edge = f
        return f

    def edge_at(self, terrain, x, y):
        """edge_field at a point (tile coordinates), blended the same way as the drawing."""
        f = self.edge_field(terrain)
        h, w = f.shape
        fx, fy = min(max(x - 0.5, 0.0), w - 1.0), min(max(y - 0.5, 0.0), h - 1.0)
        i, j = min(int(fx), w - 2), min(int(fy), h - 2)
        ax, ay = fx - i, fy - j
        top = f[j, i] * (1 - ax) + f[j, i + 1] * ax
        bottom = f[j + 1, i] * (1 - ax) + f[j + 1, i + 1] * ax
        return float(top * (1 - ay) + bottom * ay)

    @staticmethod
    def wave_phase(x, y):
        """How far behind a wave reaches this bit of the shore (waves come in a little unevenly)."""
        return 0.12 * np.sin(x * 0.23) + 0.1 * np.sin(y * 0.19 + 1.3) + 0.05 * np.sin((x + y) * 0.7)

    @staticmethod
    def wave_front(u, water):
        """Where a wave's edge is (in edge_field units) at point u (0..1) of its cycle: rolling
        in from out at sea (u < 0.65), running up the beach, then sliding back down."""
        return np.where(u < 0.65, water + WAVE_FROM * (1 - u / 0.65),
                        np.where(u < 0.8, water - RUN_UP * (u - 0.65) / 0.15,
                                 water - RUN_UP * (1 - (u - 0.8) / 0.2)))

    def swash(self, terrain, x, y, time):
        """At a point on the beach right now: (its edge_field value, the wet edge, the waterline).
        The wet edge is where the water stops: the wave's edge while one runs up the beach,
        otherwise the waterline."""
        water = 1.0 - 2.0 * tide(time)
        u = (self.wave_clock / WAVE_PERIOD + float(self.wave_phase(x, y))) % 1.0
        front = float(self.wave_front(u, water))
        return self.edge_at(terrain, x, y), (front if u >= 0.65 else water), water

    # --- washed up ---

    def day_step(self, world):
        """Old things rot or wash away; new ones come in (many in a storm)."""
        if not self.has_sea:
            return
        today = world.time
        gone = [k for k, wr in self.wrack.items() if today - wr.day > wr.lasts]
        for k in gone:
            del self.wrack[k]
        from sim.weather import STORM
        storm = world.climate.weather == STORM
        rate = STORM_WRACK if storm else DAILY_WRACK
        n = self.rng.poisson(rate * len(self._strand_tiles))
        for _ in range(n):
            self._wash_up(today, storm)
        if storm:
            self.storm_day = world.day

    def _wash_up(self, day, storm, age=False):
        if len(self.wrack) >= MAX_WRACK or not len(self._strand_tiles):
            return
        kinds = list(WRACK)
        p = np.array([WRACK[k][1 if storm else 0] for k in kinds])
        kind = kinds[int(self.rng.choice(len(kinds), p=p / p.sum()))]
        tiles = self._kelp_tiles if kind == "kelp" and len(self._kelp_tiles) else self._strand_tiles
        y, x = tiles[int(self.rng.integers(len(tiles)))]
        key = (int(x), int(y))
        if key in self.wrack:
            return
        lasts = WRACK[kind][2]
        lasts = 999999.0 if lasts is None else float(lasts) * self.rng.uniform(0.6, 1.4)
        born = day - (self.rng.uniform(0, lasts * 0.8) if age and lasts < 999999 else 0.0)
        self.wrack[key] = Wrack(kind, int(x), int(y), born, lasts, int(self.rng.integers(1000)))

    def at(self, tx, ty):
        return self.wrack.get((tx, ty))

    def carry_off(self, tx, ty):
        """Pick up the trash on a tile. Returns it, or None."""
        wr = self.wrack.get((tx, ty))
        if wr is None or not wr.litter:
            return None
        del self.wrack[(tx, ty)]
        self.litter_found += 1
        return wr

    def kelp_near(self, cells_w, cells_h, cell):
        """Kelp per food patch (sand hoppers live under it)."""
        out = np.zeros((cells_h, cells_w), np.float32)
        for (x, y), wr in self.wrack.items():
            if wr.kind == "kelp":
                out[min(cells_h - 1, y // cell), min(cells_w - 1, x // cell)] += 1
        return out

    # --- for the inspector ---

    def ground_name(self, tx, ty):
        if self.pool[ty, tx]:
            return "Tide pool"
        if self.rock[ty, tx]:
            return "Rocky shore"
        return None


def _touching(mask):
    """Tiles beside (4 ways) a True tile, not counting the True tiles themselves."""
    out = np.zeros_like(mask)
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out & ~mask


def _box_mean(a, r):
    """Mean of a over the (2r+1) x (2r+1) box around each tile (edges: what's there)."""
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    h, w = a.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / (k * k)

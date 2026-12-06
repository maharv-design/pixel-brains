"""Wildfire: lightning, spread, what burns and what comes back. Pure data, no drawing.

Fires start from lightning in *dry* thunderstorms (a storm in a dry spell that brings hardly any
rain). Each burning tile can set its neighbors alight every half hour of world time. The chance
depends on:
  fuel     - what grows on the next tile: dry grass and sagebrush catch easily, conifers and
             juniper burn hot, aspen, willow and wet meadows hardly burn, water, rock, bare
             kept trail and snow don't burn at all (so trails and rivers are firebreaks),
  dryness  - how dry the ground is (weather.py wetness): in a drought fires run, after rain
             they barely creep (and rain puts them out),
  wind     - fire runs downwind, and in a strong wind burning conifers throw embers ahead,
  slope    - fire runs uphill faster.
A tile burns for a while (grass briefly, trees for hours), then it's done: no fuel left there
for a couple of months.

What happens to the plant on a burned tile, like real fire ecology:
  resprout - grasses, wildflowers, ferns, most shrubs, aspen and willow come back from their
             roots (they start over small, so a burned meadow greens up within weeks),
  bark     - grown pines and oaks have thick bark and often survive (young ones don't),
  killed   - spruce, maple, juniper, sagebrush and cushion plants die. Big dead trees stay
             standing as charred snags for a few years, then fall and become logs.
Pines also drop seed from their cones when they burn. Bare ash is a good seedbed, so seeds
take more easily on burned ground for about a year and a half, and fireweed (a fire follower)
hardly grows anywhere else.
"""
import math

import numpy as np

TICK = 1 / 48                 # fire steps every half hour of world time
SPREAD = 0.5                  # base chance factor of catching from a burning neighbor
RECENT_DAYS = 180             # how long burned ground stays a better seedbed (and scarred)
REBURN_DAYS = 60              # no fuel left on a tile for this long after it burned
NO_FIRE = -1e9

# Fuel by growth form (how easily it catches), with species exceptions.
FORM_FUEL = {"grass": 1.0, "sedge": 0.5, "flower": 0.7, "fern": 0.6, "cushion": 0.3, "bush": 0.9,
             "tree": 0.5, "conifer": 0.8, "cactus": 0.1, "yucca": 0.5}
KEY_FUEL = {"aspen": 0.25, "willow": 0.3, "dogwood": 0.4, "maple": 0.45, "oak": 0.55, "juniper": 1.2,
            "cjuniper": 1.2, "sage": 1.3, "rabbitbrush": 1.1, "bunchgrass": 1.1, "hairgrass": 0.6,
            "bluejoint": 0.6, "fireweed": 0.5}
LITTER = 0.3                  # bare ground still has dead grass, leaves and twigs on it...
NEEDLES = 0.4                 # ...and under trees a carpet of needles and dead branches
LOG_FUEL = 0.8
# How long a tile burns (in ticks) and how hot (for spreading and embers), by what was on it.
FORM_BURN = {"grass": (2, 1.0), "sedge": (2, 0.8), "flower": (2, 0.9), "fern": (2, 0.9),
             "cushion": (3, 0.8), "bush": (5, 1.3), "tree": (10, 1.4), "conifer": (8, 1.6),
             "cactus": (3, 0.5), "yucca": (4, 1.0)}
LITTER_BURN, LOG_BURN = (1, 0.7), (16, 1.2)
BARK_SURVIVAL = 0.65          # chance a grown pine or oak lives through the fire
KILLED = {"spruce", "maple", "juniper", "cjuniper", "sage", "cushion", "pricklypear", "shorepine"}
BARK = {"pine", "oak"}
FOLLOWERS = {"fireweed"}
NEIGHBORS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy]


def response(sp):
    """What fire does to this species: "resprout", "bark", "killed", or "none" (doesn't burn)."""
    if sp.fungus or sp.form in ("reed", "emergent", "lily", "mushroom"):
        return "none"
    if sp.key in KILLED:
        return "killed"
    if sp.key in BARK:
        return "bark"
    return "resprout"


class Fires:
    def __init__(self, world):
        self.world = world
        h, w = world.height, world.width
        self.heat = np.zeros((h, w), np.int16)          # ticks left burning (0 = not burning)
        self.power = np.zeros((h, w), np.float32)       # how hot it burns there
        self.burned_day = np.full((h, w), NO_FIRE, np.float32)   # when each tile last burned
        self.fuel = np.zeros((h, w), np.float32)
        self.burn_ticks = np.ones((h, w), np.int16)
        self.burn_power = np.ones((h, w), np.float32)
        self.t = 0.0                                     # world time fire has been run up to
        self.version = 0                                 # goes up whenever a tile finishes burning
        self.burned_count = 0                            # tiles burned by the fires going now
        self._fuel_day = -1
        self.last_burn = NO_FIRE
        sl = world.species_list
        self.SP_FUEL = np.array([0.0 if response(s) == "none" else KEY_FUEL.get(s.key, FORM_FUEL.get(s.form, 0.5))
                                 for s in sl], np.float32)
        self.SP_TICKS = np.array([FORM_BURN.get(s.form, LITTER_BURN)[0] for s in sl], np.int16)
        self.SP_POWER = np.array([FORM_BURN.get(s.form, LITTER_BURN)[1] for s in sl], np.float32)
        self.SP_FOLLOWER = np.array([s.key in FOLLOWERS for s in sl], bool)
        self.response = [response(s) for s in sl]

    @property
    def active(self):
        return bool(self.heat.any())

    def burning_tiles(self):
        """(xs, ys) of the tiles on fire right now."""
        ys, xs = np.nonzero(self.heat)
        return xs, ys

    def recent(self, tx, ty, day):
        """0..1 per tile: how freshly burned (1 = just now, 0 = long ago or never)."""
        return np.clip(1 - (day - self.burned_day[ty, tx]) / RECENT_DAYS, 0, 1)

    # --- fuel ---

    def _update_fuel(self):
        """What would burn on every tile, from the plants and logs on it today."""
        world = self.world
        t = world.terrain
        st = world.store
        litter = LITTER + NEEDLES * world.shade
        fuel = np.where(t.is_water | t.rocks | t.wall | (world._trail_max == 0), 0.0, litter).astype(np.float32)
        ticks = np.full(fuel.shape, LITTER_BURN[0], np.int16)
        power = np.full(fuel.shape, LITTER_BURN[1], np.float32)
        slots = st.living()
        sp = st.sp[slots]
        x, y = st.x[slots].astype(np.int64), st.y[slots].astype(np.int64)
        for dx, dy, mask in ((0, 0, np.ones(len(slots), bool)),) + tuple(
                (dx, dy, st.size[slots] > 1) for dx, dy in ((1, 0), (0, 1), (1, 1))):
            yy, xx = y[mask] + dy, x[mask] + dx
            fuel[yy, xx] = self.SP_FUEL[sp[mask]]
            ticks[yy, xx] = self.SP_TICKS[sp[mask]]
            power[yy, xx] = self.SP_POWER[sp[mask]]
        logs = world._log_mask
        fuel[logs] = np.maximum(fuel[logs], LOG_FUEL)
        ticks[logs], power[logs] = LOG_BURN
        fuel *= np.clip(1.25 - world.moisture, 0.15, 1.0)           # wet ground burns poorly
        snowy = t.temperature + world._temp_offset < 0.5               # snow on the ground
        fuel[snowy] = 0
        fuel[(world.day - self.burned_day) < REBURN_DAYS] = 0          # burned already
        fuel[self.heat > 0] = 0
        self.fuel, self.burn_ticks, self.burn_power = fuel, ticks, power
        self._fuel_day = world.day

    # --- starting fires ---

    def lightning(self, rng):
        """A dry thunderstorm: lightning strikes the tallest things on high ground; one may catch.
        Returns the tile that caught, or None."""
        world = self.world
        c = world.climate
        dryness = self._dryness()
        if dryness < 0.5:
            return None
        self._update_fuel()
        t = world.terrain
        tx = rng.integers(0, world.width, 40)
        ty = rng.integers(0, world.height, 40)
        tall = world._occ[ty, tx] >= 4
        score = self.fuel[ty, tx] * (1 + t.elevation[ty, tx] / 6) * np.where(tall, 2.5, 1.0)
        best = int(np.argmax(score))
        if score[best] <= 0 or rng.random() > min(0.9, (dryness - 0.45) * 1.1):
            return None
        x, y = int(tx[best]), int(ty[best])
        self.ignite(x, y)
        c.note("Lightning started a wildfire")
        return x, y

    def ignite(self, x, y):
        if not self.active:
            self.burned_count = 0
            self.t = self.world.time
        if self._fuel_day != self.world.day:
            self._update_fuel()
        self.heat[y, x] = max(1, int(self.burn_ticks[y, x]))
        self.power[y, x] = self.burn_power[y, x]
        self.fuel[y, x] = 0

    def seed_rain(self, rng):
        """Fireweed seeds drift in on the wind from burns far away, so a fresh burn turns pink
        even if no fireweed grew nearby. A few seeds a day land on recently burned tiles."""
        world = self.world
        if world.day - self.last_burn > RECENT_DAYS * 0.6:
            return
        ys, xs = np.nonzero(world.day - self.burned_day < RECENT_DAYS * 0.6)
        if not len(xs):
            return
        for f in np.flatnonzero(self.SP_FOLLOWER):
            k = rng.integers(0, len(xs), 12)
            world._sprout(np.full(len(k), f), xs[k], ys[k])

    # --- running ---

    def _dryness(self):
        """How ready everything is to burn: 0.05 (soaked) .. 1.2 (deep drought)."""
        return float(np.clip(0.55 - 2.5 * self.world.climate.wetness, 0.05, 1.2))

    def run_until(self, time, rng):
        """Step the fires forward to world time `time` (half an hour at a time)."""
        if not self.active:
            self.t = time
            return
        while self.t + TICK <= time and self.active:
            self.t += TICK
            if self._fuel_day != self.world.day:
                self._update_fuel()
            self._step(rng)
        if not self.active:
            self.t = time
            n = self.burned_count
            if n:
                self.world.climate.note(f"The fire is out. It burned {n} tile{'s' if n != 1 else ''}")

    def _step(self, rng):
        world = self.world
        c = world.climate
        h, w = self.heat.shape
        ys, xs = np.nonzero(self.heat)
        dry2 = self._dryness() ** 2
        rain = c.rain_today
        damp = max(0.05, 1 - 0.8 * rain)
        wind, a = c.wind, c.wind_dir
        wx, wy = math.cos(a), math.sin(a)
        elev = world.terrain.elevation
        src_power = self.power[ys, xs]
        src_ticks = np.maximum(1, self.burn_ticks[ys, xs]).astype(np.float32)
        new_x, new_y = [], []
        for dx, dy in NEIGHBORS:
            nx, ny = xs + dx, ys + dy
            ok = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
            nx, ny, sp_, st_ = nx[ok], ny[ok], src_power[ok], src_ticks[ok]
            fuel = self.fuel[ny, nx]
            if not fuel.any():
                continue
            d = math.hypot(dx, dy)
            windf = math.exp(1.6 * wind * (dx * wx + dy * wy) / d)
            slope = 1 + 0.5 * np.clip(elev[ny, nx] - elev[ys[ok], xs[ok]], -1, 2)
            p = SPREAD * fuel * dry2 * damp * windf * slope * sp_ / st_ * (0.7 if d > 1 else 1.0)
            hit = rng.random(len(p)) < p
            new_x.append(nx[hit])
            new_y.append(ny[hit])
        # Embers: hot conifer fires in a strong wind throw sparks a few tiles downwind.
        if wind > 0.4:
            hot = src_power >= 1.5
            throw = hot & (rng.random(len(xs)) < 0.025 * wind * dry2)
            if throw.any():
                dist = rng.uniform(2, 5, int(throw.sum()))
                ex = np.clip(np.rint(xs[throw] + wx * dist), 0, w - 1).astype(np.int64)
                ey = np.clip(np.rint(ys[throw] + wy * dist), 0, h - 1).astype(np.int64)
                catch = rng.random(len(ex)) < self.fuel[ey, ex] * dry2
                new_x.append(ex[catch])
                new_y.append(ey[catch])
        # Burning tiles burn down; rain can put them out.
        self.heat[ys, xs] -= 1
        if rain > 0:
            out = rng.random(len(xs)) < 0.08 * rain
            self.heat[ys[out], xs[out]] = 0
        done = self.heat[ys, xs] <= 0
        self.heat[ys[done], xs[done]] = 0
        for x, y in zip(xs[done].tolist(), ys[done].tolist()):
            self._burned(x, y, rng)
        if new_x:
            nx, ny = np.concatenate(new_x), np.concatenate(new_y)
            fresh = self.fuel[ny, nx] > 0
            nx, ny = nx[fresh], ny[fresh]
            self.heat[ny, nx] = np.maximum(1, self.burn_ticks[ny, nx])
            self.power[ny, nx] = self.burn_power[ny, nx]
            self.fuel[ny, nx] = 0

    def _burned(self, x, y, rng):
        """A tile has finished burning: what happens to the plant and log that were on it."""
        world = self.world
        self.burned_day[y, x] = world.time
        self.last_burn = world.time
        self.burned_count += 1
        self.version += 1
        thing = world.things[y][x]
        if thing is not None and thing.kind in ("log", "snag"):
            world.remove_thing(thing)
        p = world.grid[y][x]
        if p is None or not p.alive:
            return
        st = world.store
        sp = st.sp[p.slot]
        what = self.response[sp]
        mature = st.age[p.slot] >= world.SP_MATURE[sp]
        if what == "none":
            return
        if what == "bark" and mature and rng.random() < BARK_SURVIVAL:
            return                                           # scorched bark, but alive
        if what == "resprout" and p.size == 1:
            st.age[p.slot] = 0                               # burned to the ground, back from the roots
            world.updated.append(np.array([p.slot]))
            world.updated_count += 1
            return
        world.remove_plant(p)
        species = p.species
        if species.form in ("tree", "conifer"):
            if species.key == "pine" and mature:            # the heat opens the cones
                n = 8
                sx = np.clip(x + rng.integers(-3, 4, n), 0, world.width - 1)
                sy = np.clip(y + rng.integers(-3, 4, n), 0, world.height - 1)
                world._sprout(np.full(n, sp), sx, sy)
            if p.growth > 0.6 and rng.random() < 0.7:
                world.add_snag(p)

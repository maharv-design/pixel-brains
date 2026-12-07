"""Floods: rivers and lakes rising over their banks after a wet spell. Pure data, no drawing.

How high the water is comes from the climate (weather.py `flood`, in levels): rain runs off the
land into the rivers for days afterwards, and in spring the snow melts too, so a run of rainy
days (or a big storm on soaked ground) lifts the water. It rises within a day and goes down
over several.

Where it goes is worked out once: starting from every river and lake tile, the water spreads
over the land around it that's barely higher than the water surface (low banks, flats, beaches),
a few tiles at most. Each land tile gets a "rank": how much the water has to rise to reach it
(plus a little for distance, and some randomness so the edge isn't straight). Today's flood
covers every tile ranked below today's water level. High banks and hillsides never flood.

What a flood does, once a day while the water is up:
  - plants that can't stand wet feet drown (seedlings fast, grown plants slowly, trees hardly);
    reeds, sedges, willows, dogwood and other wet-ground plants don't mind,
  - the water leaves fresh silt behind: the soil gets a little richer, and the bare wet mud is a
    good seedbed for a while (willow and cottonwood-style seeds love it),
  - logs float away.
"""
import heapq

import numpy as np

from sim.terrain import LAKE

MAX_REACH = 6            # tiles from the water at most
MAX_RISE = 2.2           # levels: the highest a flood can get
SILT = 0.012             # soil richness added per flooded day
SILT_MAX = 0.85
TOLERANT_WATER = 0.68    # species that like it at least this wet don't mind a flood


class Floods:
    def __init__(self, world, rng):
        self.world = world
        t = world.terrain
        h, w = t.elevation.shape
        self.rank = np.full((h, w), np.inf, np.float32)
        # The water surface each river/lake tile starts from (lakes share one level).
        surface = np.where(t.kind == LAKE, t.water_level + 0.5, t.elevation.astype(np.float32) + 0.15)
        heap = []
        best = {}
        for y, x in np.argwhere(t.is_water):
            heap.append((0.0, 0, int(x), int(y), float(surface[y, x])))
        heapq.heapify(heap)
        elev = t.elevation
        while heap:
            need, dist, x, y, s = heapq.heappop(heap)
            if not t.is_water[y, x]:
                if (x, y) in best:
                    continue
                best[(x, y)] = need
                self.rank[y, x] = need + 0.12 * dist
            if dist >= MAX_REACH:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and not t.is_water[ny, nx] and (nx, ny) not in best:
                    n = max(need, float(elev[ny, nx]) - s)
                    if n <= MAX_RISE:
                        heapq.heappush(heap, (n, dist + 1, nx, ny, s))
        self.rank += rng.uniform(0, 0.25, self.rank.shape).astype(np.float32)
        self.plain = np.isfinite(self.rank)                  # the floodplain: can ever flood
        ys, xs = np.nonzero(self.plain)
        self.box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None
        self.level = 0.0                                     # today's flood (levels over the banks)
        self.prev = 0.0                                      # yesterday's
        self.flooded = np.zeros((h, w), bool)
        self.silt_day = np.full((h, w), -1e9, np.float32)    # when each tile last got fresh silt

    def level_at(self, time):
        """The water level at a moment of world time: yesterday's easing into today's."""
        c = self.world.climate
        frac = time - int(time)
        return self.prev + (c.flood - self.prev) * min(1.0, frac * 3)      # changes over the morning

    def depth(self, level):
        """How deep the water stands on each tile at this level (0 where it's dry)."""
        return np.clip(level - self.rank, 0, None)

    def new_day(self, rng):
        """All of today's flood work at once."""
        for _ in self.day_steps(rng):
            pass

    def day_steps(self, rng):
        """Once a day: the new water level, and what the water does (in pieces of a few
        thousand tiles, so a big flood doesn't stall a frame)."""
        world = self.world
        self.prev = self.level
        self.level = world.climate.flood
        self.flooded = self.rank < self.level
        if not self.flooded.any():
            return
        ys, xs = np.nonzero(self.flooded)
        day = world.day
        self.silt_day[ys, xs] = day
        world.fertility[ys, xs] = np.minimum(SILT_MAX, world.fertility[ys, xs] + SILT)
        for n, (x, y) in enumerate(zip(xs.tolist(), ys.tolist())):
            if n % 3000 == 2999:
                yield
            world._fert[y][x] = float(world.fertility[y, x])
            thing = world.things[y][x]
            if thing is not None and thing.kind == "log" and rng.random() < 0.15:
                world.remove_thing(thing)                    # carried off downstream
            p = world.grid[y][x]
            if p is None or not p.alive or p.species.aquatic or p.species.water >= TOLERANT_WATER:
                continue
            if p.species.fungus:
                continue
            st = world.store
            age, mature = st.age[p.slot], world.SP_MATURE[st.sp[p.slot]]
            risk = 0.25 if age < mature * 0.3 else 0.06 if age < mature else 0.03
            if p.species.form in ("tree", "conifer") and age >= mature:
                risk = 0.008
            risk *= 0.5 + (1 - p.species.water)              # dry-country plants drown fastest
            if rng.random() < risk:
                world.remove_plant(p)

    def recent_silt(self, tx, ty, day):
        """0..1 per tile: fresh mud from a flood (1 = just now, gone after ~60 days)."""
        return np.clip(1 - (day - self.silt_day[ty, tx]) / 60, 0, 1)

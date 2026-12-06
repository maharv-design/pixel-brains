"""River & lake health: how muddy, warm, rich and green the water is. Pure data, no drawing.

A side loop (PLAN.md 11b): slow values the simulation changes day by day. Nature does the
harm (storms, floods, fires, dry summers) and nature heals it; nothing ever "dies".

Rivers (one set of values per river tile, carried downstream):
  Mud        - rain washes loose soil off the land into the rivers. Bare ground, steep slopes,
               fresh burns and bare banks lose the most; ground covered in plants hardly any.
               Where a trail fords a river, every rain stirs up more. The silt rides down the
               river with the water, so a stretch below a burned slope runs brown after a storm
               while a forest creek stays clear, and it clears again within days.
  Warmth     - the water follows the air, but less: groundwater and snowmelt keep it cool, banks
               shaded by trees keep it cool, and a low, slow river warms up in summer.
  Nutrients  - washed in from rich soil and fresh ash, and carried with the mud.
  Algae      - grows in warm, slow, rich water in late summer; a good flow flushes it, and the
               cold kills it back.

Lakes (one set per lake; the sea stays as it is):
  Mud        - brought in by the rivers that run into it and by floods; it settles out over a
               couple of weeks, faster where water plants stand in the shallows.
  Warmth     - lags the air: small, shallow lakes warm up fast, big ones slowly.
  Nutrients  - brought in by the rivers; water plants use them up.
  Algae      - blooms in warm, rich, still water in late summer (worse with few water plants to
               compete with it), dies back as it cools.

Oxygen isn't kept: it's high in cool, clear, moving water and low in warm, still, green water.
`life` (0..1 per water tile) is how good the water is for fish and insects: render/life.py
uses it for fish rising and dragonflies. `clear_mean` (a slow average of clarity per tile)
decides which water plants do well: lilies and bulrush like clear water, cattails and
pickerelweed don't mind (or like) muddy, rich water.
"""
from collections import deque

import numpy as np

from sim.terrain import LAKE, RIVER

SILT_KEEP = 0.5          # loose silt on the land still waiting to wash down the next day
MUD_SCALE = 1.4          # silt per unit of flow that counts as thoroughly muddy
LAKE_SETTLE = 0.07       # share of a lake's silt that settles out each day
LAKE_TURNOVER = 30.0     # inflow per lake tile per day that would replace the whole lake water
BURN_DAYS = 300          # a burn washes away worst for about this long
BANK_WATER = 0.55        # plants that like it at least this wet count as bank plants
JAM_TRAP = 0.6           # share of the mud coming down that a log jam catches
GROUND_EVERY = 4         # days between recounting the ground cover


class WaterHealth:
    def __init__(self, world):
        t = world.terrain
        rv = world.rivers
        self.world = world
        h, w = t.kind.shape
        self.h, self.w = h, w
        n = rv.n

        # Lakes: each connected body of fresh water.
        lake = (t.kind == LAKE) & ~t.sea
        self.lake_id = self._label(lake)
        nl = int(self.lake_id.max()) + 1 if lake.any() else 0
        self.n_lakes = nl
        ids = self.lake_id[lake]
        self.lake_area = np.bincount(ids, minlength=nl).astype(np.float64)
        self._lake_flat = np.flatnonzero(lake.ravel())
        self._lake_of = self.lake_id.ravel()[self._lake_flat]
        shallow = lake & (t.depth <= 2)
        self._lake_shallow = np.maximum(1, np.bincount(self.lake_id[shallow], minlength=nl))
        self._shallow_flat = np.flatnonzero(shallow.ravel())
        self._lake_t0 = np.bincount(ids, weights=t.temperature[lake], minlength=nl) / np.maximum(1, self.lake_area)

        # Where each river runs out into a lake.
        mi, ml = [], []
        steps = ((1, 0), (-1, 0), (0, 1), (0, -1))
        for i in np.flatnonzero(rv.down < 0):
            y, x = divmod(int(rv.tiles[i]), w)
            for dx, dy in steps:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and self.lake_id[ny, nx] >= 0:
                    mi.append(i)
                    ml.append(int(self.lake_id[ny, nx]))
                    break
        self._mouth_i = np.array(mi, np.int64)
        self._mouth_lake = np.array(ml, np.int64)
        # The land that drains straight into each lake (not through a river): spread out from
        # each lake over the tiles whose water goes to a lake.
        to_lake = (rv.label == -1).reshape(h, w) & ~lake & (t.kind != RIVER) & ~t.sea
        rim = np.where(lake, self.lake_id, -1)
        for _ in range(48):
            grew = False
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                src = np.full((h, w), -1, np.int64)
                ys = slice(max(0, -dy), h - max(0, dy))
                yd = slice(max(0, dy), h - max(0, -dy))
                xs = slice(max(0, -dx), w - max(0, dx))
                xd = slice(max(0, dx), w - max(0, -dx))
                src[yd, xd] = rim[ys, xs]
                take = to_lake & (rim < 0) & (src >= 0)
                if take.any():
                    rim[take] = src[take]
                    grew = True
            if not grew:
                break
        rim[lake] = -1
        self._rim_flat = np.flatnonzero(rim.ravel() >= 0)
        self._rim_lake = rim.ravel()[self._rim_flat]
        self._rim_count = np.bincount(self._rim_lake, minlength=nl).astype(np.float64) if nl else np.zeros(0)
        self._rim_expo = np.zeros(nl)
        self._rim_rich = np.zeros(nl)

        # How steep the land is (steep ground washes away easily).
        gy, gx = np.gradient(t.smooth_land.astype(np.float32))
        self._slope = np.clip(np.hypot(gx, gy) * 1.2, 0, 1).ravel()
        land = (t.kind != LAKE) & (t.kind != RIVER)
        near_river = t._near(t.kind == RIVER) & land
        self._bank = near_river.ravel()
        self._label_c = rv.label                               # catchment of each tile
        self._drains = self._label_c >= 0
        self._count_c = np.maximum(1, np.bincount(self._label_c[self._drains], minlength=n))
        # Trail fords: a trail crossing a river stirs up mud with every rain.
        on = world.trails.on_trail.ravel()[rv.tiles]
        self._ford = on.astype(np.float64)
        self._jams = []                                        # [(river index, tiles below it)]
        self._pools = np.zeros(0, np.int64)                    # river tiles in a log jam's pool

        self.mud = np.zeros(n)
        self.temp = np.full(n, 8.0)
        self.nutr = np.full(n, 0.3)
        self.algae = np.zeros(n)
        self.oxygen = np.ones(n)
        self.L_mud = np.zeros(nl)
        self.L_temp = np.full(nl, 8.0)
        self.L_nutr = np.full(nl, 0.3)
        self.L_algae = np.zeros(nl)
        self.L_oxygen = np.ones(nl)
        self.L_cover = np.zeros(nl)
        self._silt = np.zeros(n)
        self._expo = np.full(n, 0.2)
        self._rich = np.full(n, 0.4)
        self._shade = np.zeros(n)

        self.mud_map = np.zeros((h, w), np.float32)            # per water tile (0 on land)
        self.algae_map = np.zeros((h, w), np.float32)
        self.life = np.ones((h, w), np.float32)
        self.clear_mean = np.ones((h, w), np.float32)
        self.version = 0
        self._shown = None
        self._was_bloom = np.zeros(nl, bool)
        self._was_muddy = False
        self._ground(world)

    @staticmethod
    def _label(mask):
        """Connected parts of a mask (4 directions): 0, 1, 2... and -1 outside it."""
        h, w = mask.shape
        out = np.full((h, w), -1, np.int64)
        flat = mask.ravel()
        lab = out.ravel()
        k = 0
        for start in np.flatnonzero(flat):
            if lab[start] >= 0:
                continue
            lab[start] = k
            q = deque([start])
            while q:
                i = q.popleft()
                x = i % w
                for j, ok in ((i + 1, x < w - 1), (i - 1, x > 0), (i + w, i + w < h * w), (i - w, i >= w)):
                    if ok and flat[j] and lab[j] < 0:
                        lab[j] = k
                        q.append(j)
            k += 1
        return out

    def _ground(self, world):
        """Every few days: how easily each catchment's ground washes away, how rich it is, how
        shaded each river is, and how much of each lake's shallows has water plants."""
        n = len(self.mud)
        occ = world._occ.ravel()
        bare = occ == 0
        burned = np.clip(1 - (world.day - world.fires.burned_day.ravel()) / BURN_DAYS, 0, 1)
        expo = 0.08 + 0.5 * self._slope + 0.45 * bare + 1.5 * burned
        expo = np.where(self._bank & bare, expo * 2.5, expo)     # a bare bank crumbles straight in
        lab = self._label_c
        ok = self._drains
        self._expo = np.bincount(lab[ok], weights=expo[ok], minlength=n) / self._count_c
        rich = world.fertility.ravel() + 0.8 * burned
        self._rich = np.bincount(lab[ok], weights=rich[ok], minlength=n) / self._count_c
        self._shade = world.shade.ravel()[world.rivers.tiles].astype(np.float64)
        if self.n_lakes:
            cnt = np.maximum(1, self._rim_count)
            self._rim_expo = np.bincount(self._rim_lake, weights=expo[self._rim_flat], minlength=self.n_lakes) / cnt
            self._rim_rich = np.bincount(self._rim_lake, weights=rich[self._rim_flat], minlength=self.n_lakes) / cnt
            grown = occ[self._shallow_flat] > 0
            self.L_cover = np.bincount(self.lake_id.ravel()[self._shallow_flat], weights=grown,
                                       minlength=self.n_lakes) / self._lake_shallow

    # --- every day ---

    def new_day(self, world):
        rv, c = world.rivers, world.climate
        t = world.terrain
        if world.day % GROUND_EVERY == 0:
            self._ground(world)
        off = c.temp_offset(world.day + 0.5)
        flow = np.maximum(rv.flow, 1e-3)
        flood = c.flood

        # Rivers: mud washed in today rides down with the water.
        load = rv.rain_in * self._expo + self._ford * c.rain_today * 1.5
        self._silt = self._silt * SILT_KEEP + load
        flux = rv._accumulate(self._silt * (1 - SILT_KEEP))
        for i, below in self._jams:                              # log jams catch some of the mud
            flux[below] = np.maximum(0, flux[below] - JAM_TRAP * flux[i])
        self.mud = np.clip(flux / flow / MUD_SCALE, 0, 1)
        if flood > 0.1:
            self.mud = np.maximum(self.mud, min(1.0, 0.4 + 0.3 * flood))
        self.mud[rv.fill <= 0] = 0                               # (a dry bed has no water to colour)
        rich_in = rv._accumulate(rv.rain_in * self._rich + 0.02 * self._count_c)
        self.nutr = np.clip(0.15 + 0.5 * rich_in / flow / 0.6 + 0.3 * self.mud, 0, 1)

        air = t.temperature.ravel()[rv.tiles] + off
        ground_t = t.temperature.ravel()[rv.tiles]
        melt = rv._accumulate(rv.melt_in)
        melt_frac = melt / np.maximum(rv._accumulate(rv.melt_in + rv.rain_in) + 1e-3, 1e-3)
        temp = (0.65 * air + 0.35 * ground_t - 3.5 * self._shade - 4.0 * melt_frac
                + 4.0 * (1 - rv.fill) * (air > ground_t))
        self.temp = np.maximum(0.5, temp)
        slow = 1 - np.clip(rv.share, 0, 1.5) / 1.5
        grow = np.clip((self.temp - 15) / 8, 0, 1) * self.nutr * slow * (1 - self.mud)
        self.algae = np.clip(self.algae + 0.04 * grow - 0.15 * self.algae * (rv.share > 1.3)
                             - 0.08 * self.algae * (self.temp < 10), 0, 1)
        self.algae[rv.fill <= 0] = 0
        self.oxygen = np.clip(1.05 - 0.035 * np.maximum(0, self.temp - 12) - 0.6 * self.algae
                              - 0.15 * self.mud + 0.15 * np.minimum(rv.fill, 1) - 0.15, 0, 1)

        # Lakes: what the rivers bring, settling out, warming and cooling, blooming.
        if self.n_lakes:
            nl = self.n_lakes
            area = self.lake_area
            cover = self.L_cover
            lake_air = self._lake_t0 + off
            # What flows in today: the rivers running into it, and rain off its own shores.
            soak = np.clip(1.0 - lake_air / 14, 0.04, 1.0)
            rim_water = c.rain_today * self._rim_count * soak
            water_in = np.bincount(self._mouth_lake, weights=flow[self._mouth_i], minlength=nl) + rim_water
            silt_in = (np.bincount(self._mouth_lake, weights=flux[self._mouth_i], minlength=nl)
                       + rim_water * self._rim_expo)
            nutr_in = (np.bincount(self._mouth_lake, weights=(self.nutr * flow)[self._mouth_i], minlength=nl)
                       + rim_water * np.clip(0.15 + 0.5 * self._rim_rich, 0, 1))
            share = np.minimum(0.5, water_in / (area * LAKE_TURNOVER))       # how much of the lake is new water
            mud_in = np.clip(silt_in / np.maximum(water_in, 1e-6) / MUD_SCALE, 0, 1)
            nutr_c = np.clip(nutr_in / np.maximum(water_in, 1e-6), 0, 1)
            settle = LAKE_SETTLE * (1 + 1.5 * cover)
            self.L_mud = np.clip((self.L_mud + share * (mud_in - self.L_mud)) * (1 - settle), 0, 1)
            if flood > 0.1:
                self.L_mud = np.maximum(self.L_mud, min(0.8, 0.25 + 0.3 * flood))
            rate = np.clip(4 / np.sqrt(area), 0.03, 0.3)
            self.L_temp = self.L_temp + (0.7 * lake_air + 2 - self.L_temp) * rate
            warm = np.clip((self.L_temp - 14) / 8, 0, 1)                   # warm beds give nutrients back
            self.L_nutr = np.clip(self.L_nutr + share * (nutr_c - self.L_nutr) + 0.002 * warm
                                  - 0.003 * cover - 0.0008, 0.05, 1)
            bloom = np.clip((self.L_temp - 17) / 5, 0, 1) * np.maximum(0, self.L_nutr - 0.3) * (1 - 0.7 * cover)
            self.L_algae = np.clip(self.L_algae + 0.09 * bloom - 0.1 * self.L_algae * (self.L_temp < 13)
                                   - 0.04 * self.L_algae * (c.wind > 0.7), 0, 1)
            self.L_oxygen = np.clip(1.0 - 0.03 * np.maximum(0, self.L_temp - 12) - 0.7 * self.L_algae
                                    - 0.15 * self.L_mud, 0, 1)
            blooming = (self.L_algae > 0.45) & (area > 30)
            if (blooming & ~self._was_bloom).any():
                c.note("An algae bloom is turning a lake green")
            self._was_bloom = blooming

        muddy = float(np.mean(self.mud > 0.6)) > 0.4 if len(self.mud) else False
        if muddy and not self._was_muddy:
            c.note("The rivers are running muddy")
        self._was_muddy = muddy
        self._maps()

    def _maps(self):
        """Per-tile maps for drawing and for the plants and animals (only the water tiles change)."""
        rv = self.world.rivers
        if not hasattr(self, "_wflat"):
            self._wflat = np.concatenate([rv.tiles, self._lake_flat]).astype(np.int64)
        mud = np.concatenate([self.mud, self.L_mud[self._lake_of]]).astype(np.float32)
        algae = np.concatenate([self.algae, self.L_algae[self._lake_of]]).astype(np.float32)
        life = np.concatenate([self.oxygen * (0.5 + 0.5 * (1 - self.mud)) * (rv.fill > 0),
                               (self.L_oxygen * (0.5 + 0.5 * (1 - self.L_mud)))[self._lake_of]]).astype(np.float32)
        idx = self._wflat
        self.mud_map.ravel()[idx] = mud
        self.algae_map.ravel()[idx] = algae
        self.life.ravel()[idx] = life
        if len(self._pools):                                     # a jam's pool: deep, cool, sheltered
            pi = rv.tiles[self._pools]
            self.life.ravel()[pi] = np.minimum(1, self.life.ravel()[pi] + 0.25)
        cm = self.clear_mean.ravel()
        cm[idx] += ((1 - mud) * (1 - 0.5 * algae) - cm[idx]) / 60
        look = np.concatenate([self.mud, self.algae, self.L_mud, self.L_algae])
        if self._shown is None or len(look) != len(self._shown) or np.abs(look - self._shown).max() > 0.06:
            self._shown = look
            self.version += 1

    def set_jams(self, indices):
        """Where the log jams are (river tile indices): each catches mud for every tile below it."""
        rv = self.world.rivers
        self._jams, pools = [], []
        for i in indices:
            if i < 0:
                continue
            below, cur = [], int(rv.down[i])
            while cur >= 0 and len(below) < rv.n:
                below.append(cur)
                cur = int(rv.down[cur])
            self._jams.append((i, np.array(below, np.int64)))
            pools += [i] + np.flatnonzero(rv.down == i).tolist()
        self._pools = np.array(pools, np.int64)

    # --- questions ---

    def describe(self, tx, ty):
        """A few words on how the water looks here (None for the sea and dry land)."""
        t = self.world.terrain
        if not t.is_water[ty, tx] or t.sea[ty, tx] or self.world.rivers.dry[ty, tx]:
            return None
        mud, algae = float(self.mud_map[ty, tx]), float(self.algae_map[ty, tx])
        lid = self.lake_id[ty, tx]
        if lid >= 0:
            temp = float(self.L_temp[lid])
        else:
            i = np.searchsorted(self.world.rivers.tiles, ty * self.w + tx)
            temp = float(self.temp[i])
        words = []
        if algae > 0.45:
            words.append("green with algae")
        elif algae > 0.2:
            words.append("a little green")
        if mud > 0.6:
            words.append("muddy brown")
        elif mud > 0.3:
            words.append("cloudy")
        elif algae <= 0.2:
            words.append("clear")
        words.append("cold" if temp < 8 else "cool" if temp < 15 else "warm")
        return ", ".join(words).capitalize()

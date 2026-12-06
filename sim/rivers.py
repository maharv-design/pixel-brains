"""Rivers: how much water each river carries, day by day. Pure data, no drawing.

The river channels are carved once (terrain.py); this decides whether there's water in them.

  Snowpack    - every tile keeps its own snow. On days with rain or snow, cold tiles (below about
                freezing, so the mountains all winter and the lowlands hardly ever) pile it up
                instead of letting it run off. A snowy winter piles up much more than a thin one
                (climate `snow_luck`).
  Melt        - once it warms up the snow melts, a little more each degree above freezing: the
                low slopes first in spring, the high peaks well into summer.
  Catchments  - every land tile drains into one river tile: the water spreads uphill from each
                river (and lake) until it meets another's, so ridges split the catchments.
  Summer heat - in warm weather most of the rain is taken up again by plants and the sun before
                it reaches a river (evaporation), so summer showers don't refill them much; the
                cool-season rain and the snowmelt are what really feed the rivers.
  Ice         - a river that is frozen over keeps its water under the ice: it doesn't go dry in
                the depths of winter, only in the warm months.
  Groundwater - rain mostly runs straight off into the river (it rises for a day or two after a
                storm), but slow snowmelt soaks into the ground and seeps out over weeks (the
                "baseflow"). That is what keeps a mountain river running through a dry summer,
                and why a winter with little snow means low rivers months later.
  Flow        - a river tile carries everything from its own catchment and every catchment
                upstream of it. Each tile also remembers its normal flow (a long running average).
  Drying out  - when the flow drops well below normal, the water shrinks back to a trickle
                between gravel bars and then the bed dries. Small creeks near their source dry
                first; big rivers far downstream only shrink. So after a dry winter with little
                snow, the snow-fed creeks run low in summer and some go dry, and in a drought even
                lowland streams stop.

  Banks       - the land beside a river is damper because of it (the moisture map counts it).
                When the river runs low that share slowly drains away (over a couple of weeks, as
                the water table drops), so the willows and sedges along a dried-up creek feel it.

`wet` (0..1 per tile, 1 away from rivers) is how full each river tile is; `dry` is where it's
gone completely. World.is_wet, the inspector and the drawing all go by these. `bank_loss` is how
much drier each tile is than usual because its river is low (World takes it off the moisture).
"""
import numpy as np

import config
from sim.terrain import LAKE, RIVER

SNOW_AT = 0.5            # deg C: below this, rain falls as snow (and stays)
MELT_RATE = 0.1          # snow melted per day per degree above freezing
QUICK_RAIN = 0.6         # share of rain that runs straight off into the river (a few days' rise)
QUICK_MELT = 0.15        # snowmelt is slow and soaks in: almost all of it becomes groundwater
QUICK_KEEP = 0.5         # the run-off water is still passing for a day or two
GROUND_KEEP = 0.96       # groundwater kept each day; the rest seeps into the river (weeks of baseflow)
MEAN_DAYS = 240          # the "normal" flow: a running average over about two years
CATCH_REACH = 48         # tiles a catchment reaches out from its river at most
SMALL = 500              # catchment area (tiles upstream) of a "small creek": these dry most easily
DRY_AT = 0.4             # a small creek dries at this share of its normal flow; big rivers much lower
LOW_SPAN = 0.35          # above drying, this much more share and the river is full again
MELT_FLOOD = 3.0         # how much of the mountains' melt reaches the flood runoff (climate)
PRECIP_GUESS = 0.12      # water per tile per day reaching rivers, on average (to start the averages)
BANK_REACH = 12          # tiles from a river that its water still dampens
BANK_KEEP = 0.25         # share of a river's dampness that stays even when it's dry (deeper water)
BANK_LAG = 12            # days for the banks to catch up with the river
SNOWFIELD = 20.0         # snow beyond this on a tile is permanent snowfield: it never melts away


class Rivers:
    def __init__(self, world):
        t = world.terrain
        self.terrain = t
        h, w = t.kind.shape
        self.h, self.w = h, w
        kind = t.kind
        river = kind == RIVER
        self.tiles = np.flatnonzero(river.ravel())            # flat index of each river tile
        n = len(self.tiles)
        self.n = n
        index = np.full(h * w, -1, np.int64)
        index[self.tiles] = np.arange(n)
        self.down = self._network(kind, river, index, t.elevation)
        self.label = self._catchments(kind, index, t.elevation)

        self._segments()

        own = np.bincount(self.label[self.label >= 0], minlength=n).astype(np.float64) + 1
        self.area = self._accumulate(own)                      # tiles draining through each river tile
        self.dry_at = np.clip(DRY_AT * np.sqrt(SMALL / self.area), 0.015, 0.55)

        # Snow only ever lies where it can get below freezing; the rest only gets rain. Those
        # always-warm tiles are added up per catchment once (how many, and how warm on average).
        flat_t = t.temperature.ravel()
        drains = (self.label >= 0) | river.ravel()
        target = np.where(river.ravel(), index, self.label)
        snowy = drains & (flat_t - config.SEASON_SWING - 4 < SNOW_AT)
        self._sn = np.flatnonzero(snowy)                         # flat tiles that can hold snow
        self._sn_to = target[self._sn]
        self._sn_temp = flat_t[self._sn].astype(np.float32)
        warm = drains & ~snowy
        self._w_count = np.bincount(target[warm], minlength=n).astype(np.float64)
        self._w_temp = np.bincount(target[warm], weights=flat_t[warm], minlength=n) / np.maximum(self._w_count, 1)
        self._w_has = self._w_count > 0
        self.cold_tiles = np.zeros(n, bool)
        self.pack_s = np.zeros(len(self._sn), np.float32)      # snow on each of those tiles
        self.ground = own * PRECIP_GUESS * 0.5 / (1 - GROUND_KEEP)   # start at about its usual level
        self.quick = np.zeros(n)
        self.rain_in = np.zeros(n)
        self.melt_in = np.zeros(n)
        self.flow = self.area * PRECIP_GUESS
        self.mean = self.flow.copy()
        self.share = np.ones(n)                                # today's flow / normal flow
        self.fill = np.ones(n, np.float32)                     # 0 dry .. 1 full, per river tile
        self.wet = np.ones((h, w), np.float32)
        self.dry = np.zeros((h, w), bool)
        self.melt = 0.0                                        # today's mountain melt (for floods)
        self.version = 0                                       # bumps when the water visibly changes
        self.dry_share = 0.0                                   # share of river tiles gone dry
        self.low_share = 0.0                                   # share running low (or dry)
        self._shown = self.fill.copy()
        self._banks(t)

    # --- setup ---

    @staticmethod
    def _network(kind, river, index, elev):
        """Per river tile, the river tile it runs into (-1 at its mouth: a lake, the sea or the
        map's edge), found by walking up the rivers from their mouths."""
        from collections import deque
        h, w = kind.shape
        dist = np.full((h, w), -1, np.int32)
        q = deque()
        steps = ((1, 0), (-1, 0), (0, 1), (0, -1))
        for y, x in np.argwhere(river):
            mouth = x in (0, w - 1) or y in (0, h - 1)
            for dx, dy in steps:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and kind[ny, nx] == LAKE:
                    mouth = True
            if mouth:
                dist[y, x] = 0
                q.append((x, y))
        while True:
            while q:
                x, y = q.popleft()
                for dx, dy in steps:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and river[ny, nx] and dist[ny, nx] < 0:
                        dist[ny, nx] = dist[y, x] + 1
                        q.append((nx, ny))
            left = np.argwhere(river & (dist < 0))             # a river ending in a dip: its lowest tile
            if not len(left):
                break
            y, x = left[np.argmin(elev[left[:, 0], left[:, 1]])]
            dist[y, x] = 0
            q.append((x, y))
        down = np.full(int(river.sum()), -1, np.int64)
        for y, x in np.argwhere(river):
            d = dist[y, x]
            if d == 0:
                continue
            for dx, dy in steps:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and 0 <= dist[ny, nx] < d:
                    down[index[y * w + x]] = index[ny * w + nx]
                    break
        return down

    @staticmethod
    def _catchments(kind, index, elev):
        """Flat array: the river tile each tile drains into (-1: a lake or the sea, -2: none).
        Spreads out from the water uphill (or level) only, so a ridge splits two catchments;
        whatever is left (hollows) then joins its nearest water."""
        h, w = kind.shape
        label = np.full((h, w), -2, np.int64)
        label[kind == LAKE] = -1
        rv = kind == RIVER
        label[rv] = index.reshape(h, w)[rv]
        e = elev.astype(np.int16)
        for uphill in (True, False):
            for _ in range(CATCH_REACH):
                grew = False
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    src = np.full((h, w), -2, np.int64)
                    se = np.zeros((h, w), np.int16)
                    ys = slice(max(0, -dy), h - max(0, dy))
                    yd = slice(max(0, dy), h - max(0, -dy))
                    xs = slice(max(0, -dx), w - max(0, dx))
                    xd = slice(max(0, dx), w - max(0, -dx))
                    src[yd, xd] = label[ys, xs]
                    se[yd, xd] = e[ys, xs]
                    take = (label == -2) & (src != -2)
                    if uphill:
                        take &= e >= se
                    if take.any():
                        label[take] = src[take]
                        grew = True
                if not grew:
                    break
        out = label.ravel()
        out[rv.ravel()] = -2                                   # river tiles themselves count via +1
        return out

    def _banks(self, t):
        """Which river each nearby land tile gets its dampness from, and how much of the moisture
        map that is: the part a lake (or the sea) nearby wouldn't give anyway."""
        h, w = self.h, self.w
        kind = t.kind
        land = kind != LAKE
        near = np.full((h, w), -1, np.int64)
        rv = kind == RIVER
        near[rv] = np.arange(self.n)                         # (row-major, the same order as self.tiles)
        dr = np.where(rv, 0, 999).astype(np.int32)
        dl = np.where(kind == LAKE, 0, 999).astype(np.int32)
        for step in range(1, BANK_REACH + 1):
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ys = slice(max(0, -dy), h - max(0, dy))
                yd = slice(max(0, dy), h - max(0, -dy))
                xs = slice(max(0, -dx), w - max(0, dx))
                xd = slice(max(0, dx), w - max(0, -dx))
                src_d, src_n, src_l = np.full((h, w), 999, np.int32), np.full((h, w), -1, np.int64), np.full((h, w), 999, np.int32)
                src_d[yd, xd], src_n[yd, xd], src_l[yd, xd] = dr[ys, xs], near[ys, xs], dl[ys, xs]
                take = (src_d + 1 < dr) & land
                dr = np.where(take, src_d + 1, dr)
                near = np.where(take, src_n, near)
                dl = np.minimum(dl, src_l + 1)
        share = 0.55 * (np.exp(-dr / 6.0) - np.exp(-dl / 6.0))
        on = (near >= 0) & (share > 0.005) & land & ~rv
        self._bank_tiles = np.flatnonzero(on.ravel())
        self._bank_river = near.ravel()[self._bank_tiles]
        self._bank_share = share.ravel()[self._bank_tiles].astype(np.float32)
        self._soil_fill = np.ones(self.n, np.float32)      # the banks' slow memory of the river
        self.bank_loss = np.zeros((h, w), np.float32)
        self.bank_version = 0
        self.bank_changed = np.zeros(0, np.int64)
        self._bank_shown = np.zeros(len(self._bank_tiles), np.float32)

    def _update_banks(self):
        self._soil_fill += (self.fill - self._soil_fill) / BANK_LAG
        loss = self._bank_share * (1 - BANK_KEEP) * (1 - self._soil_fill[self._bank_river])
        moved = np.abs(loss - self._bank_shown) > 0.01
        if moved.sum() > 20:                                   # (redone only when it has changed a bit)
            self._bank_shown = np.where(moved, loss, self._bank_shown).astype(np.float32)
            self.bank_changed = self._bank_tiles[moved]        # flat tiles whose dampness changed
            self.bank_loss.ravel()[self.bank_changed] = self._bank_shown[moved]
            self.bank_version += 1

    def _segments(self):
        """Split the network into stretches between junctions, so sums down the rivers are a
        running total along each stretch plus what flows in at its top (fast: one cumsum)."""
        n, down = self.n, self.down
        indeg = np.bincount(down[down >= 0], minlength=n)
        heads = np.flatnonzero(indeg != 1)
        segs, seg_of = [], np.full(n, -1, np.int64)
        for hd in heads.tolist():
            seg = [hd]
            cur = int(down[hd])
            while cur >= 0 and indeg[cur] == 1:
                seg.append(cur)
                cur = int(down[cur])
            seg_of[seg] = len(segs)
            segs.append(seg)
        for i in np.flatnonzero(seg_of < 0).tolist():      # (a loop with no head: its own stretch)
            seg_of[i] = len(segs)
            segs.append([i])
        S = len(segs)
        last = np.array([sg[-1] for sg in segs], np.int64)
        nxt = down[last]
        seg_down = np.where(nxt >= 0, seg_of[np.maximum(nxt, 0)], -1)
        seg_down[seg_down == np.arange(S)] = -1
        # Upstream stretches first (Kahn's order on the stretch graph).
        indeg_s = np.bincount(seg_down[seg_down >= 0], minlength=S)
        order, ready = [], [s for s in range(S) if indeg_s[s] == 0]
        while ready:
            s = ready.pop()
            order.append(s)
            d = int(seg_down[s])
            if d >= 0:
                indeg_s[d] -= 1
                if indeg_s[d] == 0:
                    ready.append(d)
        order += [s for s in range(S) if s not in set(order)]
        self._perm = np.concatenate([np.array(sg, np.int64) for sg in segs]) if segs else np.zeros(0, np.int64)
        lens = np.array([len(sg) for sg in segs], np.int64)
        self._seg_end = np.cumsum(lens) - 1
        self._seg_start = self._seg_end - lens + 1
        self._seg_perm = np.repeat(np.arange(S), lens)
        self._seg_down = seg_down.tolist()
        self._seg_order = order

    def _accumulate(self, values):
        """Sum over every river tile upstream (itself included)."""
        if not self.n:
            return np.zeros(0)
        c = np.cumsum(values[self._perm])
        before = np.where(self._seg_start > 0, c[self._seg_start - 1], 0.0)
        local = c - before[self._seg_perm]
        total = local[self._seg_end].tolist()
        carry = [0.0] * len(total)
        sd = self._seg_down
        for s in self._seg_order:
            d = sd[s]
            if d >= 0:
                carry[d] += carry[s] + total[s]
        out = np.empty(self.n)
        out[self._perm] = local + np.array(carry)[self._seg_perm]
        return out

    # --- every day ---

    @staticmethod
    def _soak(temp):
        """Share of rain that reaches the rivers at this temperature (the rest evaporates)."""
        return np.clip(1.0 - temp / 14, 0.04, 1.0)

    def new_day(self, climate, day):
        off = climate.temp_offset(day + 0.5)
        precip = climate.rain_today
        temp = self._sn_temp + off
        cold = temp < SNOW_AT
        pack = self.pack_s
        if precip > 0:
            pack[cold] = np.minimum(SNOWFIELD, pack[cold] + precip)
        warm = ~cold & (pack > 0)
        melt = np.zeros_like(pack)
        if warm.any():
            melt[warm] = np.minimum(pack[warm], MELT_RATE * (temp[warm] - SNOW_AT))
            pack -= melt
        melt_in = np.bincount(self._sn_to, weights=melt, minlength=self.n)
        rain_in = np.zeros(self.n)
        if precip > 0:
            rain_in = np.bincount(self._sn_to, weights=np.where(cold, 0.0, precip * self._soak(temp)), minlength=self.n)
            rain_in += np.where(self._w_has, precip * self._w_count * self._soak(self._w_temp + off), 0)
        self.rain_in, self.melt_in = rain_in, melt_in            # (for water health: sim/water.py)
        self.ground = self.ground * GROUND_KEEP + melt_in * (1 - QUICK_MELT) + rain_in * (1 - QUICK_RAIN)
        self.quick = self.quick * QUICK_KEEP + melt_in * QUICK_MELT + rain_in * QUICK_RAIN
        out = self.ground * (1 - GROUND_KEEP) + self.quick * (1 - QUICK_KEEP)
        self.flow = self._accumulate(out)
        self.mean += (self.flow - self.mean) / MEAN_DAYS
        self.share = self.flow / np.maximum(self.mean, 1e-6)
        fill = np.clip((self.share - self.dry_at) / LOW_SPAN, 0, 1).astype(np.float32)
        t = self.terrain
        frozen = t.temperature.ravel()[self.tiles] + off < 0
        self.fill = np.where(frozen, np.maximum(fill, self.fill), fill)   # under the ice it keeps
        self.melt = float(melt.sum()) / max(1, len(self._sn)) * MELT_FLOOD

        wet = np.ones(self.h * self.w, np.float32)
        wet[self.tiles] = self.fill
        self.wet = wet.reshape(self.h, self.w)
        self.dry = self.wet <= 0.0
        self.dry_share = float((self.fill <= 0).mean()) if self.n else 0.0
        self.low_share = float((self.fill < 0.5).mean()) if self.n else 0.0
        if self.n and np.abs(self.fill - self._shown).max() > 0.08:
            self._shown = self.fill.copy()
            self.version += 1
        self._update_banks()

    @property
    def pack(self):
        """Snow on every tile, as a map (for looking at; the sim keeps only the snowy tiles)."""
        out = np.zeros(self.h * self.w, np.float32)
        out[self._sn] = self.pack_s
        return out.reshape(self.h, self.w)

    # --- questions ---

    def flow_name(self, tx, ty):
        """How a river tile looks today, for the inspector."""
        f = float(self.wet[ty, tx])
        if f <= 0:
            return "Dry riverbed"
        if f < 0.5:
            return "River (running low)"
        return None

    def bed_dryness(self):
        """Per tile, how dry the drawn river is (0 full .. 1 dry): the river tiles' own, spread
        onto the tiles beside them too, since the drawn river is a bit wider than its tiles."""
        d = 1 - self.wet
        river = self.terrain.kind == RIVER
        out = np.where(river, d, 0).astype(np.float32)
        h, w = d.shape
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            src = np.zeros_like(out)
            ys = slice(max(0, -dy), h - max(0, dy))
            yd = slice(max(0, dy), h - max(0, -dy))
            xs = slice(max(0, -dx), w - max(0, dx))
            xd = slice(max(0, dx), w - max(0, -dx))
            src[yd, xd] = np.where(river, d, 0)[ys, xs]
            out = np.where(river, out, np.maximum(out, src))
        return out

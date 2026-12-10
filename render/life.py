"""Small moving things that keep the world feeling alive, all cheap and drawn live each frame:

  water     - glints that twinkle on lakes (faster on rivers), gone when the water freezes;
              now and then a ring spreads where a fish rises.
  wading    - ripple rings and a few splashing drops around your feet in shallow water.
  rain      - little rings popping all over the water while it rains.
  rivers    - glints that slide downstream, so you can see which way the water flows.
  shimmer   - in a breeze, leaves on broadleaf crowns flip their pale undersides for a moment.
  air       - butterflies around flowers on warm days, leaves drifting down from trees that are
              turning in autumn, and fireflies blinking over damp meadows on summer nights.
  insects   - midges dancing in little clouds over the water at dusk (lit up gold against the
              low sun; the fish rise to them more often then), and dragonflies darting and
              hovering over the water on warm sunny days.
  surf      - on the seashore, waves roll in, break white, run up the beach and slide back;
              the tide moves the waterline, covering the strand and the tide pools at high
              tide and baring wet sand and rock at low tide.
  mist      - on calm, cool mornings soft mist lies on the lakes and rivers around sunrise and
              burns off as the sun climbs.

None of it touches the simulation. Positions are in art pixels (like the baked layers), so the
water effects are painted on the art-resolution canvas under the plants, and the flying things
are drawn on the screen on top.
"""
import math
import random

import numpy as np
import pygame

import config
from render.iso import PAGE, SUB, hash01
from sim.weather import CLEAR, CLOUDY, FOG

GLINT = (226, 240, 252)
RING = (196, 222, 240)
SCAN_EVERY = 2.5             # seconds between looks around for flowers and turning trees
MAX_BUTTERFLIES = 7
MAX_LEAVES = 40
MAX_FIREFLIES = 30
MAX_RINGS = 240
MAX_SWARMS = 7
MAX_FROGS = 6
FROG = (70, 104, 52)
FROG_THROAT = (232, 230, 196)
MAX_DRAGONFLIES = 3
DRAGONFLY_COLORS = [(64, 128, 206), (70, 160, 120), (196, 62, 40)]
MAX_MIST = 80
MIST = (226, 230, 232)
MAX_SHIMMER = 140
RIVER_SLIDE = 6              # art pixels a river glint slides downstream while it shows
PALE_LEAF = (226, 236, 204)  # the underside of a leaf, catching the light
WAVE_PERIOD = 7.0            # seconds from one wave to the next
WAVE_FROM = 2.6              # tiles out to sea where a wave starts to show
FOAM = (240, 246, 246)
FOAM_DIM = (200, 222, 226)
SEA_COVER = (78, 140, 168)   # the sea over the strand at high tide
WET_ROCK = (70, 68, 66)
BARE_SAND = (150, 136, 106)  # sand the tide has just left
BUTTERFLY_COLORS = [(246, 244, 236), (246, 214, 80), (236, 150, 60), (180, 200, 250)]


def _touching(mask):
    out = np.zeros_like(mask)
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out & ~mask


def shade_px(color, f):
    return tuple(max(0, min(255, int(c * f))) for c in color)


class Life:
    def __init__(self, renderer):
        self.r = renderer
        self.rng = random.Random(renderer.world.seed + 99)
        self._flow = self._downstream(renderer.iso.terrain)
        self._shore_field = self._shore_distance(renderer)
        self._wp = {}                # page -> its water points
        self._ver = -1
        self._blocks, self._fblocks, self._sblocks = {}, {}, {}
        self.sx = self.sy = self.sd = self.sph = self.shash = np.zeros(0, np.float32)
        self.srock = np.zeros(0, bool)
        self.gx = self.gy = self.phase = self.speed = self.freeze = self.fdx = self.fdy = np.zeros(0, np.float32)
        self.is_river = np.zeros(0, bool)
        self.fx = self.fy = self.ftile = self.fphase = np.zeros(0, np.float32)
        self.rings = []              # [x, y, start, duration, size]
        self.drops = []              # [x, y, vx, vy, life]: splashes
        self.butterflies = []        # [home x, home y, phase, speed, color, start]
        self.leaves = []             # [x, y, ground y, vx, phase, color, landed time or None]
        self.fireflies = []          # [x, y, phase, drift x, drift y, start]
        self.flowers, self.trees, self.meadow = [], [], []
        self.crowns = []             # [(x, y, light color)]: leafy crown pixels in view
        self.shimmer = []            # [x, y, color, start, duration]
        self.swarms = []             # [x, y, start, count, seed]: midges at dusk
        self.dragonflies = []        # [x, y, target x, target y, hover until, color, start]
        self.mist = []               # [x, y, start, life, width, drift]
        self.frogs = []              # [x, y, start, next call, rippled]: on good lakes, spring evenings
        self.dusk = self.dawn = 0.0  # 0..1: how close it is to sunset / sunrise
        self.mist_amount = 0.0
        self._crown_px = {}          # id(art) -> leafy pixel offsets
        self._scanned = -99.0
        self._step = 0.0

    # --- water ---

    def _page_points(self, key):
        """A sprinkling of water pixels in one page of the map that can glint (and points that
        glint on floodwater when their tile is flooded), as arrays."""
        iso = self.r.iso
        pg = iso.page(key)
        x0, y0 = key[0] * PAGE, key[1] * PAGE
        n_x = iso.world.width * SUB
        has = pg.index >= 0
        safe = np.maximum(pg.index, 0)
        row, col = safe // n_x, safe % n_x
        lake, river = iso.is_lake[row, col], iso.is_river[row, col]
        water = has & (lake | river)
        yy, xx = np.mgrid[0:PAGE, 0:PAGE]
        pix = (yy + y0) * 65536 + (xx + x0)
        deep = iso.depth[row, col] > 1.5               # (open water: fewer, so a big sea isn't a blizzard)
        ys, xs = np.nonzero(water & (hash01(pix, 21) < np.where(deep, 0.035, 0.1)))
        ty, tx = row[ys, xs] // SUB, col[ys, xs] // SUB
        is_river = river[ys, xs]
        h = hash01(pix[ys, xs], 22)
        out = {"gx": (xs + x0).astype(np.int32), "gy": (ys + y0).astype(np.int32),
               "phase": hash01(pix[ys, xs], 23),
               "speed": np.where(is_river, 0.5 + 0.4 * h, 0.12 + 0.18 * h).astype(np.float32),
               "freeze": iso.sample_temps()[row[ys, xs], col[ys, xs]].astype(np.float32),   # ice below -2 C
               "is_river": is_river,
               "wtile": (ty * iso.world.width + tx).astype(np.int32)}
        # Which way each river glint slides: downstream, on screen (not off the water).
        ddx, ddy = self._flow[0][ty, tx], self._flow[1][ty, tx]
        sx, sy = (ddx - ddy) * config.TILE_W / 2, (ddx + ddy) * config.TILE_H / 2
        n = np.maximum(1e-6, np.hypot(sx, sy))
        fdx, fdy = np.where(n > 1e-3, sx / n, 0), np.where(n > 1e-3, sy / n, 0)
        ex = np.rint(xs + fdx * RIVER_SLIDE).astype(np.int64)
        ey = np.rint(ys + fdy * RIVER_SLIDE).astype(np.int64)
        inside = (ex >= 0) & (ex < PAGE) & (ey >= 0) & (ey < PAGE)
        end_ok = ~inside | water[np.clip(ey, 0, PAGE - 1), np.clip(ex, 0, PAGE - 1)]
        out["fdx"] = np.where(is_river & end_ok, fdx, 0).astype(np.float32)
        out["fdy"] = np.where(is_river & end_ok, fdy, 0).astype(np.float32)
        plain = self.r.world.floods.plain.ravel()
        tiles = pg.tiles
        fys, fxs = np.nonzero((tiles >= 0) & plain[np.maximum(tiles, 0)] & (hash01(pix, 24) < 0.06))
        out["fx"], out["fy"] = (fxs + x0).astype(np.int32), (fys + y0).astype(np.int32)
        out["ftile"] = tiles[fys, fxs]
        out["fphase"] = hash01(pix[fys, fxs], 25)
        out.update(self._surf_points(pg, x0, y0, pix, row, col, has))
        return out

    def _shore_distance(self, renderer):
        """Per sample: tiles out to sea from the shoreline (negative: up the beach), near the
        sea only (None if there's no sea)."""
        world = renderer.world
        shore = getattr(world, "shore", None)
        t = renderer.iso.terrain
        if shore is None or not shore.has_sea:
            return None
        sea, land = t.sea, ~t.is_water
        field = np.where(sea, 3.5, -3.0).astype(np.float32)
        ring = sea & _touching(land)
        out = sea & ~ring
        field[ring] = 0.5
        for d in (1.5, 2.5):                                # a few tiles out to sea
            ring = out & _touching(~out)
            field[ring] = d
            out &= ~ring
        near = land & (t.sea_dist <= 3)
        field[near] = -(t.sea_dist[near] - 0.5)
        rocky = shore.rock | (sea & _touching(shore.rock))
        return t.upsample(field, SUB).astype(np.float16), np.repeat(np.repeat(rocky, SUB, 0), SUB, 1)

    def _surf_points(self, pg, x0, y0, pix, row, col, has):
        """The page's pixels near the sea's edge, where waves break and the tide comes and goes."""
        empty = {"sx": np.zeros(0, np.int32), "sy": np.zeros(0, np.int32), "sd": np.zeros(0, np.float32),
                 "sph": np.zeros(0, np.float32), "shash": np.zeros(0, np.float32), "srock": np.zeros(0, bool)}
        if self._shore_field is None:
            return empty
        field, rocky = self._shore_field
        sd = field[row, col].astype(np.float32)
        ys, xs = np.nonzero(has & (sd > -1.6) & (sd < WAVE_FROM + 1.2))
        if not len(ys):
            return empty
        r, c = row[ys, xs], col[ys, xs]
        tx, ty = c / SUB, r / SUB
        # Waves reach the shore a little unevenly along it.
        ph = 0.12 * np.sin(tx * 0.23) + 0.1 * np.sin(ty * 0.19 + 1.3) + 0.05 * np.sin((tx + ty) * 0.7)
        return {"sx": (xs + x0).astype(np.int32), "sy": (ys + y0).astype(np.int32), "sd": sd[ys, xs],
                "sph": ph.astype(np.float32), "shash": hash01(pix[ys, xs], 26), "srock": rocky[r, c]}

    def _keep_up(self):
        """Join the points of the loaded pages into flat arrays (when the loaded pages change)."""
        r = self.r
        if self._ver == r.loaded_version:
            return
        self._ver = r.loaded_version
        for k in [k for k in self._wp if k not in r.loaded]:
            del self._wp[k]
        keys = sorted(r.loaded)
        parts = []
        for k in keys:
            pts = self._wp.get(k)
            if pts is None:
                pts = self._wp[k] = self._page_points(k)
            parts.append(pts)
        self._blocks, self._fblocks, self._sblocks = {}, {}, {}
        n = nf = ns = 0
        for k, pts in zip(keys, parts):
            m, mf, ms = len(pts["gx"]), len(pts["fx"]), len(pts["sx"])
            self._blocks[k], self._fblocks[k], self._sblocks[k] = (n, n + m), (nf, nf + mf), (ns, ns + ms)
            n, nf, ns = n + m, nf + mf, ns + ms
        for name in ("gx", "gy", "phase", "speed", "freeze", "is_river", "wtile", "fdx", "fdy", "fx", "fy", "ftile", "fphase",
                     "sx", "sy", "sd", "sph", "shash", "srock"):
            arrs = [pts[name] for pts in parts]
            setattr(self, name, np.concatenate(arrs) if arrs else np.zeros(0, np.float32))

    @staticmethod
    def _downstream(terrain):
        """Per tile, the step (dx, dy) toward where its river runs out (a lake or the map's edge),
        found by walking up the rivers from their mouths. (0, 0) away from rivers. Tiles beside a
        river take its direction too, since the drawn river is a bit wider than its tiles."""
        from collections import deque
        from sim.terrain import LAKE, RIVER
        kind = terrain.kind
        h, w = kind.shape
        river = kind == RIVER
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
        elev = terrain.elevation
        while True:
            while q:
                x, y = q.popleft()
                for dx, dy in steps:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and river[ny, nx] and dist[ny, nx] < 0:
                        dist[ny, nx] = dist[y, x] + 1
                        q.append((nx, ny))
            # A river that ends in a dip has no mouth: it runs toward its lowest tile.
            left = np.argwhere(river & (dist < 0))
            if not len(left):
                break
            y, x = left[np.argmin(elev[left[:, 0], left[:, 1]])]
            dist[y, x] = 0
            q.append((x, y))
        ddx, ddy = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        for y, x in np.argwhere(dist >= 0):
            d = dist[y, x]
            best = None
            for dx, dy in steps:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    if d == 0:
                        best = (dx, dy)                  # off the edge of the map
                    continue
                if kind[ny, nx] == LAKE and d == 0:
                    best = (dx, dy)
                elif 0 <= dist[ny, nx] < d:
                    best = (dx, dy)
            if best:
                ddx[y, x], ddy[y, x] = best
        on = river & ((ddx != 0) | (ddy != 0))
        bx_, by_ = ddx.copy(), ddy.copy()
        for dx, dy in steps:                             # the banks of the drawn river
            src = np.zeros_like(on)
            sx_, sy_ = np.zeros_like(ddx), np.zeros_like(ddy)
            ys_ = slice(max(0, dy), h + min(0, dy))
            xs_ = slice(max(0, dx), w + min(0, dx))
            yd = slice(max(0, -dy), h + min(0, -dy))
            xd = slice(max(0, -dx), w + min(0, -dx))
            src[yd, xd] = on[ys_, xs_]
            sx_[yd, xd], sy_[yd, xd] = ddx[ys_, xs_], ddy[ys_, xs_]
            take = ~river & src & (bx_ == 0) & (by_ == 0)
            bx_[take], by_[take] = sx_[take], sy_[take]
        return bx_, by_

    @staticmethod
    def _group(block):
        """Sorted block numbers -> {block: (start, end)} of the run of points in it."""
        out = {}
        if len(block):
            starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
            ends = np.r_[starts[1:], len(block)]
            for s, e in zip(starts, ends):
                out[int(block[s])] = (s, e)
        return out

    def _visible(self, src, blocks=None):
        """Indices of the water points (or flood points) in the pages a rectangle overlaps."""
        self._keep_up()
        blocks = self._blocks if blocks is None else blocks
        parts = []
        for by in range(max(0, src.top // PAGE), src.bottom // PAGE + 1):
            for bx in range(max(0, src.left // PAGE), src.right // PAGE + 1):
                hit = blocks.get((bx, by))
                if hit and hit[1] > hit[0]:
                    parts.append(np.arange(*hit))
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)

    def draw_surf(self, canvas, src, now, tide):
        """The sea's edge: the tide's waterline and the waves breaking on it (tide 0..1)."""
        if self._shore_field is None:
            return
        sel = self._visible(src, self._sblocks)
        if not len(sel):
            return
        x = self.sx[sel] - src.left
        y = self.sy[sel] - src.top
        cw, ch = canvas.get_size()
        ok = (x >= 0) & (x < cw) & (y >= 0) & (y < ch)
        sel, x, y = sel[ok], x[ok], y[ok]
        sd, hsh, rock = self.sd[sel], self.shash[sel], self.srock[sel]
        water = 1.0 - 2.0 * tide                          # the waterline: a tile up the beach at high tide
        u = (now / WAVE_PERIOD + self.sph[sel]) % 1.0
        # Where the wave's edge is: rolling in, running up the beach, sliding back.
        front = np.where(u < 0.65, water + WAVE_FROM * (1 - u / 0.65),
                         np.where(u < 0.8, water - 0.7 * (u - 0.65) / 0.15, water - 0.7 * (1 - (u - 0.8) / 0.2)))
        px = pygame.surfarray.pixels3d(canvas)
        try:
            cur = px[x, y].astype(np.int16)
            covered = (sd < 0) & (sd > water)                 # high tide: sea over the strand
            bare = (sd >= 0) & (sd < water)                   # low tide: wet sand and rock out of the water
            out = cur.copy()
            out[covered] = (cur[covered] * 0.35 + np.array(SEA_COVER) * 0.65).astype(np.int16)
            bared = np.where(rock[bare, None], np.array(WET_ROCK), np.array(BARE_SAND))
            out[bare] = (cur[bare] * 0.2 + bared * 0.8).astype(np.int16)
            out[bare & (hsh < 0.12)] = np.minimum(255, out[bare & (hsh < 0.12)] + 22)   # a sheen of water
            near = np.clip(1 - (front - water) / WAVE_FROM, 0, 1)    # 0 far out .. 1 at the shore
            crest = (np.abs(sd - front) < 0.08 + 0.1 * near) & (u < 0.65) & (hsh < 0.45 + 0.55 * near)
            behind = (sd > front) & (sd < front + 0.15 + 0.45 * near) & (u < 0.65) & (hsh < 0.15 + 0.45 * near)
            run = (u >= 0.65) & (sd < water) & (sd > front) & (hsh < np.where(u < 0.8, 0.75, 0.4))
            edge = (u >= 0.65) & (np.abs(sd - front) < 0.07)
            out[behind | (run & ~edge)] = FOAM_DIM
            out[crest | edge] = FOAM
            px[x, y] = out.astype(np.uint8)
        finally:
            del px

    def draw_water(self, canvas, src, now, snow_offset):
        """Glints and rings on the water, painted on the art-resolution canvas."""
        sel = self._visible(src)
        if len(sel):
            sel = sel[self.freeze[sel] + snow_offset > -1.5]               # not on ice
            wet = self.r.world.rivers.wet.ravel()
            sel = sel[~self.is_river[sel] | (wet[self.wtile[sel]] > self.phase[sel] * 0.6 + 0.1)]   # nor dry beds
            t = (now * self.speed[sel] + self.phase[sel]) % 1.0
            flows = (self.fdx[sel] != 0) | (self.fdy[sel] != 0)
            lit = t < np.where(flows, 0.3, 0.1)              # river glints show longer, sliding along
            sel, t, flows = sel[lit], t[lit], flows[lit]
            slide = np.where(flows, t / 0.3 * RIVER_SLIDE, 0)
            x = np.rint(self.gx[sel] + self.fdx[sel] * slide).astype(np.int32) - src.left
            y = np.rint(self.gy[sel] + self.fdy[sel] * slide).astype(np.int32) - src.top
            bright = np.where(flows, (t > 0.05) & (t < 0.22), t < 0.06)
            for px, py, b in zip(x.tolist(), y.tolist(), bright.tolist()):
                canvas.fill(GLINT if b else RING, (px, py, 2 if b else 1, 1))
        floods = self.r.world.floods
        if floods.flooded.any():                                           # glints on floodwater
            sel = self._visible(src, self._fblocks)
            if len(sel):
                sel = sel[floods.flooded.ravel()[self.ftile[sel]]]
                t = (now * 0.2 + self.fphase[sel]) % 1.0
                lit = t < 0.08
                for px, py in zip((self.fx[sel][lit] - src.left).tolist(), (self.fy[sel][lit] - src.top).tolist()):
                    canvas.fill(RING, (px, py, 2, 1))
        alive = []
        for ring in self.rings:
            x, y, start, dur, size = ring
            age = (now - start) / dur
            if age >= 1:
                continue
            alive.append(ring)
            r = 1 + size * age
            color = RING if age < 0.6 else GLINT
            if age < 0.85:
                pygame.draw.ellipse(canvas, color, (x - r - src.left, y - r / 2 - src.top, 2 * r, r), 1)
        self.rings = alive
        for fx, fy, start, call, _ in self.frogs:                             # frogs at the water's edge
            x, y = fx - src.left, fy - src.top
            canvas.fill(FROG, (x - 1, y, 3, 1))
            canvas.fill(shade_px(FROG, 0.7), (x - 1, y + 1, 3, 1))
            canvas.fill((30, 30, 24), (x - 1, y - 1, 1, 1))
            canvas.fill((30, 30, 24), (x + 1, y - 1, 1, 1))
            if 0 < now - call < 0.5 and int((now - call) * 8) % 2 == 0:   # calling: the throat puffs out
                canvas.fill(FROG_THROAT, (x - 1, y + 1, 3, 2))

    # --- per frame ---

    def update(self, dt, now, world, player, cam, daylight, night, weather_ok):
        r = self.r
        iso = r.iso
        view = pygame.Rect(int(cam.left), int(cam.top), int(config.WINDOW_W / cam.zoom), int(config.WINDOW_H / cam.zoom))
        # Sunrise and sunset: when the midges dance and the mist lies on the water.
        length = world.climate.day_length(world.time)
        tod = world.time % 1.0
        rise, set_ = 0.5 - length / 2, 0.5 + length / 2
        self.dusk = max(0.0, 1 - abs(tod - (set_ - 0.01)) / 0.05) * r.atmosphere.daynight
        self.dawn = max(0.0, 1 - abs(tod - (rise + 0.015)) / 0.06) * r.atmosphere.daynight
        warm = world.temperature_now(*player.tile) if world.in_bounds(*player.tile) else 10
        calm = r.wind < 0.5 and weather_ok
        self._update_insects(dt, now, view, warm, calm, daylight)
        self._update_mist(dt, now, view, warm, world)
        self._update_frogs(dt, now, view, warm, world, tod, set_)
        # A fish rising now and then on the lakes in view (more at dusk, after the midges).
        if self.rng.random() < dt * (0.5 + 2.5 * min(1, len(self.swarms) / 3)):
            sel = self._visible(view)
            if len(sel):
                k = int(sel[self.rng.randrange(len(sel))])
                fish = (float(world.water.life.ravel()[self.wtile[k]]) - 0.35) / 0.5   # fewer in poor water
                if not self.is_river[k] and self.freeze[k] + (r._snow_offset or 0.0) > -1.5 and self.rng.random() < fish:
                    self.rings.append([int(self.gx[k]), int(self.gy[k]), now, 1.8, 6])
        # Rain: little rings popping up all over the water in view.
        rain = r.atmosphere.rain * r.atmosphere.weather_shows
        if rain > 0.05 and len(self.rings) < MAX_RINGS:
            sel = self._visible(view)
            if len(sel):
                for _ in range(min(16, int(rain * dt * 220 + self.rng.random()))):
                    k = int(sel[self.rng.randrange(len(sel))])
                    if self.freeze[k] + (r._snow_offset or 0.0) > -1.5:
                        self.rings.append([int(self.gx[k]) + self.rng.randint(-3, 3),
                                           int(self.gy[k]) + self.rng.randint(-2, 2), now,
                                           self.rng.uniform(0.5, 0.8), self.rng.choice((3, 4, 4))])
        # Wind: leaves flip their pale undersides on the broadleaf crowns, more in the gusts.
        if r.wind > 0.2 and self.crowns:
            rate = len(self.crowns) * 0.35 * (r.wind - 0.2) * (1 + 1.5 * r.wind)
            for _ in range(min(30, int(rate * dt + self.rng.random()))):
                if len(self.shimmer) >= MAX_SHIMMER:
                    break
                x, y, color = self.rng.choice(self.crowns)
                self.shimmer.append([x, y, color, now, self.rng.uniform(0.12, 0.35)])
        self.shimmer = [s for s in self.shimmer if now - s[3] < s[4]]
        # Wading: ripples and splashes around your feet.
        tx, ty = player.tile
        if player.moving and world.in_bounds(tx, ty) and world.is_wet(tx, ty) and not world.on_stones(tx, ty):
            self._step += dt
            if self._step > 0.28:
                self._step = 0.0
                fx, fy = iso.world_to_pixel(player.x, player.y, player.z)
                self.rings.append([fx, fy, now, 1.0, 5])
                for _ in range(3):
                    self.drops.append([fx + self.rng.uniform(-2, 2), fy - 1, self.rng.uniform(-8, 8),
                                       -self.rng.uniform(14, 24), 0.5])
        for d in self.drops:
            d[0] += d[2] * dt
            d[1] += d[3] * dt
            d[3] += 70 * dt
            d[4] -= dt
        self.drops = [d for d in self.drops if d[4] > 0]

        # Look around now and then: flowers in bloom, trees turning, damp meadow.
        if now - self._scanned > SCAN_EVERY:
            self._scanned = now
            self._scan(world, view.inflate(30, 30))

        warm = world.temperature_now(*player.tile) if world.in_bounds(*player.tile) else 10
        # Butterflies: warm, dry days, around flowers.
        want = 0
        if daylight > 0.6 and warm > 13 and weather_ok and r.wind < 0.6 and self.flowers:   # not in a gale
            want = min(MAX_BUTTERFLIES, 1 + len(self.flowers) // 10)
        if len(self.butterflies) < want and self.rng.random() < dt * 0.8:
            hx, hy = self.rng.choice(self.flowers)
            self.butterflies.append([hx, hy - 4, self.rng.uniform(0, 6.3), self.rng.uniform(0.5, 1.0),
                                     self.rng.choice(BUTTERFLY_COLORS), now])
        if len(self.butterflies) > want and self.rng.random() < dt * 0.5:
            self.butterflies.pop(0)
        # Falling leaves from turning trees.
        if self.trees and len(self.leaves) < MAX_LEAVES and self.rng.random() < dt * min(6, len(self.trees) * 0.4):
            rect, ground, color = self.rng.choice(self.trees)
            x = self.rng.uniform(rect.left + rect.w * 0.2, rect.right - rect.w * 0.2)
            y = self.rng.uniform(rect.top + rect.h * 0.1, rect.top + rect.h * 0.5)
            self.leaves.append([x, y, ground + self.rng.uniform(-2, 2), self.rng.uniform(1, 4),
                                self.rng.uniform(0, 6.3), color, None])
        for leaf in self.leaves:
            if leaf[6] is None:
                leaf[1] += 7 * dt
                leaf[0] += (leaf[3] + 6 * math.sin(now * 2.2 + leaf[4]) + 30 * r.wind * r.wind_x) * dt
                if leaf[1] >= leaf[2]:
                    leaf[6] = now
        self.leaves = [l for l in self.leaves if l[6] is None or now - l[6] < 3]
        # Fireflies: summer nights over damp meadows.
        want = MAX_FIREFLIES if night > 0.6 and warm > 15 and weather_ok and self.meadow else 0
        if len(self.fireflies) < want and self.rng.random() < dt * 4:
            x, y = self.rng.choice(self.meadow)
            self.fireflies.append([x, y - self.rng.uniform(2, 8), self.rng.uniform(0, 6.3),
                                   self.rng.uniform(-2, 2), self.rng.uniform(-1, 1), now])
        if len(self.fireflies) > want and self.rng.random() < dt * 6:
            self.fireflies.pop(0)
        for f in self.fireflies:
            f[0] += (f[3] + 2 * math.sin(now * 0.7 + f[2])) * dt
            f[1] += (f[4] + 1.5 * math.cos(now * 0.9 + f[2])) * dt

    def _update_frogs(self, dt, now, view, warm, world, tod, set_):
        """Frogs calling from the lakes on spring and early-summer evenings, more in good water."""
        phase = world.climate.phase(world.time)
        evening = set_ - 0.03 < tod < set_ + 0.2
        want = MAX_FROGS if evening and 0.08 < phase < 0.45 and warm > 7 else 0
        if len(self.frogs) < want and self.rng.random() < dt * 0.6:
            spot = self._water_spot(view, rivers=False, healthy=True)
            if spot:
                self.frogs.append([spot[0], spot[1], now, now + self.rng.uniform(0.5, 3), False])
        if len(self.frogs) > want and self.rng.random() < dt * 0.8:
            self.frogs.pop(0)
        for f in self.frogs:
            if now >= f[3] and not f[4]:                 # a call starts: a ripple spreads out
                f[4] = True
                if len(self.rings) < MAX_RINGS:
                    self.rings.append([f[0], f[1] + 1, now, 0.9, 4])
            elif now - f[3] > 0.5:
                f[3], f[4] = now + self.rng.uniform(1.0, 4.0), False

    def _water_spot(self, view, rivers=True, healthy=False):
        """A random unfrozen water pixel in view, or None. healthy: favor good water (sim/water.py)."""
        sel = self._visible(view)
        if not len(sel):
            return None
        for _ in range(4):
            k = int(sel[self.rng.randrange(len(sel))])
            if self.freeze[k] + (self.r._snow_offset or 0.0) > -1.5 and (rivers or not self.is_river[k])                     and (not self.is_river[k] or self.r.world.rivers.wet.ravel()[self.wtile[k]] > 0.3)                     and (not healthy or self.rng.random() < self.r.world.water.life.ravel()[self.wtile[k]] * 1.3 - 0.2):
                return int(self.gx[k]), int(self.gy[k])
        return None

    def _update_insects(self, dt, now, view, warm, calm, daylight):
        # Midges over the water as the sun goes down.
        want = MAX_SWARMS if self.dusk > 0.15 and warm > 9 and calm else 0
        if len(self.swarms) < want and self.rng.random() < dt * 1.5:
            spot = self._water_spot(view)
            if spot:
                self.swarms.append([spot[0], spot[1] - self.rng.uniform(4, 9), now,
                                    self.rng.randint(10, 18), self.rng.random() * 100])
        if len(self.swarms) > want and self.rng.random() < dt * 0.7:
            self.swarms.pop(0)
        self.swarms = [s for s in self.swarms if view.inflate(60, 60).collidepoint(s[0], s[1])]
        # Dragonflies on warm, sunny days: dart to a spot over the water, hover, dart again.
        want = MAX_DRAGONFLIES if daylight > 0.7 and warm > 17 and calm else 0
        if len(self.dragonflies) < want and self.rng.random() < dt * 0.3:
            spot = self._water_spot(view, healthy=True)
            if spot:
                y = spot[1] - self.rng.uniform(5, 10)
                self.dragonflies.append([float(spot[0]), y, float(spot[0]), y, now,
                                         self.rng.choice(DRAGONFLY_COLORS), now])
        if len(self.dragonflies) > want and self.rng.random() < dt * 0.5:
            self.dragonflies.pop(0)
        for d in self.dragonflies:
            dx, dy = d[2] - d[0], d[3] - d[1]
            dist = math.hypot(dx, dy)
            if dist > 0.5:                                   # darting: fast and straight
                step = min(dist, 70 * dt)
                d[0] += dx / dist * step
                d[1] += dy / dist * step
            elif now > d[4]:                                 # done hovering: pick the next spot
                spot = self._water_spot(pygame.Rect(int(d[0]) - 30, int(d[1]) - 20, 60, 40))
                if spot:
                    d[2], d[3] = float(spot[0]), spot[1] - self.rng.uniform(5, 10)
                d[4] = now + self.rng.uniform(0.6, 2.5)

    def _update_mist(self, dt, now, view, warm, world):
        """Mist on the water on calm, cool mornings around sunrise (and a little at dusk in autumn)."""
        cool = 1.0 if warm < 16 else max(0.25, 1 - (warm - 16) / 12)   # (mornings are cooler than this)
        calm = max(0.0, 1 - self.r.wind / 0.5)
        clear = 1.0 if world.climate.weather in (CLEAR, CLOUDY, FOG) else 0.4
        amount = self.dawn * cool * calm * clear * self.r.atmosphere.weather_shows
        self.mist_amount = amount
        if amount > 0.05 and len(self.mist) < MAX_MIST * amount and self.rng.random() < dt * 40 * amount:
            spot = self._water_spot(view.inflate(80, 60))
            if spot:
                self.mist.append([float(spot[0]), float(spot[1]) - 1, now, self.rng.uniform(8, 16),
                                  self.rng.randint(16, 34), self.rng.uniform(-1.2, 1.2)])
        push = self.r.wind * self.r.wind_x * 6
        for m in self.mist:
            m[0] += (m[5] + push) * dt
        self.mist = [m for m in self.mist if now - m[2] < m[3]]

    def _leafy_pixels(self, art):
        """A few pixels in the upper part of a tree's crown (offsets from its top-left)."""
        key = id(art)
        hit = self._crown_px.get(key)
        if hit is None:
            if len(self._crown_px) > 1500:
                self._crown_px.clear()
            surf = art.upright
            b = surf.get_bounding_rect()
            hit = []
            for _ in range(40):
                x = self.rng.randrange(b.left, b.right) if b.w else 0
                y = self.rng.randrange(b.top, b.top + max(1, int(b.h * 0.6))) if b.h else 0
                if b.w and surf.get_at((x, y)).a > 200:
                    c = surf.get_at((x, y))
                    hit.append((x, y, (c.r, c.g, c.b)))
                    if len(hit) >= 10:
                        break
            self._crown_px[key] = hit
        return hit

    def _scan(self, world, rect):
        flowers, trees, meadow, crowns = [], [], [], []
        lifted = self.r.lifted
        for depth, obj, spot in self.r.objects_in(rect):
            sp = obj.species
            if sp is None:
                continue
            look = world.season_look(obj)
            if sp.flower_color and obj.stage == "mature" and sp.form in ("flower", "bush", "cushion", "emergent") \
                    and (look == "bloom" or (look == "green" and sp.bloom in ("summer", "spring"))) and not sp.fungus:
                flowers.append((spot[1], spot[2]))
            if sp.form == "tree" and look in ("green", "turning", "autumn") and obj.id not in lifted:
                art = spot[6]
                ox, oy = round(spot[1] - art.anchor[0]), round(spot[2] - art.anchor[1])
                for x, y, c in self._leafy_pixels(art):
                    crowns.append((ox + x, oy + y, tuple(int(a + (b - a) * 0.5) for a, b in zip(c, PALE_LEAF))))
            if sp.leaves == "deciduous" and look in ("turning", "autumn") and sp.form == "tree":
                trees.append((spot[8], spot[2], sp.fall_color or (170, 120, 60)))
            elif sp.form in ("grass", "sedge", "reed") and world.moisture[obj.y, obj.x] > 0.45:
                meadow.append((spot[1], spot[2]))
        self.flowers, self.trees, self.meadow, self.crowns = flowers, trees, meadow[::3], crowns

    # --- drawing on the screen ---

    def draw_air(self, screen, cam, now):
        """Splashes, butterflies and leaves (under the day/night tint)."""
        z, left, top = cam.zoom, cam.left, cam.top
        px = max(1, round(z))
        for x, y, *_ in self.drops:
            screen.fill(RING, ((x - left) * z, (y - top) * z, px, px))
        for x, y, color, start, dur in self.shimmer:
            screen.fill(color, ((x - left) * z, (y - top) * z, px, px))
        # Midges: tiny dark specks, lit gold when the low sun is behind them.
        gold = self.dusk > 0.4
        speck = (236, 214, 150) if gold else (44, 42, 38)
        for x, y, start, count, seed in self.swarms:
            fade = min(1.0, (now - start) / 2)
            for i in range(int(count * fade)):
                a = seed + i * 2.39
                mx = x + 3.5 * math.sin(now * (2.1 + i % 3) + a) + 1.5 * math.sin(now * 7.3 + a * 2)
                my = y + 2.5 * math.sin(now * (2.7 + i % 4) + a * 1.3) + math.sin(now * 9.1 + a)
                screen.fill(speck, ((mx - left) * z, (my - top) * z, px, px))
        for x, y, tx, ty, hover, color, start in self.dragonflies:
            sx, sy = (x - left) * z, (y - top) * z
            facing = 1 if tx >= x else -1
            screen.fill(color, (sx - (2 * px if facing > 0 else 0), sy, 3 * px, px))          # body
            wing = (210, 222, 230) if math.sin(now * 40 + start) > 0 else (170, 186, 196)
            screen.fill(wing, (sx - px, sy - px, px, px))
            screen.fill(wing, (sx + px * (0 if facing > 0 else 1) - px, sy - px, px, px))
            screen.fill(wing, (sx, sy - px, px, px))
        # Mist: soft flat wisps lying on the water.
        for x, y, start, life, width, drift in self.mist:
            k = (now - start) / life
            alpha = int(150 * self.mist_amount * min(1, k * 4) * min(1, (1 - k) * 3))
            if alpha < 4:
                continue
            img = self._wisp(width, alpha, px)
            screen.blit(img, ((x - left) * z - img.get_width() / 2, (y - top) * z - img.get_height() / 2))
        for leaf in self.leaves:
            x, y, _, _, phase, color, landed = leaf
            if landed is not None:
                fade = 1 - (now - landed) / 3
                color = tuple(int(c * (0.6 + 0.4 * fade)) for c in color)
            flat = landed is not None or math.sin(now * 5 + phase) > 0      # tumbling as it falls
            screen.fill(color, ((x - left) * z, (y - top) * z, px * (2 if flat else 1), px * (1 if flat else 2)))
        for hx, hy, phase, speed, color, start in self.butterflies:
            t = now * speed + phase
            x = hx + 7 * math.sin(t * 1.3) + 3 * math.sin(t * 3.1)
            y = hy - 4 + 3 * math.sin(t * 1.7) - 2 * abs(math.sin(t * 6))
            sx, sy = (x - left) * z, (y - top) * z
            open_ = math.sin(now * 18 + phase) > 0                      # wings flapping
            if open_:                                                   # wings spread: 2x2 each side
                screen.fill(color, (sx - 2 * px, sy - px, 2 * px, 2 * px))
                screen.fill(color, (sx + px, sy - px, 2 * px, 2 * px))
            else:                                                       # wings up, seen edge-on
                screen.fill(color, (sx - px, sy - 2 * px, px, 2 * px))
                screen.fill(color, (sx + px, sy - 2 * px, px, 2 * px))
            screen.fill((60, 50, 40), (sx, sy - px, px, 2 * px))

    def draw_glow(self, screen, cam, now):
        """Fireflies, drawn after the night tint so they glow."""
        z, left, top = cam.zoom, cam.left, cam.top
        px = max(1, round(z))
        halos = self._halos(px)
        for x, y, phase, *_ in self.fireflies:
            b = math.sin(now * 2.0 + phase * 3)
            if b < 0.2:
                continue
            sx, sy = (x - left) * z, (y - top) * z
            k = (b - 0.2) / 0.8
            halo = halos[min(len(halos) - 1, int(k * len(halos)))]
            hw = halo.get_width() // 2
            screen.blit(halo, (sx + px // 2 - hw, sy + px // 2 - hw), special_flags=pygame.BLEND_RGBA_ADD)
            screen.fill((int(200 + 55 * k), 255, int(120 * k + 60)), (sx, sy, px, px))

    def _wisp(self, width, alpha, px):
        """A flat, soft-edged mist wisp, drawn in art pixels and scaled up."""
        cache = self.__dict__.setdefault("_wisps", {})
        key = (width, alpha // 8, px)
        img = cache.get(key)
        if img is None:
            if len(cache) > 400:
                cache.clear()
            h = max(3, width // 3)
            small = pygame.Surface((width, h), pygame.SRCALPHA)
            a = (alpha // 8) * 8
            pygame.draw.ellipse(small, (*MIST, a // 2), small.get_rect())
            pygame.draw.ellipse(small, (*MIST, a), small.get_rect().inflate(-width // 3, -max(1, h // 3)))
            img = pygame.transform.scale(small, (width * px, h * px))
            cache[key] = img
        return img

    def _halos(self, px):
        """Soft round glows at a few brightnesses, made once per pixel size."""
        hit = getattr(self, "_halo_cache", None)
        if hit and hit[0] == px:
            return hit[1]
        r = px * 4
        out = []
        for step in range(1, 6):
            s = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
            for ring in range(r, 0, -max(1, px // 2)):
                a = int(110 * step / 5 * (1 - ring / r) ** 1.5)
                pygame.draw.circle(s, (a, int(a * 1.1), a // 3, 0), (r, r), ring)
            out.append(s)
        self._halo_cache = (px, out)
        return out

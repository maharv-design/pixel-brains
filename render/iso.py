"""Isometric drawing: converting between the world and pixels, and drawing the ground.

Tile (tx, ty) is a diamond. Moving +1 in x goes down-right on screen, +1 in y goes down-left.

The ground isn't drawn tile by tile (that looks blocky). Instead each tile is split into
SUB x SUB small samples. Every sample gets a smoothly blended height and color from the
tiles around it, plus lighting from its slope, so hills roll and colors flow into each other.

The map is big, so the ground is drawn in pages (blocks of PAGE x PAGE art pixels), only the
ones near the camera, each in a couple of milliseconds with numpy:

  Each sample is a little column: its top patch (SW x SH pixels) and its side, down to the
  bottom of the island. Drawn back to front (by tx + ty), nearer columns cover farther ones,
  so the pixel at height y in a column of the screen shows the NEAREST sample whose top is at
  or above y. Working that out for every pixel at once: along each 2-pixel screen column, take
  the samples in drawing order and keep a running "lowest top from here on forward"; then a
  binary search per pixel finds the nearest sample that reaches it.

Each page also keeps, per pixel, how far forward the ground drawn there is (the renderer uses it
to hide the parts of plants behind a hill) and which sample it shows (for snow, burn scars,
floodwater and the data overlays, which are painted per page the same way).
"""
import math

import numpy as np
import pygame

import config
from sim.terrain import ALPINE, CONIFER, PRAIRIE, DUNES, FOREST, LAKE, RIVER, SCRUB, WALL, WETLAND
from sim.trails import FAINT, KEPT, ROUGH

TW, TH, BH = config.TILE_W, config.TILE_H, config.BLOCK_H
LEVELS = config.TERRAIN_LEVELS
SUB = 4                          # samples per tile edge (4 x 4 = 16 per tile)
WALL_TIER = 3                    # levels: the rock walls' crests step up and down in tiers this tall
SW, SH = TW // SUB, TH // SUB    # one sample is a tiny 4 x 2 pixel patch
PAGE = 128                       # the ground is drawn in pages this many art pixels square

# Ground colors
SAND = (196, 180, 134)
ROCK = (136, 132, 124)
CLIFF = (118, 112, 104)          # bare rock faces of steep slopes
SCREE = (150, 146, 138)          # broken rock fallen from the walls, at their foot
HAZE = (176, 186, 198)           # the air: high rock faces fade toward it
WATER_SHALLOW = (86, 150, 180)
WATER_DEEP = (44, 92, 140)
RIVER_COLOR = (90, 156, 186)
MUDDY = (132, 106, 64)            # silty water
ALGAE = (92, 138, 48)             # an algae bloom
RIVERBED = (140, 138, 128)        # a dried-up river's gravel and cobbles
MEADOW_TINT = (112, 128, 76)     # moist rich ground looks a little green even before plants arrive
SNOW = (226, 232, 238)
SHORE_ROCK = (108, 102, 96)      # grey-brown rock on the rocky points
TIDE_POOL = (60, 118, 124)        # a tide pool in the rock: clear water over weed and stones
WET_SAND = (168, 152, 120)       # the beach where the tide comes up
TRAIL_DIRT = (200, 176, 132)     # trodden earth, paler than the soil around it
TRAIL_GRAVEL = (206, 200, 186)   # high up the trail is loose pale gravel
TRAIL_LIFT = 34                  # a trail is always at least this much paler than the ground beside it
# Trail look per condition: (half-width in tiles, how strongly it shows, how patchy 0..1)
TRAIL_STYLE = {KEPT: (0.44, 0.92, 0.15), ROUGH: (0.34, 0.72, 0.38), FAINT: (0.24, 0.48, 0.6)}

# Ground color of each biome, and how strongly it replaces the plain soil color.
BIOME_GROUND = {
    FOREST: ((80, 70, 50), 0.35),      # dark leaf litter
    WETLAND: ((84, 98, 62), 0.45),     # green-black mud
    SCRUB: ((178, 158, 112), 0.5),     # pale, dusty
    CONIFER: ((92, 80, 60), 0.45),     # needle litter
    ALPINE: ((140, 136, 128), 0.65),   # bare rock and gravel
    WALL: ((128, 120, 110), 0.95),     # granite
    PRAIRIE: ((170, 154, 104), 0.4),   # tawny dry-grass ground
    DUNES: ((226, 210, 164), 0.85),    # pale sea sand
}
# Biome overlay colors, in BIOME_NAMES order (meadow, forest, wetland, scrub, conifer, alpine).
BIOME_COLORS = np.array([(150, 210, 90), (40, 130, 50), (60, 170, 170), (220, 190, 100),
                         (30, 90, 80), (235, 235, 245), (40, 38, 40), (196, 176, 110), (245, 230, 170)], float)


def chaikin(points, rounds=2):
    """Round off the corners of a polyline (each round cuts every corner)."""
    for _ in range(rounds):
        out = [points[0]]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            out += [(x0 * 0.75 + x1 * 0.25, y0 * 0.75 + y1 * 0.25), (x0 * 0.25 + x1 * 0.75, y0 * 0.25 + y1 * 0.75)]
        out.append(points[-1])
        points = out
    return points


def gradient_np(stops, t):
    """gradient() for a whole array of positions at once."""
    stops = np.array(stops, float)
    t = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def mix(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))


def gradient(stops, t):
    """Color at position t (0..1) along a list of evenly spaced colors."""
    t = max(0.0, min(1.0, t)) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return mix(stops[i], stops[i + 1], t - i)


def hash01(idx, salt):
    """A repeatable pseudo-random number in [0, 1) for each integer (per sample noise)."""
    x = (idx.astype(np.uint64) * np.uint64(0x9E3779B1) + np.uint64(salt * 0x85EBCA77 + 0x165667B1)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    return (x.astype(np.float64) / 4294967296.0).astype(np.float32)


# name -> (array to show, given the terrain and the world; colors from low to high; show on water too?;
# changes every day?). With colors None, the function gives the colors itself (for things that aren't a scale).
OVERLAYS = {
    "Biome": (lambda t, w: BIOME_COLORS[t.biome], None, False, False),
    "Height": (lambda t, w: t.smooth / LEVELS, [(40, 120, 70), (150, 150, 90), (150, 110, 80), (245, 245, 245)], False, False),
    "Moisture": (lambda t, w: t.moisture, [(214, 176, 100), (110, 170, 90), (40, 100, 220)], True, False),
    "Fertility": (lambda t, w: t.fertility, [(200, 190, 160), (150, 120, 70), (40, 110, 30)], False, False),
    "Temperature": (lambda t, w: (t.temperature + 2) / 26,
                    [(70, 90, 230), (120, 200, 220), (240, 220, 90), (225, 70, 40)], False, False),
    "Shade": (lambda t, w: w.shade, [(250, 230, 130), (130, 150, 90), (25, 45, 50)], False, True),
    # the fungi you've traced, as threads (RGBA: see-through where there are none; sim/network.py)
    "Underground": (lambda t, w: w.network.overlay(t, w), None, False, True),
}


class GroundPage:
    """One page of the ground: its picture and, per pixel ([y, x]), how far forward the ground
    drawn there is, which sample it shows (-1: none) and which land tile (-1: water or none)."""
    __slots__ = ("surface", "depth", "index", "tiles", "noise", "snow", "snow_rgb", "snow_surf",
                 "overlay", "rowmax", "rtiles", "rcore", "wtiles")

    def __init__(self, surface, depth, index, tiles, noise, rtiles=None, rcore=None, wtiles=None):
        self.surface, self.depth, self.index, self.tiles, self.noise = surface, depth, index, tiles, noise
        self.rtiles = rtiles         # per pixel: the tile of the river drawn there (-1: not river)
        self.rcore = rcore           # and how near the middle of the river it is (0.45 edge .. 1)
        self.wtiles = wtiles         # per pixel: the tile of the water (lake or river) drawn there
        self.rowmax = depth.max(axis=1)              # the nearest ground in each row (quick checks)
        self.snow = None             # (base, scale, top) arrays for the snow, made when first needed
        self.snow_rgb = None         # the snow's colors (lit like the ground under it)
        self.snow_surf = None        # the surface those colors were last painted into
        self.overlay = {}


class IsoMap:
    def __init__(self, world):
        self.world = world
        self.terrain = t = world.terrain
        self.origin_x = (world.height - 1) * TW // 2   # shift right so nothing has negative x
        top = max(LEVELS, float(t.smooth.max()))        # (rock walls tower above the hills)
        self.origin_y = int(math.ceil(top + 2)) * BH   # room above for the tallest ground
        w = (world.width + world.height) * TW // 2
        h = (world.width + world.height) * TH // 2 + self.origin_y + 2 * BH
        self.size = (w, h)
        self.pages_x, self.pages_y = math.ceil(w / PAGE), math.ceil(h / PAGE)
        self.pages = {}                                # (px, py) -> GroundPage
        self._overlay_values = {}
        self._cliff_s = None
        self._wall_s = None
        self._temps = None
        self._prepare_samples()

    # --- coordinate conversions ---

    def world_to_pixel(self, x, y, level=0.0):
        """Continuous tile coords at a given height (levels) -> pixel on the map."""
        return ((x - y) * TW / 2 + self.origin_x + TW / 2,
                (x + y) * TH / 2 + self.origin_y - level * BH)

    def pixel_to_tile(self, px, py):
        """Which tile is at this pixel? Hills nearer the viewer can hide ground behind them, so
        try the highest heights first and keep the first point that really is that high."""
        t = self.terrain
        lv = LEVELS + 1.0 + (config.WALL_RISE if self.terrain.wall.any() else 0)
        while lv >= -0.5:
            a = (px - self.origin_x - TW / 2) / (TW / 2)             # = x - y
            b = (py + lv * BH - self.origin_y) / (TH / 2)            # = x + y
            x, y = (a + b) / 2, (b - a) / 2
            if 0 <= x < self.world.width and 0 <= y < self.world.height:
                if abs(t.surface_height(x, y) - lv) <= 0.15:
                    return int(x), int(y)
            lv -= 0.1
        return None

    # --- the ground ---

    def _tile_colors(self):
        """One base color per tile (before blending)."""
        t = self.terrain
        fert, moist = t.fertility, t.moisture
        soil = (np.array(config.SOIL_POOR)[None, None, :] * (1 - fert[..., None])
                + np.array(config.SOIL_RICH)[None, None, :] * fert[..., None])
        greenish = np.clip((moist - 0.35) * 1.2, 0, 0.45)[..., None]
        color = soil * (1 - greenish) + np.array(MEADOW_TINT) * greenish
        for biome, (ground, strength) in BIOME_GROUND.items():
            k = (t.biome == biome)[..., None] * strength
            color = color * (1 - k) + np.array(ground) * k
        rocky = np.clip((t.elevation - (LEVELS - 3)) / 3, 0, 1)[..., None] * 0.6
        color = color * (1 - rocky) + np.array(ROCK) * rocky
        cliff = getattr(t, "cliff", None)
        if cliff is not None:                         # rock faces where the ground drops away steeply
            k = cliff[..., None] * 0.75
            color = color * (1 - k) + np.array(CLIFF) * k
        if t.wall.any():                              # a skirt of scree around the walls
            k = (np.clip(1 - (t.wall_dist - 1) / 3.5, 0, 1) * (t.wall_dist > 0) * 0.6)[..., None]
            color = color * (1 - k) + np.array(SCREE) * k
        beach = t.beach[..., None].astype(float)
        color = color * (1 - beach) + np.array(SAND) * beach
        shore = getattr(self.world, "shore", None)
        if shore is not None and shore.has_sea:       # the seashore: dark rock on the points, pools in it,
            k = shore.strand[..., None] * 0.35         # and damp, darker sand where the tide comes up
            color = color * (1 - k) + np.array(WET_SAND) * k
            color = np.where(shore.rock[..., None], np.array(SHORE_ROCK, float), color)   # (crisp: _shore_rock)
        return color

    def _shore_rock(self, color):
        """The rocky points drawn crisp, not blended into the sand: lumpy dark rock, and round
        tide pools sunk in it."""
        shore = getattr(self.world, "shore", None)
        if shore is None or not shore.rock.any():
            return color
        rock = np.repeat(np.repeat(shore.rock, SUB, 0), SUB, 1)
        pool = np.repeat(np.repeat(shore.pool, SUB, 0), SUB, 1)
        n_y, n_x = rock.shape
        jj, ii = np.nonzero(rock)
        lump = hash01((jj // 2) * 65536 + ii // 2, 31)          # rock in knobs a couple of samples across,
        top = (jj % 2 == 0) & (ii % 2 == 0)                      # each lit on its upper-left corner
        speck = hash01(jj * 65536 + ii, 32)
        wet = np.repeat(np.repeat(shore.shoreline, SUB, 0), SUB, 1)[jj, ii]   # darker where the sea wets it
        f = (0.72 + 0.4 * lump + np.where(top, 0.12, 0) + np.where(speck < 0.1, -0.2, 0)
             - np.where(wet, 0.14, 0)).astype(np.float32)
        c = np.array(SHORE_ROCK, np.float32)[None, :] * f[:, None]
        fy = (jj % SUB + 0.5) / SUB - 0.5                        # where in its tile the sample is
        fx = (ii % SUB + 0.5) / SUB - 0.5
        inside = pool[jj, ii] & (np.hypot(fx, fy) < 0.36 + 0.06 * hash01(jj * 7 + ii, 33))
        c[inside] = np.array(TIDE_POOL, np.float32) * (0.9 + 0.2 * speck[inside, None])
        color[jj, ii] = c
        return color

    def _prepare_samples(self):
        """Heights, colors and lighting for every sample (numpy, all at once; compact types,
        because a big map has millions of samples)."""
        t = self.terrain
        ground = t.upsample(t.smooth_land, SUB)
        lake = t.upsample((t.kind == LAKE).astype(np.float32), SUB)
        river = t.upsample((t.kind == RIVER).astype(np.float32), SUB)
        tile_colors = self._tile_colors()
        color = t.upsample(tile_colors, SUB)
        color = self._shore_rock(color)
        self.is_wall_s = None
        if t.wall.any():                              # rock walls: a sheer step at the tile's edge
            ws = np.repeat(np.repeat(t.wall, SUB, 0), SUB, 1)
            # The crest in broad tiers (whole steps of WALL_TIER levels): flat-topped towers and
            # buttresses with clean ledges, not a little step at every tile (which read as tracks).
            crest = np.where(t.wall, np.round(t.smooth / WALL_TIER) * WALL_TIER, t.smooth).astype(np.float32)
            ground = np.where(ws, np.repeat(np.repeat(crest, SUB, 0), SUB, 1), ground)
            color = np.where(ws[..., None], np.repeat(np.repeat(tile_colors.astype(np.float32), SUB, 0), SUB, 1), color)
            self.is_wall_s = ws

        near_lake = lake > 0.2
        ground = np.where(near_lake & (lake <= 0.5), np.maximum(ground, t.lake_surface + 0.05), ground)
        self.is_lake = lake > 0.5
        self.is_river = (river > 0.45) & ~self.is_lake
        self.river_core = np.where(self.is_river, river, 0).astype(np.float16)   # (dry beds show from the edges in)
        del lake, river
        color = self._paint_trails(color)
        self.height = np.where(self.is_lake, t.lake_surface, np.where(self.is_river, ground + 0.15, ground)).astype(np.float32)
        self.depth = np.where(self.is_lake, t.lake_surface - ground, 0).astype(np.float32)

        # Slope lighting: light comes from the top-left of the screen (the -x side of the world),
        # so ground rising toward +x faces the light and gets brighter.
        dy, dx = np.gradient(ground * SUB)
        light = np.clip(1 + 0.16 * dx + 0.07 * dy + 0.012 * ground, 0.7, 1.3).astype(np.float32)
        del dx, dy
        self.light = light                       # plants use it too, so meadows show the hills
        self.color = np.clip(color * light[..., None], 0, 255).astype(np.uint8)
        self.max_height = float(self.height.max())
        self.occlusion = self._occlusion()

    def _occlusion(self):
        """Per tile: how many pixels above its base the ground in front of it reaches on screen
        (at most; <= 0 means nothing standing there can be hidden behind a hill). Ground d steps
        nearer the viewer and dh levels higher covers up to dh * BH - d * TH / 2 pixels above.
        Worked out by sweeping back from the front, one step at a time."""
        t = self.terrain
        top = np.maximum(t.smooth, np.where(t.kind == LAKE, t.lake_surface, -99)).astype(np.float32)
        p = np.pad(top, 1, mode="edge")
        top = np.maximum.reduce([p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])  # (blending)
        hp = top * BH
        far = np.full_like(hp, -1e6)
        reach = far.copy()
        step = TH / 2
        for _ in range(int(math.ceil(self.max_height * BH / step)) + 2):
            front = np.maximum(np.vstack([hp[1:], far[:1]]), np.hstack([hp[:, 1:], far[:, :1]]))
            again = np.maximum(np.vstack([reach[1:], far[:1]]), np.hstack([reach[:, 1:], far[:, :1]]))
            new = np.maximum(front, again) - step
            if np.array_equal(new, reach):
                break
            reach = new
        occ = reach - hp
        wide = occ.copy()                        # sprites are wide: also what's in front of the neighbors
        for k in (1, 2):                         # beside them on screen (x + k, y - k) and (x - k, y + k)
            a = np.full_like(occ, -1e6)
            a[k:, :-k] = occ[:-k, k:]
            b = np.full_like(occ, -1e6)
            b[:-k, k:] = occ[k:, :-k]
            wide = np.maximum.reduce([wide, a, b])
        return wide

    def _paint_trails(self, color):
        """Wear the trails into the ground colors: each path is smoothed into a curve and stamped
        along at sample resolution, wide and bare where it's kept, narrow and patchy where it's faint."""
        tr = self.world.trails
        n_y, n_x = color.shape[:2]
        strength = np.zeros((n_y, n_x), np.float32)
        rim = np.zeros((n_y, n_x), np.float32)       # trampled, slightly darker edges
        done = set()
        for path in tr.paths:
            pts = chaikin([(x + 0.5, y + 0.5) for x, y in path])
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                steps = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.2))
                for k in range(steps):
                    x, y = x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps
                    key = (round(x * 8), round(y * 8))
                    if key in done:                          # trails share their first stretches
                        continue
                    done.add(key)
                    cond = tr.condition(min(int(x), tr.width - 1), min(int(y), tr.height - 1)) or ROUGH
                    r, s, patchy = TRAIL_STYLE[cond]
                    R = r * 1.5
                    i0, i1 = max(0, int((x - R) * SUB)), min(n_x, int((x + R) * SUB) + 2)
                    j0, j1 = max(0, int((y - R) * SUB)), min(n_y, int((y + R) * SUB) + 2)
                    ii = (np.arange(i0, i1) + 0.5) / SUB - x
                    jj = (np.arange(j0, j1) + 0.5) / SUB - y
                    d = np.hypot(ii[None, :], jj[:, None])
                    gi, gj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
                    wear = hash01(gj * n_x + gi, 5)
                    val = s * np.clip((r - d) / (r * 0.5), 0, 1) * (1 - patchy + patchy * wear * 1.4)
                    np.maximum(strength[j0:j1, i0:i1], np.clip(val, 0, 1), out=strength[j0:j1, i0:i1])
                    edge = s * np.clip((R - d) / (R - r * 0.6), 0, 1)
                    np.maximum(rim[j0:j1, i0:i1], edge, out=rim[j0:j1, i0:i1])
        water = self.is_lake | self.is_river
        strength[water] = 0
        rim[water] = 0
        t = self.terrain
        high = self.terrain.upsample(((t.biome == ALPINE) | (t.elevation >= LEVELS - 2)).astype(np.float32), SUB)
        trail = np.array(TRAIL_DIRT, np.float32) * (1 - high[..., None]) + np.array(TRAIL_GRAVEL, np.float32) * high[..., None]
        trail = np.maximum(trail, np.minimum(250, color + TRAIL_LIFT))   # on pale ground: paler still, to show
        color = color * (1 - 0.16 * rim[..., None])
        k = strength[..., None]
        return color * (1 - k) + trail * k

    # --- pages ---

    def page(self, key):
        """The ground page (px, py), drawn now if it isn't yet."""
        pg = self.pages.get(key)
        if pg is None:
            pg = self.pages[key] = self._draw_page(*key)
        return pg

    def evict(self, keep):
        """Forget the pages not in `keep` (a set of page keys)."""
        for k in [k for k in self.pages if k not in keep]:
            del self.pages[k]

    def _draw_page(self, bx, by):
        n_x, n_y = self.world.width * SUB, self.world.height * SUB
        x0, y0 = bx * PAGE, by * PAGE
        ox, oy = self.origin_x + TW // 2, self.origin_y
        U = PAGE // 2                                     # 2-pixel screen columns in the page
        du0 = (x0 - ox + 2) // 2                          # the diagonal (i - j) whose left half is column 0
        top_reach = int(math.ceil(self.max_height * BH)) + 2
        s0 = max(0, y0 - oy - 2 * BH - 2)
        s1 = min(n_x + n_y - 2, y0 + PAGE - oy + top_reach + 1)
        empty = self._empty_page()
        if s1 < s0:
            return empty
        s = np.arange(s0, s1 + 1)[None, :]                # [column, k]
        u = np.arange(U)[:, None]
        Du = du0 + u
        d = np.where((s - Du) % 2 == 0, Du, Du - 1)       # the two diagonals that cover a column alternate
        i, j = (s + d) // 2, (s - d) // 2
        valid = (i >= 0) & (i < n_x) & (j >= 0) & (j < n_y)
        if not valid.any():
            return empty
        ic, jc = np.clip(i, 0, n_x - 1), np.clip(j, 0, n_y - 1)
        h = self.height[jc, ic]
        py = np.rint(s + 1 + oy - h * BH).astype(np.int64) - 1
        BIG = y0 + PAGE + 4096
        py = np.where(valid, py, BIG)
        # The lowest top from each sample forward: the pixel at y shows the nearest sample whose
        # top is at or above y, i.e. the last k with that running minimum <= y.
        g = np.minimum.accumulate(py[:, ::-1], axis=1)[:, ::-1]
        K = g.shape[1]
        lo = y0 - 8192
        off = (np.arange(U) * 32768)[:, None]
        G = (np.clip(g, lo, BIG) - lo + off).ravel()
        ys = np.arange(y0, y0 + PAGE)
        Q = ((ys[None, :] - lo) + off)                    # [column, y]
        r = np.searchsorted(G, Q.ravel(), side="right").reshape(U, PAGE) - 1
        k = r - (np.arange(U) * K)[:, None]
        has = (k >= 0)
        k = np.clip(k, 0, K - 1)
        uu = np.broadcast_to(np.arange(U)[:, None], (U, PAGE))
        vi, vj, vpy, vs, vd = ic[uu, k], jc[uu, k], py[uu, k], s[0, k], d[uu, k]
        vvalid = valid[uu, k]
        base = vs + 1 + oy + 2 * BH
        yy = ys[None, :]
        has &= vvalid & (vpy <= yy) & (yy < base)
        # Colors: the sample's top patch, or its (darker) side below it.
        idx = vj * n_x + vi
        lake, river = self.is_lake[vj, vi], self.is_river[vj, vi]
        top = self.color[vj, vi].astype(np.float32)
        deep = np.clip(self.depth[vj, vi] / 1.5, 0, 1)[..., None]
        water_c = np.array(WATER_SHALLOW, np.float32) * (1 - deep) + np.array(WATER_DEEP, np.float32) * deep
        water_c = np.floor(water_c)
        top = np.where(lake[..., None], water_c, np.where(river[..., None], np.array(RIVER_COLOR, np.float32), top))
        f = 0.95 + 0.1 * hash01(idx, 1)
        top = np.minimum(255, np.floor(top * f[..., None]))
        edge = (vi == n_x - 1) | (vj == n_y - 1)
        side = np.floor(top * np.where(edge, 0.7, 0.88)[..., None])
        row = yy - vpy
        # Rock walls: bands of rock layers and cracks down the faces, a darker damp foot, and
        # the higher up, the more the air softens them (as tall cliffs look from below).
        if self.is_wall_s is not None:
            wall = self.is_wall_s[vj, vi]
            if wall.any():
                lvl = self.height[vj, vi] - np.maximum(row - SH, 0) / BH
                above = lvl - LEVELS
                tile = (vj // SUB) * self.world.width + vi // SUB
                band = 0.92 + 0.1 * np.sin(above * 1.7 + hash01(tile, 21) * 0.8) + 0.05 * np.sin(above * 4.3)
                crack = np.where(hash01(idx, 22) < 0.12, 0.8, 1.0)
                foot = 0.82 + 0.18 * np.clip(above / 4, 0, 1)
                haze = (np.clip(above / (config.WALL_RISE * 1.2), 0, 1) * 0.45)[..., None]
                k = (band * crack * foot)[..., None]
                face = np.floor(np.minimum(255, side * k) * (1 - haze) + np.array(HAZE, np.float32) * haze)
                cap = np.floor(top * 0.9 * (1 - 0.4 * haze) + np.array(HAZE, np.float32) * 0.4 * haze)   # (bare rock, not snow-pale)
                w3 = wall[..., None]
                top, side = np.where(w3, cap, top), np.where(w3, face, side)
        is_top = row < SH
        # Specks: a pebble or a glint on some samples' top patch.
        water = lake | river
        speck = hash01(idx, 2) < (0.18 + 0.05 * water)
        sx, sy = (hash01(idx, 3) * SW).astype(np.int64), (hash01(idx, 4) * SH).astype(np.int64)
        bright = np.where(water, 1.18, np.where(hash01(idx, 5) < 0.5, 0.85, 1.12))
        half = np.where(vd == (du0 + uu), 0, 2)           # which half of its 4-pixel patch this column is
        rgb = np.zeros((PAGE, PAGE, 3), np.uint8)
        alpha = np.zeros((PAGE, PAGE), np.uint8)
        depth = np.full((PAGE, PAGE), -1e9, np.float32)
        index = np.full((PAGE, PAGE), -1, np.int32)
        for e in (0, 1):                                  # the two pixels of each 2-pixel column
            c = np.where(is_top[..., None], top, side)
            dot = is_top & speck & (row == sy) & ((half + e) == sx)
            c = np.where(dot[..., None], np.minimum(255, np.floor(top * bright[..., None])), c)
            rgb[:, e::2] = np.where(has[..., None], c, 0).transpose(1, 0, 2)
            alpha[:, e::2] = np.where(has, 255, 0).T
            depth[:, e::2] = np.where(has, (vs + 1) / SUB, -1e9).T
            index[:, e::2] = np.where(has, idx, -1).T
        rgba = np.dstack([rgb, alpha])
        surf = pygame.image.frombytes(rgba.tobytes(), (PAGE, PAGE), "RGBA")
        if pygame.display.get_surface() is not None:
            surf = surf.convert_alpha()
        safe = np.maximum(index, 0)
        row_s, col_s = safe // n_x, safe % n_x
        tiles = ((row_s // SUB) * self.world.width + col_s // SUB).astype(np.int32)
        land = (index >= 0) & ~(self.is_lake | self.is_river)[row_s, col_s]
        rtiles = ((row_s // SUB) * self.world.width + col_s // SUB).astype(np.int32)
        on_river = (index >= 0) & self.is_river[row_s, col_s]
        rtiles[~on_river] = -1
        rcore = np.where(on_river, self.river_core[row_s, col_s], 0).astype(np.float16)
        wtiles = np.where(on_river | ((index >= 0) & self.is_lake[row_s, col_s]),
                          (row_s // SUB) * self.world.width + col_s // SUB, -1).astype(np.int32)
        tiles[~land] = -1
        noise = hash01(safe, 11)
        return GroundPage(surf, depth, index, tiles, noise, rtiles, rcore, wtiles)

    def _empty_page(self):
        surf = pygame.Surface((PAGE, PAGE), pygame.SRCALPHA)
        z = np.zeros((PAGE, PAGE), np.float32)
        return GroundPage(surf, np.full((PAGE, PAGE), -1e9, np.float32), np.full((PAGE, PAGE), -1, np.int32),
                          np.full((PAGE, PAGE), -1, np.int32), z, np.full((PAGE, PAGE), -1, np.int32),
                          np.zeros((PAGE, PAGE), np.float16), np.full((PAGE, PAGE), -1, np.int32))

    def pages_in(self, x0, y0, x1, y1):
        """Keys of the pages a pixel rectangle overlaps (within the map)."""
        return [(bx, by) for by in range(max(0, y0 // PAGE), min(self.pages_y, (y1 - 1) // PAGE + 1))
                for bx in range(max(0, x0 // PAGE), min(self.pages_x, (x1 - 1) // PAGE + 1))]

    def depth_exceeds(self, x0, y0, x1, y1, limit):
        """Quick check: could any ground in this rectangle be nearer than `limit`? (False means
        surely not; True means maybe: look closer with depth_region.)"""
        for bx, by in self.pages_in(x0, y0, x1, y1):
            pg = self.page((bx, by))
            py0 = by * PAGE
            if pg.rowmax[max(y0, py0) - py0:min(y1, py0 + PAGE) - py0].max(initial=-1e9) > limit:
                return True
        return False

    def wall_region(self, x0, y0, x1, y1):
        """Which pixels of a rectangle show a rock wall ([y, x])."""
        out = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), bool)
        if self.is_wall_s is None:
            return out
        n_x = self.world.width * SUB
        for bx, by in self.pages_in(x0, y0, x1, y1):
            pg = self.page((bx, by))
            px0, py0 = bx * PAGE, by * PAGE
            ax0, ay0 = max(x0, px0), max(y0, py0)
            ax1, ay1 = min(x1, px0 + PAGE), min(y1, py0 + PAGE)
            idx = pg.index[ay0 - py0:ay1 - py0, ax0 - px0:ax1 - px0]
            safe = np.maximum(idx, 0)
            out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = (idx >= 0) & self.is_wall_s[safe // n_x, safe % n_x]
        return out

    def has_page(self, key):
        return key in self.pages or not (0 <= key[0] < self.pages_x and 0 <= key[1] < self.pages_y)

    def depth_region(self, x0, y0, x1, y1):
        """How far forward the ground is at each pixel of a rectangle ([y, x]; -1e9 off the map)."""
        out = np.full((max(0, y1 - y0), max(0, x1 - x0)), -1e9, np.float32)
        for bx, by in self.pages_in(x0, y0, x1, y1):
            pg = self.page((bx, by))
            px0, py0 = bx * PAGE, by * PAGE
            ax0, ay0 = max(x0, px0), max(y0, py0)
            ax1, ay1 = min(x1, px0 + PAGE), min(y1, py0 + PAGE)
            out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = pg.depth[ay0 - py0:ay1 - py0, ax0 - px0:ax1 - px0]
        return out

    # --- snow ---

    def snow_page(self, key, surf, offset):
        """Paint the snow (and lake ice) for this page into `surf` (PAGE x PAGE, SRCALPHA), for
        when the whole map is `offset` degrees warmer/colder than its yearly average: snow lies
        wherever it's below freezing, so the snowline creeps down the mountains in winter and back
        up in summer. Returns False if there's no snow on this page at all."""
        pg = self.page(key)
        if pg.snow is None:
            has = pg.index >= 0
            safe = np.maximum(pg.index, 0)
            n_x = self.world.width * SUB
            r_, c_ = safe // n_x, safe % n_x
            temps = self.sample_temps()[r_, c_]
            land = ~(self.is_lake | self.is_river)[r_, c_]
            # amount = clip((start - temp - offset) / spread, 0, top): land snows below +0.5 C,
            # lakes freeze below -2 C (and never look fully white).
            base = np.where(has, np.where(land, 0.5, -2.0) - temps, -99.0).astype(np.float32)
            scale = (235 / np.where(land, 2.5, 3.0)).astype(np.float32)
            top = np.where(land, 235.0, 200.0).astype(np.float32)
            cliff = getattr(self.terrain, "cliff", None)
            if cliff is not None:                     # steep rock faces shed most of their snow
                if self._cliff_s is None:
                    self._cliff_s = self.terrain.upsample(cliff, SUB)
                top = (top * (1 - 0.7 * np.clip(self._cliff_s[r_, c_] * 1.5, 0, 1))).astype(np.float32)
            if self.terrain.wall.any():               # no snow up on the rock walls (lost in the dark)
                top = np.where(self.is_wall_s[r_, c_], 0, top).astype(np.float32)
            shade = np.where(has, np.clip(self.light[r_, c_], 0.75, 1.15), 1.0).T
            pg.snow_rgb = np.stack([np.clip(v * shade, 0, 255) for v in SNOW], axis=-1).astype(np.uint8)
            pg.snow = (base.T.copy(), scale.T.copy(), top.T.copy(), float(base.max()))
        if pg.snow_surf is not surf:                  # a new surface (the old one was let go): color it
            pygame.surfarray.pixels3d(surf)[...] = pg.snow_rgb
            pg.snow_surf = surf
        base, scale, top, most = pg.snow
        alpha = pygame.surfarray.pixels_alpha(surf)
        if most - offset <= 0:
            alpha[...] = 0
            del alpha
            return False
        amount = (base - offset) * scale
        np.clip(amount, 0, top, out=amount)
        alpha[...] = amount
        del alpha
        return True

    def sample_temps(self):
        """Yearly average temperature at every sample (made when first needed)."""
        if self._temps is None:
            self._temps = self.terrain.upsample(self.terrain.temperature, SUB)
        return self._temps

    def snow_anywhere(self, offset):
        """Is it cold enough for snow somewhere on the map?"""
        return 0.5 - float(self.terrain.temperature.min()) - offset > 0

    # --- layers painted per tile (burn scars, floodwater) ---

    def paint_tile_page(self, key, surf, values, color, alpha_max, patchy=0.0):
        """Paint a per-tile layer into one page: each land pixel gets `color` at alpha
        values[tile] * alpha_max (with some per-pixel patchiness). Returns whether anything shows."""
        pg = self.page(key)
        land = pg.tiles >= 0
        a = np.where(land, values.ravel()[np.maximum(pg.tiles, 0)], 0.0) * alpha_max
        if patchy:
            a *= (1 - patchy) + patchy * 2 * pg.noise
        a = np.clip(a, 0, 255).astype(np.uint8)
        rgb = pygame.surfarray.pixels3d(surf)
        rgb[...] = color
        del rgb
        alpha = pygame.surfarray.pixels_alpha(surf)
        alpha[...] = a.T
        del alpha
        return bool(a.any())

    def paint_water_tint(self, key, surf, mud, algae):
        """Tint the water in one page: brown where it's muddy, green where algae bloom (per tile
        values 0..1). Returns whether any shows."""
        pg = self.page(key)
        on = pg.wtiles >= 0
        if not on.any():
            return False
        safe = np.maximum(pg.wtiles, 0)
        m = np.where(on, mud.ravel()[safe], 0.0)
        a = np.where(on, algae.ravel()[safe], 0.0)
        alpha = np.maximum(m * 200, a * (200 + 40 * pg.noise))
        if alpha.max() < 8:
            return False
        g = (a / np.maximum(m + a, 1e-6))[..., None]
        rgb_ = np.array(MUDDY, np.float32) * (1 - g) + np.array(ALGAE, np.float32) * g
        rgb = pygame.surfarray.pixels3d(surf)
        rgb[...] = rgb_.astype(np.uint8).transpose(1, 0, 2)
        del rgb
        al = pygame.surfarray.pixels_alpha(surf)
        al[...] = np.clip(alpha, 0, 255).astype(np.uint8).T
        del al
        return True

    def paint_riverbed(self, key, surf, dryness):
        """Paint the exposed gravel of shrinking and dried-up rivers into one page. `dryness` is
        per tile (0 full .. 1 dry): the gravel shows from the river's edges inward, so a low river
        is a trickle between gravel bars and a dry one is all cobbles. Returns whether any shows."""
        pg = self.page(key)
        on = pg.rtiles >= 0
        if not on.any():
            return False
        d = np.where(on, dryness.ravel()[np.maximum(pg.rtiles, 0)], 0.0)
        core = pg.rcore.astype(np.float32) + 0.12 * pg.noise
        show = on & (d > 0.02) & (core < 0.45 + 0.75 * d)
        if not show.any():
            return False
        n = pg.noise
        stone = n < 0.3                                                    # pale cobbles in darker gravel
        k = np.where(stone, 1.2 + 0.25 * (n / 0.3), 0.72 + 0.2 * n)[..., None]
        damp = np.clip((0.45 + 0.75 * d - core) * 4, 0, 1)[..., None]          # damp, darker beside the water
        rgb_ = np.array(RIVERBED, np.float32) * k * (0.75 + 0.25 * damp)
        rgb = pygame.surfarray.pixels3d(surf)
        rgb[...] = np.clip(rgb_, 0, 255).astype(np.uint8).transpose(1, 0, 2)
        del rgb
        alpha = pygame.surfarray.pixels_alpha(surf)
        alpha[...] = np.where(show, 255, 0).astype(np.uint8).T
        del alpha
        return True

    def light_at(self, x, y):
        """Slope lighting (about 0.7 dark .. 1.3 bright) at a point in tile coordinates."""
        i = min(max(int(x * SUB), 0), self.light.shape[1] - 1)
        j = min(max(int(y * SUB), 0), self.light.shape[0] - 1)
        return float(self.light[j, i])

    # --- data overlays ---

    def overlay_page(self, name, world, key):
        """A see-through colored page showing one terrain value (the daily ones, like shade, are
        worked out again when the day changes)."""
        value, stops, on_water, daily = OVERLAYS[name]
        vkey = (name, world.day) if daily else name
        if vkey not in self._overlay_values:
            if daily:
                for k in [k for k in self._overlay_values if isinstance(k, tuple) and k[0] == name]:
                    del self._overlay_values[k]
            raw = value(self.terrain, world)
            if stops is None and raw.shape[-1] == 4:     # its own see-through: crisp tiles, no blending
                values = np.repeat(np.repeat(raw, SUB, 0), SUB, 1)
            else:
                values = self.terrain.upsample(raw, SUB)
            rgb = values if stops is None else gradient_np(stops, values)
            depth = rgb.shape[-1] if stops is None else 3            # (4: it gives its own see-through)
            self._overlay_values[vkey] = np.clip(rgb, 0, 255).astype(np.uint8).reshape(-1, depth)
        rgb = self._overlay_values[vkey]
        pg = self.page(key)
        hit = pg.overlay.get(vkey)
        if hit is None:
            pg.overlay.clear()
            has = pg.index >= 0
            safe = np.maximum(pg.index, 0)
            rgba = np.zeros((PAGE, PAGE, 4), np.uint8)
            rgba[..., :3] = rgb[safe][..., :3]
            show = has
            if not on_water:
                show = has & ~(self.is_lake | self.is_river).ravel()[safe]
            rgba[..., 3] = np.where(show, rgb[safe][..., 3] if rgb.shape[1] == 4 else 160, 0)
            hit = pg.overlay[vkey] = pygame.image.frombytes(rgba.tobytes(), (PAGE, PAGE), "RGBA")
        return hit

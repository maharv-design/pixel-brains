"""Environment generation: turns a random seed into a landscape.

Steps, each building on the last:
  1. Height    - layered "value noise": big gentle hills + medium bumps + small detail.
  2. Terraces  - heights become whole levels, and neighbors may differ by at most 1 level,
                 so the land is walkable steps instead of cliffs.
  3. Lakes     - everything at or below the water level fills with water.
  4. Rivers    - start high up and walk downhill until they reach a lake or the map edge.
  5. Moisture  - wettest next to water, drying out with distance; low ground is wetter.
  6. Temperature - colder the higher you go.
  7. Soil      - fertility from noise + moisture, poorer on mountain tops and beaches.
  8. Biomes    - each land tile gets a biome from its temperature, moisture and soil
                 (alpine peaks, conifer slopes, wetlands, dry scrub, forest, meadow).
  9. Boulders  - big rocks you can't walk through and nothing grows on, mostly up high
                 and in dry country.
 10. Smooth heights - for drawing: the terraces softened into rolling hills, with river channels.
                 The rules still use whole levels; this is only how high things *look*.

Everything is numpy arrays indexed [y, x].
"""
from collections import deque

import math

import numpy as np

import config

LAND, LAKE, RIVER = 0, 1, 2

# Biomes, in order. Plants have favorite temperatures, moisture and soil, so each biome ends up
# with its own plants; the biome itself is mostly a name and a ground color.
MEADOW, FOREST, WETLAND, SCRUB, CONIFER, ALPINE, WALL = range(7)
BIOME_NAMES = ["Meadow", "Broadleaf forest", "Wetland", "Dry scrub", "Conifer forest", "Alpine", "Rock wall"]


def value_noise(rng, height, width, cell):
    """Random values on a coarse grid, smoothly blended in between: soft blobs about `cell` tiles wide."""
    gh, gw = height // cell + 2, width // cell + 2
    grid = rng.random((gh, gw))
    y = np.arange(height) / cell
    x = np.arange(width) / cell
    y0, x0 = y.astype(int), x.astype(int)
    fy, fx = y - y0, x - x0
    fy = fy * fy * (3 - 2 * fy)          # "smoothstep": rounds off the corners between grid points
    fx = fx * fx * (3 - 2 * fx)
    a = grid[y0][:, x0]
    b = grid[y0][:, x0 + 1]
    c = grid[y0 + 1][:, x0]
    d = grid[y0 + 1][:, x0 + 1]
    top = a + (b - a) * fx[None, :]
    bottom = c + (d - c) * fx[None, :]
    return top + (bottom - top) * fy[:, None]


def fractal_noise(rng, height, width, cells=(24, 12, 6, 3), weights=(1.0, 0.45, 0.15, 0.05)):
    total = sum(value_noise(rng, height, width, c) * w for c, w in zip(cells, weights))
    total -= total.min()
    return total / total.max()


def _fill_in(values, holes):
    """values with the holes filled in from around them (each hole tile takes the average of
    its filled neighbors, working inward)."""
    v = np.where(holes, 0.0, values).astype(float)
    known = ~holes
    while not known.all():
        pv, pk = np.pad(v * known, 1), np.pad(known, 1).astype(float)
        total = pv[:-2, 1:-1] + pv[2:, 1:-1] + pv[1:-1, :-2] + pv[1:-1, 2:]
        count = pk[:-2, 1:-1] + pk[2:, 1:-1] + pk[1:-1, :-2] + pk[1:-1, 2:]
        new = ~known & (count > 0)
        if not new.any():
            break
        v[new] = total[new] / count[new]
        known |= new
    return v


def _grow(mask, r):
    """mask widened by r tiles in every direction (a square)."""
    h, w = mask.shape
    p = np.pad(mask, r)
    out = np.zeros_like(mask)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= p[dy:dy + h, dx:dx + w]
    return out


def neighbors4(x, y, width, height):
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield nx, ny


class Terrain:
    def __init__(self, width, height, rng):
        self.width, self.height = width, height
        levels = config.TERRAIN_LEVELS

        # 1-2. Height -> whole levels. Broad octaves (sized to the map) make mountain ranges and
        # wide valleys; the small ones make the hills and bumps on them.
        big = max(width, height)
        self._big = tuple(c for c in (big // 3, big // 6, 48) if c > 24)
        cells = self._big + (24, 12, 6, 3)
        weights = (1.0, 0.55, 0.3)[:len(self._big)] + (0.28, 0.13, 0.05, 0.02)
        raw = fractal_noise(rng, height, width, cells, weights) ** config.TERRAIN_FLATNESS
        h = np.minimum((raw * (levels + 1)).astype(int), levels)
        # Crags: rocky patches high up where the ground steps down in tall terraces, 3 levels at a
        # time (cliffs you can't climb: find a way around, or a pass through).
        crag_noise = fractal_noise(rng, height, width, cells=(20, 9, 4), weights=(1.0, 0.5, 0.25))
        rugged = np.clip((h / levels - 0.35) / 0.4, 0, 1.4)              # more of it higher up
        self.crag = crag_noise > 1 - config.CRAGS * rugged
        h = np.where(self.crag, (h // 3) * 3 + 2, h)
        h = np.minimum(h, levels)

        # 3. Lakes: pick the water level so about WATER_FRACTION of the map is underwater.
        self.water_level = min(range(levels + 1), key=lambda lv: abs((h <= lv).mean() - config.WATER_FRACTION))

        # 4. Rivers (more on a bigger map): each runs from high ground down the way water would
        # spill to a lake or off the map, cutting its bed into the ground (a gorge through crags).
        river = self._carve_rivers(h, rng, round(config.RIVERS * math.sqrt(width * height) / 128))

        # Then no step steeper than 1 level (3 in crags): valleys open out around the rivers.
        self.elevation = self._limit_slopes(h, np.where(self.crag, 3, 1))
        self.kind = np.where(self.elevation <= self.water_level, LAKE, np.where(river, RIVER, LAND))
        self._water_dist = self._distance_to(self.kind != LAND)
        # Rock walls: a few huge massifs of sheer rock that nobody climbs. Rivers cut gorges
        # through them and lakeshores stay open, so there are ways around and between.
        self.wall = self._rock_walls(rng)
        self.wall_dist = self._distance_to(self.wall) if self.wall.any() else np.full((height, width), 999.0)
        self.elevation = np.where(self.wall, levels, self.elevation)
        self.cliff = self._cliffs()

        water = self.kind != LAND
        self.is_water = water
        # Water depth in levels: 0 on land, 1 for rivers and lake shallows, more out in the lake.
        self.depth = np.where(self.kind == LAKE, self.water_level - self.elevation + 1, water.astype(int))

        # 5. Moisture: wetter near water and low down, plus broad wet and dry country (where the
        # rain falls), so a big map has marshy basins and dry uplands, not just wet shores.
        dist = self._water_dist
        low = 1 - self.elevation / levels
        broad = fractal_noise(rng, height, width, self._big + (24, 8), (1.0, 0.6, 0.4)[:len(self._big)] + (0.3, 0.1))
        moist = (np.exp(-dist / 6.0) * 0.55 + low * 0.2 + (broad - 0.5) * 0.7 + 0.2
                 + (fractal_noise(rng, height, width) - 0.5) * 0.15)
        self.moisture = np.clip(np.where(water, 1.0, moist), 0, 1)

        # 6. Temperature in degrees C: colder higher up (the peaks are always about -4 C).
        lapse = 26.4 / levels
        self.temperature = 22.0 - lapse * self.elevation + (fractal_noise(rng, height, width) - 0.5) * 2

        # 7. Soil fertility.
        self.beach = (~water) & (self.elevation <= self.water_level + 1) & self._near(self.kind == LAKE)
        rich = fractal_noise(rng, height, width, self._big + (24, 6), (1.0, 0.5, 0.3)[:len(self._big)] + (0.4, 0.15))
        soil = (0.55 * rich + 0.35 * self.moisture - 0.3 * (self.elevation / levels) + 0.2)
        soil = np.where(self.beach, soil * 0.4, soil)
        self.fertility = np.clip(np.where(water | self.wall, 0.0, soil), 0, 1)

        # 8. Biomes: cold beats everything (high up), then wet, then dry, then rich vs. ordinary.
        temp, moist, fert = self.temperature, self.moisture, self.fertility
        biome = np.full((height, width), MEADOW)
        biome = np.where((moist > 0.45) & (fert > 0.45), FOREST, biome)
        biome = np.where((moist < 0.3) | (fert < 0.17), SCRUB, biome)
        biome = np.where(moist > 0.68, WETLAND, biome)
        biome = np.where(temp < config.CONIFER_BELOW, CONIFER, biome)
        biome = np.where(temp < config.ALPINE_BELOW, ALPINE, biome)
        biome = np.where(self.wall, WALL, biome)
        self.biome = biome

        # 9. Boulders: clumps from noise, more likely on high, dry, poor ground. Never on water.
        clump = fractal_noise(rng, height, width, cells=(6, 3), weights=(1.0, 0.5))
        odds = (config.BOULDERS * (0.2 + 1.8 * (self.elevation / levels) + 0.4 * (1 - moist))
                * np.clip((clump - 0.45) * 4, 0, 1))
        odds = odds + 0.3 * np.clip(1 - (self.wall_dist - 1) / 3, 0, 1)   # rockfall at the walls' foot
        self.rocks = (~water) & ~self.beach & ~self.wall & (rng.random((height, width)) < odds)

        # 10. Smooth heights (in levels, at tile centers). The walls are left out of the blending
        # (as if the land ran on under them), so the ground at their foot doesn't ramp up: they
        # stand straight up out of it.
        e = _fill_in(self.elevation.astype(float), self.wall)
        p = np.pad(e, 1, mode="edge")
        blur = sum(p[dy:dy + height, dx:dx + width] for dy in range(3) for dx in range(3)) / 9
        sharp = np.zeros_like(e)                      # on and beside cliffs: keep the steps crisp
        if hasattr(self, "cliff"):
            c = np.pad(self.cliff, 1)
            sharp = np.maximum.reduce([c[dy:dy + height, dx:dx + width] for dy in range(3) for dx in range(3)])
        k = 0.7 * (1 - sharp)
        smooth = blur * k + e * (1 - k)
        land = np.where(self.kind == RIVER, smooth - 0.5, smooth)
        self.smooth_land = land                       # the walkable ground (no walls in it)
        if self.wall.any():                           # the walls rise sheer from their foot
            inside = self._distance_to(~self.wall)
            # Uneven crests: buttresses, towers and notches, not one flat-topped block.
            crest = fractal_noise(rng, height, width, cells=(20, 7, 3), weights=(1.0, 0.6, 0.35))
            rise = config.WALL_RISE * (0.45 + 0.55 * crest) * np.clip(inside / 2.0, 0.5, 1.0)
            self.smooth = np.where(self.wall, levels + rise, land)
        else:
            self.smooth = land
        self.lake_surface = self.water_level + 0.5
        self._smooth = land.tolist()                  # (heights where you walk and plants stand)
        self._lake = (self.kind == LAKE).astype(float).tolist()
        self._river = (self.kind == RIVER).astype(float).tolist()

    # --- helpers ---

    @staticmethod
    def _limit_slopes(h, step=1):
        """Lower any tile more than `step` levels above a neighbor (1 almost everywhere: gentle
        steps; more in crags: cliffs), until the whole map keeps to that."""
        while True:
            p = np.pad(h, 1, mode="edge")
            lowest_neighbor = np.minimum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
            new = np.minimum(h, lowest_neighbor + step)
            if (new == h).all():
                return h
            h = new

    def _cliffs(self):
        """How much of a cliff each tile is (0..1): it drops 2 or more levels to a neighbor."""
        e = self.elevation
        p = np.pad(e, 1, mode="edge")
        drop = np.maximum.reduce([np.abs(p[:-2, 1:-1] - e), np.abs(p[2:, 1:-1] - e),
                                  np.abs(p[1:-1, :-2] - e), np.abs(p[1:-1, 2:] - e)])
        return np.clip((drop - 1) / 2, 0, 1).astype(np.float32)

    def can_step(self, x0, y0, x1, y1):
        """Can you walk from one tile to the next? Not up or down a cliff (2+ levels at once),
        and never onto a rock wall."""
        if self.wall[y1, x1]:
            return False
        return abs(int(self.elevation[y1, x1]) - int(self.elevation[y0, x0])) < 2

    def _rock_walls(self, rng):
        """Where the rock walls stand: big blobs from broad noise, favoring high ground, kept a
        few tiles back from water, with ragged bits and specks trimmed off."""
        h, w = self.elevation.shape
        if config.WALLS <= 0:
            return np.zeros((h, w), bool)
        big = max(w, h)
        blob = fractal_noise(rng, h, w, cells=(max(32, big // 4), max(24, big // 8), 16, 6),
                             weights=(1.0, 0.5, 0.2, 0.08))
        score = blob + 1.3 * self.elevation / config.TERRAIN_LEVELS     # mostly in the high country
        free = (self.kind == LAND) & (self._water_dist > 3)
        if not free.any():
            return np.zeros((h, w), bool)
        share = min(0.95, config.WALLS * h * w / free.sum())
        wall = free & (score > np.quantile(score[free], 1 - share))
        wall = _grow(~_grow(~wall, 2), 2) & free        # open: drop specks and thin spurs
        # Only big massifs: let go of any wall smaller than a couple of hundred tiles.
        seen = np.zeros_like(wall)
        for y0, x0 in np.argwhere(wall):
            if seen[y0, x0]:
                continue
            part, stack = [], [(x0, y0)]
            seen[y0, x0] = True
            while stack:
                x, y = stack.pop()
                part.append((y, x))
                for nx, ny in neighbors4(x, y, w, h):
                    if wall[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((nx, ny))
            if len(part) < 200 * (big / 512) ** 2 + 40:
                ys, xs = zip(*part)
                wall[list(ys), list(xs)] = False
        return wall

    def _carve_rivers(self, h, rng, count):
        """Rivers, carved into the heights h (changed in place). Returns where they run.

        Every tile is given the way its water would spill out ("priority flood": grow outward
        from the lakes and the map's edge, always over the lowest ground first, so each tile
        points to the neighbor it was reached from). A river starts on high ground and follows
        those pointers down; its bed is lowered so it never runs uphill (through a dip it would
        otherwise pool in it cuts a channel). A river that meets another joins it."""
        import heapq
        H, W = h.shape
        lake = h <= self.water_level
        flat = h.ravel()
        parent = np.full(H * W, -1, np.int64)
        seen = np.zeros(H * W, bool)
        heap = []
        edge = np.zeros((H, W), bool)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        for i in np.flatnonzero((lake | edge).ravel()):
            seen[i] = True
            heap.append((int(flat[i]), int(rng.integers(1 << 30)), int(i)))
        heapq.heapify(heap)
        steps = (1, -1, W, -W)
        while heap:
            lv, _, i = heapq.heappop(heap)
            x = i % W
            for d in steps:
                j = i + d
                if j < 0 or j >= H * W or (d == 1 and x == W - 1) or (d == -1 and x == 0) or seen[j]:
                    continue
                seen[j] = True
                parent[j] = i
                heapq.heappush(heap, (max(lv, int(flat[j])), int(rng.integers(1 << 30)), j))
        river = np.zeros(H * W, bool)
        lake_flat = lake.ravel()
        high = np.flatnonzero(((h >= config.TERRAIN_LEVELS * 0.55) & ~lake).ravel())
        if not len(high):
            return river.reshape(H, W)
        sources = rng.choice(high, size=min(count * 6, len(high)), replace=False)
        made = 0
        for src in sources:
            if made >= count:
                break
            sy, sx = divmod(int(src), W)
            near = river.reshape(H, W)[max(0, sy - 12):sy + 13, max(0, sx - 12):sx + 13]
            if near.any():
                continue                                     # keep sources apart
            path, i = [], int(src)
            while i >= 0 and not lake_flat[i] and not river[i]:
                path.append(i)
                i = int(parent[i])
            if len(path) < 25:
                continue
            bed = int(flat[path[0]])
            floor = self.water_level + 1
            for k in path:
                bed = max(floor, min(bed, int(flat[k])))
                flat[k] = bed
                river[k] = True
            made += 1
        return river.reshape(H, W)

    def _distance_to(self, mask):
        """Steps from every tile to the nearest True tile in mask (breadth-first search)."""
        dist = np.full(mask.shape, 999.0)
        queue = deque()
        for y, x in np.argwhere(mask):
            dist[y, x] = 0
            queue.append((x, y))
        while queue:
            x, y = queue.popleft()
            for nx, ny in neighbors4(x, y, self.width, self.height):
                if dist[ny, nx] > dist[y, x] + 1:
                    dist[ny, nx] = dist[y, x] + 1
                    queue.append((nx, ny))
        return dist

    @staticmethod
    def _near(mask):
        """True for tiles touching (8 directions) a True tile."""
        p = np.pad(mask, 1)
        out = np.zeros_like(mask)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                out |= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
        return out

    # --- smooth heights (for drawing) ---

    def _bilinear(self, grid, x, y):
        """Blend the four nearest tile-center values for a point in continuous tile coords."""
        u = min(max(x - 0.5, 0.0), self.width - 1.0)
        v = min(max(y - 0.5, 0.0), self.height - 1.0)
        i, j = min(int(u), self.width - 2), min(int(v), self.height - 2)
        fu, fv = u - i, v - j
        top = grid[j][i] + (grid[j][i + 1] - grid[j][i]) * fu
        bottom = grid[j + 1][i] + (grid[j + 1][i + 1] - grid[j + 1][i]) * fu
        return top + (bottom - top) * fv

    def ground_height(self, x, y):
        """How high the ground looks at any point (levels, a float)."""
        g = self._bilinear(self._smooth, x, y)
        if self._bilinear(self._lake, x, y) > 0.2:           # shores never dip below the lake
            g = max(g, self.lake_surface + 0.05)
        return g

    def surface_height(self, x, y):
        """Like ground_height, but on top of water where there is some."""
        g = self._bilinear(self._smooth, x, y)
        if self._bilinear(self._lake, x, y) > 0.5:
            return self.lake_surface
        if self._bilinear(self._river, x, y) > 0.45:
            return g + 0.15
        return self.ground_height(x, y)

    def upsample(self, arr, s):
        """Tile-center values -> a grid s times finer, smoothly blended (for drawing)."""
        arr = np.asarray(arr, np.float32)                # (float32: the big maps get large)
        h, w = arr.shape[:2]
        xs = np.clip((np.arange(w * s, dtype=np.float32) + 0.5) / s - 0.5, 0, w - 1)
        ys = np.clip((np.arange(h * s, dtype=np.float32) + 0.5) / s - 0.5, 0, h - 1)
        i0 = np.minimum(xs.astype(int), w - 2)
        j0 = np.minimum(ys.astype(int), h - 2)
        fx, fy = (xs - i0)[None, :], (ys - j0)[:, None]
        if arr.ndim == 3:
            fx, fy = fx[..., None], fy[..., None]
        top = arr[j0][:, i0] * (1 - fx) + arr[j0][:, i0 + 1] * fx
        bottom = arr[j0 + 1][:, i0] * (1 - fx) + arr[j0 + 1][:, i0 + 1] * fx
        return top * (1 - fy) + bottom * fy

    def surface_level(self, tx, ty):
        """The height things stand at: lakes are flat at the water level."""
        return self.water_level if self.kind[ty, tx] == LAKE else int(self.elevation[ty, tx])

    def biome_name(self, tx, ty):
        if self.kind[ty, tx] != LAND:
            return "Water"
        return BIOME_NAMES[self.biome[ty, tx]]

    def kind_name(self, tx, ty):
        k = self.kind[ty, tx]
        if k == LAKE:
            depth = self.water_level - self.elevation[ty, tx] + 1
            return "Lake (shallow)" if depth <= 1 else "Lake (deep)"
        if k == RIVER:
            return "River"
        if self.beach[ty, tx]:
            return "Beach"
        if self.elevation[ty, tx] >= config.TERRAIN_LEVELS - 2:
            return "Rocky peak"
        if self.elevation[ty, tx] >= config.TERRAIN_LEVELS * 0.55:
            return "Hills"
        return "Lowland"

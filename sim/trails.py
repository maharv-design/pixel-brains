"""The field lab and the trail network that starts at its door. Pure data, no drawing.

How the trails are made:
  1. Lab site   - a flat, dry 3x3 spot near the middle of the map, in fairly low country.
  2. Destinations - interesting places to hike to: the summit, a lakeshore, the middle of each
                 biome, and a couple of trails that run off the edge of the map (the world will
                 grow there later).
  3. Routes     - each destination gets a path from the lab door found with A* ("the cheapest
                 way there"). Climbing costs a lot, so trails zig-zag up hills; fording water
                 costs more, deep water and boulders are impossible. Walking on an existing trail
                 is cheap, so later trails follow earlier ones for a while and then split off:
                 that's where the forks come from, just like real trail networks.
  3b. Loops     - no trail is a dead end: from each destination the trail carries on and comes
                 back a different way (it keeps clear of the way out), until it meets another
                 trail. So wherever you find a trail, either way along it leads back to the lab
                 in the end, and signposts at the forks say which way is shortest.
  4. Condition  - near the lab the trail is well kept (bare and clear). Farther out it's rough
                 (grass grows on it, fallen trees block it now and then). Out in open, brushy
                 country (scrub, prairie, dunes) it stays a trail, with cairns along it as well,
                 since bushes hide it from afar. Only up in the mountains, above the treeline
                 where little grows to hide it, does it fade to a faint trail you follow by its cairns.
"""
import heapq
import math

import numpy as np

import config
from sim.terrain import ALPINE, CONIFER, PRAIRIE, DUNES, FOREST, LAKE, LAND, MEADOW, SCRUB, WETLAND, fractal_noise

NONE, KEPT, ROUGH, FAINT = 0, 1, 2, 3
CONDITION_NAMES = {KEPT: "Trail (well kept)", ROUGH: "Trail (rough)", FAINT: "Faint trail"}
LAB_SIZE = 3
KEPT_DISTANCE = 26            # tiles of trail from the lab that are kept clear
CAIRN_FAINT = 5               # tiles between cairns on a faint mountain trail
CAIRN_OPEN = 9                # ...and on a trail through open, brushy country
OPEN_COUNTRY = (SCRUB, PRAIRIE, DUNES)
VERSION = 2                   # 2: scrub trails stay trails, with cairns (saved worlds catch up on load)
HEURISTIC = 1.0               # A* estimate per tile still to go (higher: faster, a little less perfect)
NEIGHBORS8 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def _spread(mask, r):
    """The mask grown by r tiles (a round brush)."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] = True
    return out


# --- the lab ---

def find_lab_site(terrain, rng):
    """Top-left tile of a flat, dry 3x3 spot (with a dry ring around it) near the map's middle,
    in low, mild country (all candidate spots scored at once with numpy)."""
    from numpy.lib.stride_tricks import sliding_window_view as windows
    e, kind = terrain.elevation, terrain.kind
    h, w = e.shape
    n = LAB_SIZE + 2                                  # the spot plus a ring around it
    win = windows(e, (n, n))                          # win[y, x] covers tiles y..y+n-1, x..x+n-1
    flat = win.max(axis=(2, 3)) == win.min(axis=(2, 3))
    blocked = ((kind != LAND) | terrain.wall).astype(np.int8)
    dry = windows(blocked, (n + 1, n)).max(axis=(2, 3)) == 0
    ok = flat[:dry.shape[0], :dry.shape[1]] & dry
    ys, xs = np.nonzero(ok)
    xs, ys = xs + 1, ys + 1                           # top-left of the 3x3 spot itself
    keep = (xs >= 4) & (ys >= 4) & (xs < w - 7) & (ys < h - 7)
    xs, ys = xs[keep], ys[keep]
    if not len(xs):                                   # no perfectly flat spot: take the middle
        return (w // 2 - 1, h // 2 - 1)
    r = min(w, h) / 4 if min(w, h) > 200 else min(w, h)
    dist = np.hypot(xs - w / 2, ys - h / 2)
    score = (dist * 24 / r + 4 * np.abs(e[ys, xs] - terrain.water_level - 2)
             + 4 * np.maximum(0.0, 11 - terrain.temperature[ys, xs]) + rng.random(len(xs)) * 4
             + 1000 * (getattr(terrain, "region", np.full(e.shape, 2))[ys, xs] != 2))   # in the heartland
    i = int(np.argmin(score))
    return int(xs[i]), int(ys[i])


class TrailNetwork:
    def __init__(self, terrain, rng, lab):
        self.terrain = terrain
        self.rng = rng
        h, w = terrain.elevation.shape
        self.width, self.height = w, h
        self.lab = lab                                       # top-left tile of the lab
        lx, ly = lab
        self.lab_tiles = {(lx + dx, ly + dy) for dx in range(LAB_SIZE) for dy in range(LAB_SIZE)}
        self.door = (lx + 1, ly + LAB_SIZE)                  # the trailhead, in front of the door
        self.grid = np.zeros((h, w), np.int8)                # NONE / KEPT / ROUGH / FAINT
        self.paths = []                                      # tile lists, lab door -> destination
        self.names = []                                      # destination name per path
        self.forks = set()
        self.cairns = set()
        self.log_sites = []                                  # (tile, axis) fallen trees at the start
        # Some ground is a bit easier to walk than other ground (broad patches plus a little
        # tile-to-tile roughness), so trails curve and wander instead of running dead straight.
        self._noise = fractal_noise(rng, h, w, cells=(12, 6), weights=(1.0, 0.5)) * 2.0 + rng.random((h, w)) * 0.4
        self._flat = None
        self.version = VERSION

        on_trail = np.zeros((h, w), bool)
        own = []                                             # each trail's own stretch (past the last fork)
        for name, goal in self._destinations():
            path = self._route(self.door, goal, on_trail)
            if not path or len(path) < 6:
                continue
            i0 = max((i for i, (x, y) in enumerate(path) if on_trail[y, x]), default=0)
            self._find_forks(path, on_trail)
            for x, y in path:
                on_trail[y, x] = True
            self.paths.append(path)
            self.names.append(name)
            own.append(path[i0 + 1:])
        for k in range(len(own)):                            # then close each one into a loop
            self._loop_back(k, own[k], on_trail)
        self.on_trail = on_trail
        self._index = [{tile: i for i, tile in enumerate(p)} for p in self.paths]
        self.distance = self._distances()
        self._set_conditions()
        self._place_cairns_and_logs()
        self._grid = self.grid.tolist()

    # --- lookups ---

    def condition(self, tx, ty):
        return self._grid[ty][tx]

    def direction(self, tx, ty):
        """Which way the trail runs through a tile: "x" or "y" (for laying logs across it)."""
        for path, idx in zip(self.paths, self._index):
            if (tx, ty) in idx:
                i = idx[(tx, ty)]
                a, b = path[max(0, i - 1)], path[min(len(path) - 1, i + 1)]
                return "x" if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else "y"
        return "x"

    def name_at(self, tx, ty):
        """Which destinations this bit of trail leads to."""
        return [n for n, idx in zip(self.names, self._index) if (tx, ty) in idx]

    def branches(self, tile):
        """What a signpost at this tile would say: [(direction, "the summit, the marsh"), ...],
        ending with the way back to the lab."""
        from sim.things import compass
        groups = {}
        for name, path, idx in zip(self.names, self.paths, self._index):
            i = idx.get(tile)
            if i is None or i + 1 >= len(path):
                continue
            ahead = path[min(i + 4, len(path) - 1)]
            groups.setdefault(path[i + 1], [ahead, []])[1].append(name)
        lines = [(compass(a[0] - tile[0], a[1] - tile[1]), ", ".join(names))
                 for a, names in groups.values()]
        if tile != self.door:
            back = self.back_step(tile)
            if back:
                lines.append((compass(back[0] - tile[0], back[1] - tile[1]), "the field lab"))
        return lines

    def back_step(self, tile):
        """The neighboring trail tile one step closer to the lab (None if not on a trail)."""
        x, y = tile
        best = None
        for dx, dy in NEIGHBORS8:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height and 0 <= self.distance[ny, nx] < self.distance[y, x]:
                if best is None or self.distance[ny, nx] < self.distance[best[1], best[0]]:
                    best = (nx, ny)
        return best

    # --- building it ---

    def _destinations(self):
        """Places worth hiking to, named for what they are (and which way, when there are several):
        the summit and other peaks, lakeshores, the heart of each biome, and trails off the map."""
        from sim.things import compass
        t, rng = self.terrain, self.rng
        e, kind, biome = t.elevation, t.kind, t.biome
        h, w = e.shape
        dx0, dy0 = self.door
        land = (kind == LAND) & ~t.rocks & self._reachable()
        dist = np.hypot(*np.meshgrid(np.arange(w) - dx0, np.arange(h) - dy0, indexing="xy"))
        scale = max(1.0, max(w, h) / 128)
        apart = 14 * scale ** 0.6                            # destinations at least this far apart
        found = []

        def far_enough(tile):
            return all(math.dist(tile, f[1]) > apart for f in found) and math.dist(tile, self.door) > 12

        def way(tile):
            return compass(tile[0] - dx0, tile[1] - dy0)

        # The summit (the highest dry ground) and a couple of other peaks: high points well apart.
        ys, xs = np.where(land & (e == e[land].max()))
        i = int(np.argmax(dist[ys, xs]))
        found.append(("the summit", (int(xs[i]), int(ys[i]))))
        top = e[land].max()
        ys, xs = np.where(land & (e >= top - 3))
        order = rng.permutation(len(xs))
        peaks = 0
        for i in order[:4000]:
            tile = (int(xs[i]), int(ys[i]))
            if peaks < round(scale / 2) and all(math.dist(tile, f[1]) > apart * 3 for f in found):
                found.append((f"the {way(tile)} peak", tile))
                peaks += 1

        # The seashore, then lakeshores: dry ground next to a lake, near and far.
        sea = getattr(t, "sea", None)
        if sea is not None and sea.any():
            ys, xs = np.where(land & t._near(sea))
            if len(xs):
                i = int(np.argmin(dist[ys, xs]))
                tile = (int(xs[i]), int(ys[i]))
                if far_enough(tile):
                    found.append(("the seashore", tile))
        fresh = (kind == LAKE) & ~sea if sea is not None else kind == LAKE
        near_lake = land & t._near(fresh)
        ys, xs = np.where(near_lake & (dist > 15))
        shores = 0
        for want in (30, 30 * scale, 55 * scale):
            if len(xs) == 0:
                break
            for i in np.argsort(np.abs(dist[ys, xs] - want))[:200]:
                tile = (int(xs[i]), int(ys[i]))
                if far_enough(tile):
                    found.append(("the lakeshore" if shores == 0 else f"the {way(tile)} lake", tile))
                    shores += 1
                    break

        # The heart of each biome: a spot with lots of the same biome around it (on a big map,
        # one near and one farther off).
        names = {WETLAND: "the marsh", CONIFER: "the pine woods", ALPINE: "the high meadows",
                 SCRUB: "the dry hills", FOREST: "the old forest", MEADOW: "the meadows",
                 PRAIRIE: "the plains", DUNES: "the dunes"}
        for b, name in names.items():
            for n, (lo, hi) in enumerate(((14, 50 * scale), (50 * scale, 1e9)) if scale > 1.5 else ((14, 1e9),)):
                ys, xs = np.where(land & (biome == b) & (dist > lo) & (dist < hi))
                if len(xs) < 25:
                    continue
                pick = rng.choice(len(xs), size=min(200, len(xs)), replace=False)
                def crowd(i):
                    x, y = xs[i], ys[i]
                    return (biome[max(0, y - 3):y + 4, max(0, x - 3):x + 4] == b).sum()
                i = max(pick, key=crowd)
                tile = (int(xs[i]), int(ys[i]))
                if far_enough(tile):
                    found.append((name if n == 0 else f"{name} ({way(tile)})", tile))

        # Trails off the edge of the map, on different sides.
        sides = ["north-east", "south-west", "north-west", "south-east"]
        for side in rng.permutation(4)[:2 if scale < 2 else 3]:
            for _ in range(60):
                k = int(rng.integers(8, (w if side < 2 else h) - 8))
                tile = [(k, 1), (k, h - 2), (1, k), (w - 2, k)][side]
                if land[tile[1], tile[0]] and far_enough(tile):
                    found.append((f"beyond the map ({sides[side]})", tile))
                    break

        found.sort(key=lambda f: math.dist(f[1], self.door))   # near ones first, so far ones branch off them
        found = found[:8 if scale < 2 else 18]
        used, out = set(), []
        for name, tile in found:                             # no two trails with the same name
            if name in used:
                name = f"{name} (far)" if f"{name} (far)" not in used else f"{name} ({way(tile)})"
            used.add(name)
            out.append((name, tile))
        return out

    def _reachable(self):
        """Every tile you can walk to from the lab door (around cliffs, boulders and deep water)."""
        from collections import deque
        t = self.terrain
        h, w = self.height, self.width
        ok = ((~t.rocks) & ~t.wall & (t.depth <= 1)).ravel().tolist()
        elev = t.elevation.astype(int).ravel().tolist()
        seen = [False] * (w * h)
        start = self.door[1] * w + self.door[0]
        seen[start] = True
        q = deque([start])
        while q:
            i = q.popleft()
            x = i % w
            for j, okx in ((i + 1, x < w - 1), (i - 1, x > 0), (i + w, i + w < w * h), (i - w, i >= w)):
                if okx and not seen[j] and ok[j] and -2 < elev[j] - elev[i] < 2:
                    seen[j] = True
                    q.append(j)
        return np.array(seen, bool).reshape(h, w)

    def _passable(self, x, y):
        t = self.terrain
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        if t.rocks[y, x] or t.wall[y, x] or (x, y) in self.lab_tiles:
            return False
        return t.depth[y, x] <= 1                            # no swimming

    def _loop_back(self, k, own, on_trail):
        """Carry trail k on from its destination and back by another way to some other trail
        (not its own way out), so it isn't a dead end. If the cheapest way back just hugs the
        way out (a hairpin), it swings out wide through a point off to one side instead. Trails
        off the edge of the map stay as they are, and so do short spurs beside another trail."""
        if len(own) < 10 or self.names[k].startswith("beyond"):
            return
        h, w = self.height, self.width
        mine = np.zeros((h, w), bool)
        for x, y in own:
            mine[y, x] = True
        near = _spread(mine, 4)                              # the way out and a few tiles around it
        beside = _spread(mine, 8)
        goal = on_trail & ~near
        if not goal.any():
            return
        extra = np.where(mine, 6.0, np.where(near, 1.6, 0.0))   # keep clear of the way out
        end = own[-1]
        limit = 7.0 * len(own) + 60                          # give up on a hopelessly long way round

        def hugs(leg):
            return np.mean([beside[y, x] for x, y in leg]) > 0.55

        leg = self._route(end, self.door, on_trail, goal_mask=goal, extra=extra, limit=limit)
        if leg and hugs(leg):
            leg = None
            (ax, ay), (bx, by) = own[0], own[-1]
            mx, my = own[len(own) // 2]
            L = max(1.0, math.hypot(bx - ax, by - ay))
            px, py = -(by - ay) / L, (bx - ax) / L               # across the way out
            off = min(30.0, max(12.0, len(own) * 0.4))
            for side in self.rng.permutation([-1, 1]):
                wx, wy = int(round(mx + side * px * off)), int(round(my + side * py * off))
                wp = self._open_tile(wx, wy, near)
                if wp is None:
                    continue
                one = self._route(end, wp, on_trail, extra=extra, limit=limit)
                if not one:
                    continue
                two = self._route(wp, self.door, on_trail, goal_mask=goal, extra=extra, limit=limit)
                if two and not hugs(one + two[1:]):
                    leg = one + two[1:]
                    break
        if not leg or len(leg) < 4:
            return
        leg = leg[::-1]                                      # stored from the trail it meets to the destination
        self._find_forks(leg, on_trail)
        self.forks.discard(end)
        for x, y in leg:
            on_trail[y, x] = True
        self.paths.append(leg)
        self.names.append(self.names[k])

    def _open_tile(self, x, y, avoid):
        """The nearest walkable tile to (x, y), not in `avoid` (None if there's none close)."""
        t = self.terrain
        for r in range(0, 8):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    nx, ny = x + dx, y + dy
                    if self._passable(nx, ny) and not avoid[ny, nx] and t.kind[ny, nx] == LAND:
                        return (nx, ny)
        return None

    def _route(self, start, goal, on_trail, goal_mask=None, extra=None, limit=None):
        """A*: the cheapest path from start to goal (8 directions, no cutting corners, never up
        or down a cliff). Flat lists instead of tuples and dicts: on a big map this runs over
        hundreds of thousands of tiles. With goal_mask it stops at the first of those tiles it
        reaches (heading toward `goal` meanwhile), with extra cost per tile, and gives up past
        `limit`."""
        t = self.terrain
        w, h = self.width, self.height
        if self._flat is None:
            ok = (~t.rocks) & ~t.wall & (t.depth <= 1)
            for lx, ly in self.lab_tiles:
                ok[ly, lx] = False
            self._flat = (ok.ravel().tolist(), t.elevation.astype(int).ravel().tolist(),
                          ((t.kind != LAND) * 18.0).ravel().tolist(), (1.0 + self._noise).ravel().tolist())
        passable, elev, ford, rough = self._flat
        trail = on_trail.ravel().tolist()
        stop = goal_mask.ravel().tolist() if goal_mask is not None else None
        add = extra.ravel().tolist() if extra is not None else None
        n = w * h
        best = [1e18] * n
        came = [-1] * n
        s0, g0 = start[1] * w + start[0], goal[1] * w + goal[0]
        gx, gy = goal
        best[s0] = 0.0
        heap = [(0.0, s0)]
        steps = [(dx, dy, dy * w + dx, 1.414 if dx and dy else 1.0) for dx, dy in NEIGHBORS8]
        pop, push = heapq.heappop, heapq.heappush
        while heap:
            f, cur = pop(heap)
            if limit is not None and best[cur] > limit:
                return None
            if cur == g0 or (stop is not None and stop[cur]):
                path = [cur]
                while came[cur] >= 0:
                    cur = came[cur]
                    path.append(cur)
                return [(i % w, i // w) for i in reversed(path)]
            g = best[cur]
            cx, cy = cur % w, cur // w
            ec = elev[cur]
            for dx, dy, di, step in steps:
                nx, ny = cx + dx, cy + dy
                if nx < 0 or ny < 0 or nx >= w or ny >= h:
                    continue
                ni = cur + di
                if not passable[ni]:
                    continue
                climb = elev[ni] - ec
                if climb > 1 or climb < -1:
                    continue                                 # a cliff
                if dx and dy and not (passable[cur + dx] and passable[cur + dy * w]):
                    continue                                 # don't squeeze between two obstacles
                cost = step * (0.3 if trail[ni] else rough[ni]) + 7.0 * (climb if climb > 0 else -climb) + ford[ni]
                if add is not None:
                    cost += step * add[ni]
                ng = g + cost
                if ng < best[ni]:
                    best[ni] = ng
                    came[ni] = cur
                    ax, ay = gx - nx, gy - ny
                    ax, ay = (ax if ax > 0 else -ax), (ay if ay > 0 else -ay)
                    push(heap, (ng + HEURISTIC * (ax + ay - 0.586 * (ax if ax < ay else ay)), ni))
        return None

    def _find_forks(self, path, on_trail):
        """Where a new path leaves (or rejoins) the trails that already exist."""
        was_on = True
        for i, (x, y) in enumerate(path):
            now_on = bool(on_trail[y, x])
            if was_on and not now_on and i > 1:
                self.forks.add(path[i - 1])
            elif not was_on and now_on:
                self.forks.add((x, y))
            was_on = now_on
        self.forks.discard(self.door)

    def _distances(self):
        """Steps along the trails from the lab door to every trail tile (-1 if not a trail)."""
        dist = np.full((self.height, self.width), -1, np.int32)
        dist[self.door[1], self.door[0]] = 0
        frontier = [self.door]
        while frontier:
            nxt = []
            for x, y in frontier:
                for dx, dy in NEIGHBORS8:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.width and 0 <= ny < self.height and self.on_trail[ny, nx] \
                            and dist[ny, nx] < 0:
                        dist[ny, nx] = dist[y, x] + 1
                        nxt.append((nx, ny))
            frontier = nxt
        return dist

    def _set_conditions(self):
        t = self.terrain
        high = config.TERRAIN_LEVELS - 2
        for y, x in np.argwhere(self.on_trail):
            d = self.distance[y, x]
            b = t.biome[y, x]
            if b == ALPINE or t.elevation[y, x] >= high:
                self.grid[y, x] = FAINT                      # the mountains: follow the cairns
            elif d <= KEPT_DISTANCE:
                self.grid[y, x] = KEPT
            else:
                self.grid[y, x] = ROUGH

    def _cairn_here(self, x, y, since):
        c = self.grid[y, x]
        if c == FAINT:
            return since >= CAIRN_FAINT
        return c == ROUGH and self.terrain.biome[y, x] in OPEN_COUNTRY and since >= CAIRN_OPEN

    def refresh(self):
        """A saved world's trails, brought up to today's rules: the conditions worked out again
        and any new cairns added (old ones stay). Returns the cairns that are new."""
        self._set_conditions()
        new = set()
        for path in self.paths:
            since = 99
            for x, y in path:
                since += 1
                if (x, y) in self.cairns:
                    since = 0
                elif self.terrain.kind[y, x] == LAND and self._cairn_here(x, y, since):
                    new.add((x, y))
                    since = 0
        new -= {tile for tile, _ in self.log_sites}
        self.cairns |= new
        self._grid = self.grid.tolist()
        self.version = VERSION
        return new

    def _place_cairns_and_logs(self):
        t, rng = self.terrain, self.rng
        logs_at = set()
        for path in self.paths:
            since_cairn, since_log = 99, 0
            for i, (x, y) in enumerate(path):
                c = self.grid[y, x]
                water = t.kind[y, x] != LAND
                since_cairn += 1
                since_log += 1
                if not water and self._cairn_here(x, y, since_cairn):
                    self.cairns.add((x, y))
                    since_cairn = 0
                if (c == ROUGH and not water and t.biome[y, x] in (FOREST, CONIFER)   # (where trees grow)
                        and since_log > 30 and (x, y) not in self.forks and (x, y) not in logs_at
                        and 2 < i < len(path) - 2 and rng.random() < 0.05):
                    logs_at.add((x, y))
                    self.log_sites.append(((x, y), "y" if self.direction(x, y) == "x" else "x"))
                    since_log = 0
            end = path[-1]
            if t.kind[end[1], end[0]] == LAND:
                self.cairns.add(end)                          # every trail ends at a cairn
        for tile, _ in self.log_sites:
            self.cairns.discard(tile)

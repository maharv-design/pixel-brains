"""Lakes and rivers as places you get to know, and the few things you can do for them
(PLAN.md 11b part two). sim/water.py does the numbers; this is the side you touch.

  Names      - every lake, pond and river system gets a name (Heron Lake, Alder Creek). You
               learn it the first time you study a water sample from it.
  Samples    - point at water and press E: a jar of it goes in your backpack, with how it was
               at that moment (mud, warmth, nutrients, algae, oxygen). Study it at the lab and
               the reading goes on that water's page in the journal, so over the years you
               build up a record: muddy after the burn, green in a hot August, clear again.
  Stepping   - a trail fording a river stirs up mud with every rain. Point at a ford and press
  stones       E to lay stepping stones: the crossing stays clear, and you cross dry-footed.
  Log jams   - floods sometimes wedge a fallen tree across a creek. A jam catches mud and makes
               a deep, cool pool that fish love; it also backs the water up. Leave it or clear
               it (E): neither is wrong, the creek just becomes a different creek.
  Cuttings   - a bare bank crumbles into the water with every rain. Point at bare ground beside
               the water and press E to plant a cutting of a bank plant you've identified
               (willow and dogwood stakes, sedge or bluejoint plugs): its roots hold the bank.
"""
import random

import numpy as np

import config
from sim.things import Thing

LAKE_WORDS = ["Heron", "Loon", "Trout", "Cedar", "Mirror", "Beaver", "Otter", "Elk", "Osprey", "Kingfisher",
              "Larch", "Hidden", "Granite", "Echo", "Moose", "Swan", "Grebe", "Muskrat", "Clearwater",
              "Bluebell", "Teal", "Lily", "Crane", "Salamander", "Dragonfly", "Willow", "Aspen", "Pika"]
RIVER_WORDS = ["Alder", "Bear", "Fox", "Lynx", "Raven", "Stony", "Cold", "Elkhorn", "Bitterroot", "Sawmill",
               "Wolf", "Cottonwood", "Grayling", "Dipper", "Marten", "Snowmelt", "Hawk", "Juniper", "Badger",
               "Whitefish", "Boulder", "Spruce", "Ouzel", "Thimbleberry", "Mink", "Canyon", "Sage", "Owl"]
FORD_MUD = 0.15          # how much mud a ford with stepping stones still stirs up (1 = none laid)
JAM_EVERY = 400          # river tiles per log jam the map can hold at most


class Stones(Thing):
    """Flat stones laid across a ford."""
    kind = "stones"
    name = "Stepping stones"

    def __init__(self, x, y, id_, placed):
        super().__init__(x, y, id_)
        self.placed = placed


class LogJam(Thing):
    """A tree wedged across a creek by a flood, with branches and drift piled against it."""
    kind = "jam"
    solid = True

    def __init__(self, x, y, id_, axis, tree_name, bark, lifetime):
        super().__init__(x, y, id_)
        self.axis = axis
        self.tree_name = tree_name
        self.bark = bark
        self.lifetime = lifetime
        self.age = 0

    @property
    def name(self):
        return "Log jam"


def words(r):
    """A reading in words: {clarity, temp, nutrients, algae, oxygen}."""
    return {
        "clarity": "muddy" if r["mud"] > 0.6 else "cloudy" if r["mud"] > 0.3 else "clear",
        "temp": f"{r['temp']:.0f} \N{DEGREE SIGN}C",
        "nutrients": "high" if r["nutr"] > 0.6 else "medium" if r["nutr"] > 0.35 else "low",
        "algae": "bloom" if r["algae"] > 0.45 else "some" if r["algae"] > 0.2 else "none",
        "oxygen": f"{100 * r['oxygen']:.0f}%",
    }


def verdict(r):
    """One line on what a reading means for the life in the water."""
    if r["algae"] > 0.45:
        return "An algae bloom: the water's short of oxygen at night, hard on fish."
    if r["mud"] > 0.6:
        return "Thick with mud: it smothers eggs on the bottom, and the fish can't see to feed."
    if r["oxygen"] > 0.8 and r["temp"] < 14:
        return "Cold, clear and full of oxygen: trout and mayfly water."
    if r["oxygen"] > 0.6:
        return "Fair water: fine for most fish, frogs and dragonflies."
    return "Warm and short of oxygen: only the hardiest fish do well."


class Waters:
    def __init__(self, world):
        self.world = world
        t, rv, wh = world.terrain, world.rivers, world.water
        h, w = t.kind.shape
        # River systems: every river tile belongs to the system of the tile it finally runs out of.
        n = rv.n
        root = np.where(rv.down >= 0, rv.down, np.arange(n))
        for _ in range(40):
            nxt = root[root]
            if np.array_equal(nxt, root):
                break
            root = nxt
        self.river_root = root
        roots, sizes = np.unique(root, return_counts=True) if n else (np.zeros(0, int), np.zeros(0, int))
        rng = random.Random(world.seed * 31 + 7)
        lw, rw = LAKE_WORDS[:], RIVER_WORDS[:]
        rng.shuffle(lw)
        rng.shuffle(rw)
        self.names = {}
        for k, lid in enumerate(np.argsort(-wh.lake_area).tolist() if wh.n_lakes else []):
            word = lw[k % len(lw)] + (f" {k // len(lw) + 1}" if k >= len(lw) else "")
            self.names[("lake", lid)] = f"{word} {'Lake' if wh.lake_area[lid] >= 12 else 'Pond'}"
        for k, i in enumerate(np.argsort(-sizes).tolist()):
            word = rw[k % len(rw)] + (f" {k // len(rw) + 1}" if k >= len(rw) else "")
            self.names[("river", int(roots[i]))] = f"{word} {'River' if sizes[i] >= 150 else 'Creek'}"
        self._river_tiles = {}
        self._cache = {}
        self.max_jams = max(2, n // JAM_EVERY)

    # --- which water is this? ---

    def river_index(self, tx, ty):
        rv = self.world.rivers
        flat = ty * self.world.width + tx
        i = int(np.searchsorted(rv.tiles, flat))
        return i if i < rv.n and rv.tiles[i] == flat else -1

    def body_at(self, tx, ty):
        """("lake", id) or ("river", root) for a fresh water tile; None for land and the sea."""
        t, wh = self.world.terrain, self.world.water
        if not t.is_water[ty, tx] or t.sea[ty, tx]:
            return None
        lid = int(wh.lake_id[ty, tx])
        if lid >= 0:
            return ("lake", lid)
        i = self.river_index(tx, ty)
        return ("river", int(self.river_root[i])) if i >= 0 else None

    def name(self, body):
        return self.names.get(body, "Unnamed water")

    def reading(self, tx, ty):
        """How the water is here right now (what a sample would show at the lab)."""
        wh = self.world.water
        body = self.body_at(tx, ty)
        if body is None:
            return None
        if body[0] == "lake":
            k = body[1]
            return {"mud": float(wh.L_mud[k]), "temp": float(wh.L_temp[k]), "nutr": float(wh.L_nutr[k]),
                    "algae": float(wh.L_algae[k]), "oxygen": float(wh.L_oxygen[k])}
        i = self.river_index(tx, ty)
        return {"mud": float(wh.mud[i]), "temp": float(wh.temp[i]), "nutr": float(wh.nutr[i]),
                "algae": float(wh.algae[i]), "oxygen": float(wh.oxygen[i])}

    def body_mask(self, body):
        world = self.world
        if body[0] == "lake":
            return world.water.lake_id == body[1]
        m = np.zeros(world.terrain.kind.shape, bool)
        rv = world.rivers
        m.ravel()[rv.tiles[self.river_root == body[1]]] = True
        return m

    def facts(self, body):
        """What you can see around a water today, for its journal page (cached a few days):
        its water plants, and what's muddying it (fords, bare banks, burns, log jams)."""
        world = self.world
        key = (body, world.day // 4)
        hit = self._cache.get(body)
        if hit is not None and hit[0] == key:
            return hit[1]
        t = world.terrain
        mask = self.body_mask(body)
        near = t._near(mask) & ~t.is_water
        st = world.store
        slots = st.living()
        x, y, sp = st.x[slots], st.y[slots], st.sp[slots]
        here = (mask | near)[y, x]
        plants = {}
        for s in sp[here].tolist():
            spc = world.species_list[s]
            if spc.aquatic or spc.floating or spc.water >= 0.8:
                plants[spc.key] = plants.get(spc.key, 0) + 1
        fords = mask & world.trails.on_trail
        stones = sum(1 for yy, xx in np.argwhere(fords) if getattr(world.things[yy][xx], "kind", "") == "stones")
        bank = near & ~t.rocks & ~t.wall
        bare = float(np.mean(world._occ[bank] == 0)) if bank.any() else 0.0
        burned = 0
        if body[0] == "river":
            rv = world.rivers
            sysi = np.flatnonzero(self.river_root == body[1])
            inside = np.isin(rv.label, sysi)
            recent = (world.day - world.fires.burned_day.ravel()) < 300
            burned = int(np.count_nonzero(inside & recent))
        jams = sum(1 for j in world.jams if mask[j.y, j.x])
        out = {"plants": plants, "fords": int(fords.sum()), "stones": stones, "bare": bare,
               "burned": burned, "jams": jams, "size": int(mask.sum())}
        self._cache[body] = (key, out)
        return out

    # --- stepping stones and log jams ---

    def lay_stones(self, tx, ty, date):
        world = self.world
        i = self.river_index(tx, ty)
        thing = world.add_thing(Stones(tx, ty, world._thing_id(), date))
        world.stones.append(thing)
        if i >= 0:
            world.water._ford[i] = FORD_MUD
        return thing

    def is_ford(self, tx, ty):
        world = self.world
        return (world.trails.on_trail[ty, tx] and world.terrain.is_water[ty, tx]
                and self.river_index(tx, ty) >= 0)

    def _place_jam(self, rng, note=True):
        world = self.world
        rv, t = world.rivers, world.terrain
        if not rv.n:
            return None
        for _ in range(30):
            i = rng.randrange(rv.n)
            y, x = divmod(int(rv.tiles[i]), world.width)
            if (world.things[y][x] is not None or world.trails.on_trail[y, x] or rv.fill[i] < 0.3
                    or rv.down[i] < 0 or t.depth[y, x] > 1):
                continue
            tree = None
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    p = world.grid[y + dy][x + dx] if world.in_bounds(x + dx, y + dy) else None
                    if p is not None and p.species.form in ("tree", "conifer"):
                        tree = p
            if tree is None:
                continue
            here = world.grid[y][x]
            if here is not None:
                world.remove_plant(here)
            dy_, dx_ = divmod(int(rv.tiles[rv.down[i]]), world.width)
            axis = "y" if dx_ != x else "x"                      # across the flow
            jam = world.add_thing(LogJam(x, y, world._thing_id(), axis, tree.species.name,
                                         tree.species.bark_color, rng.randint(600, 1400)))
            world.jams.append(jam)
            world.water.set_jams([self.river_index(j.x, j.y) for j in world.jams])
            if note:
                world.climate.note(f"The flood wedged a fallen {tree.species.name.lower()} across a creek")
            return jam
        return None

    def start_jams(self, rng):
        for _ in range(self.max_jams // 2):
            self._place_jam(rng, note=False)

    def new_day(self, rng):
        world = self.world
        flood = world.climate.flood
        changed = False
        if flood > 0.3 and len(world.jams) < self.max_jams and rng.random() < 0.25 * flood:
            changed = self._place_jam(rng) is not None
        for jam in list(world.jams):
            jam.age += 1
            if jam.age >= jam.lifetime or (flood > 0.7 and rng.random() < 0.01):
                self.clear_jam(jam)
                if jam.age < jam.lifetime:
                    world.climate.note("High water broke up a log jam")
        return changed

    def clear_jam(self, jam):
        world = self.world
        world.remove_thing(jam)
        if jam in world.jams:
            world.jams.remove(jam)
        world.water.set_jams([self.river_index(j.x, j.y) for j in world.jams])

"""Varieties: when the plants of one species in one area have drifted far enough to be told
apart (PLAN.md 13). Pure data, no drawing.

Real botanists name the same kinds of differences you'll find here, and only these:

  Local varieties (ecotypes) - a whole local population has shifted: the fireweed of the high
      slopes is hardier than the valley's ("Alpine Fireweed"), the bluebunch wheatgrass of the
      dry plains takes drought better ("Dryland Bluebunch Wheatgrass"). Found by averaging the
      genes of each species over 16x16-tile patches: a patch whose plants (enough of them) have
      moved far enough together, in the direction the place pushes them (hardier only where it's
      colder than the species likes, drought-hardy only on drier ground...), is a population of
      that variety. A variety is recognized once it has held in several patches, with enough
      plants, for two looks running: chance drift in one family patch doesn't count.
  Forms - a single odd plant: a white-flowered one among the pink (a sport, sim/genes.py). Rare
      finds, each one a plant on its own.

Names stay simple, a plain word in front of the species' name, the way field guides do it.
A variety you haven't sampled shows up as an unusual-looking plant of a species you know;
study a sample at the lab to name it.
"""
from dataclasses import dataclass

import numpy as np

import config
from sim import genes as G

CELL = 16                 # patch size, in tiles
MIN_PATCH = 8             # plants of a species in a patch before its average means anything
MIN_PLANTS = 40           # plants in variety patches before the variety is recognized...
MIN_PATCHES = 3           # ...spread over at least this many patches
CHECK_EVERY = 30          # days between looks

# (key, gene, threshold, word for herbs, word for trees and shrubs)
TRAITS = [
    ("alpine", G.TEMP, -1.5, "Alpine", "Mountain"),
    ("lowland", G.TEMP, 1.5, "Lowland", "Lowland"),
    ("dryland", G.WATER, -0.07, "Dryland", "Dryland"),
    ("streamside", G.WATER, 0.07, "Streamside", "Streamside"),
    ("woodland", G.SHADE, 0.07, "Woodland", "Woodland"),
    ("dwarf", G.SIZE, -0.12, "Dwarf", "Dwarf"),
    ("tall", G.SIZE, 0.12, "Tall", "Tall"),
]
NOTES = {
    "alpine": "hardier to cold than most: it grows higher up and shrugs off late frosts",
    "lowland": "likes it warmer than most, down in the valleys",
    "dryland": "takes drought better than most, on dry ground",
    "streamside": "wants wetter ground than most, along the water",
    "woodland": "takes more shade than most, under the trees",
    "dwarf": "smaller than most, low to the ground",
    "tall": "grows bigger than most",
    "white": "a white-flowered form: a rare sport, one plant among many",
}


@dataclass
class Variety:
    key: tuple            # (species key, trait)
    name: str
    first_day: int
    where: tuple          # a tile in its home patch when first recognized
    count: int = 0        # how many there are now
    peak: int = 0
    last_seen: int = 0    # the last day any were alive

    def gone(self, day):
        """Died out: none alive for a whole year (an annual waiting as seed in winter isn't gone)."""
        return self.count == 0 and day - self.last_seen > config.DAYS_PER_YEAR

    @property
    def trait(self):
        return self.key[1]


def variety_name(sp, trait):
    if trait == "white":
        return f"White-flowered {sp.name}" if sp.form_info.white == "flowers" else f"Pale-berried {sp.name}"
    for key, _, _, herb, woody in TRAITS:
        if key == trait:
            return f"{woody if sp.form_info.woody else herb} {sp.name}"
    return sp.name


def can_be_white(sp):
    return sp.flower_color is not None and sp.form_info.white is not None


class Varieties:
    def __init__(self, world):
        self.world = world
        self.found = {}                       # (species key, trait) -> Variety, recognized so far
        self.var = np.full(len(world.store.alive), -1, np.int8)   # per store slot: trait index, or -1
        self.trait_keys = [t[0] for t in TRAITS] + ["white"]
        self.new = []                         # varieties recognized since the last look (for notes)
        self._last = {}                       # what qualified at the previous look
        sl = world.species_list
        self._white_ok = np.array([can_be_white(s) for s in sl], bool)

    def of(self, plant):
        """The recognized variety this plant belongs to, or None."""
        if plant is None or plant.species is None or not plant.alive or plant.species.fungus:
            return None
        world = self.world
        if can_be_white(plant.species) and plant.genes[G.PALE] >= 0.5:
            return self.found.get((plant.species.key, "white"))
        slot = plant.slot
        if slot >= len(self.var) or self.var[slot] < 0:
            return None
        return self.found.get((plant.species.key, self.trait_keys[self.var[slot]]))

    def update(self):
        """The whole check at once."""
        for _ in self.update_steps():
            pass

    def update_steps(self):
        """Every CHECK_EVERY days: average each species' genes per patch, and see which patches
        have moved far enough to be a local variety."""
        world = self.world
        st = world.store
        if len(self.var) < len(st.alive):
            self.var = np.concatenate([self.var, np.full(len(st.alive) - len(self.var), -1, np.int8)])
        self.var[:] = -1
        slots = st.living()
        sp = st.sp[slots].astype(np.int64)
        keep = ~world.SP_FUNGUS[sp]
        slots, sp = slots[keep], sp[keep]
        g = st.genes[slots, :G.N]
        ch, cw = -(-world.height // CELL), -(-world.width // CELL)
        cell = (st.y[slots] // CELL).astype(np.int64) * cw + st.x[slots] // CELL
        key = sp * (ch * cw) + cell
        uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        nu = len(uniq)
        mean = np.stack([np.bincount(inv, weights=g[:, k], minlength=nu) for k in range(G.N)], 1) / cnt[:, None]
        big = cnt >= MIN_PATCH
        yield
        # What each patch is like, against what the species likes.
        px, py = st.x[slots], st.y[slots]
        here = np.stack([world.terrain.temperature[py, px], world.moisture[py, px],
                         world.shade[py, px], world.fertility[py, px]], 1).astype(np.float64)
        env = np.stack([np.bincount(inv, weights=here[:, k], minlength=nu) for k in range(4)], 1) / cnt[:, None]
        yield
        us = uniq // (ch * cw)
        t_, w_, s_, f_ = env.T
        fits = [t_ < world.SP_TEMP[us] - 2, t_ > world.SP_TEMP[us] + 2,
                w_ < world.SP_WATER[us] - 0.1, w_ > world.SP_WATER[us] + 0.1,
                s_ > world.SP_SHADE[us] + 0.1,
                (f_ < world.SP_SOIL[us] - 0.15) | (t_ < world.SP_TEMP[us] - 3),
                f_ > world.SP_SOIL[us] + 0.15]
        best = np.full(len(uniq), -1, np.int64)            # each patch: its strongest trait
        strength = np.zeros(len(uniq))
        for t, (_, gene, thr, _, _) in enumerate(TRAITS):
            s = mean[:, gene] / thr                          # >= 1: past the threshold
            better = big & fits[t] & (s >= 1) & (s > strength)
            best[better], strength[better] = t, s[better]
        mine = best[inv]                                     # each plant: its patch's trait...
        if (mine >= 0).any():
            gene = np.array([TRAITS[t][1] for t in range(len(TRAITS))])[np.maximum(mine, 0)]
            thr = np.array([TRAITS[t][2] for t in range(len(TRAITS))])[np.maximum(mine, 0)]
            own = g[np.arange(len(slots)), gene] / thr       # ...if it shares it itself (half way at least)
            mine = np.where(own >= 0.5, mine, -1)
        self.var[slots] = mine
        species = world.species_list
        counts, patches = {}, {}
        on = mine >= 0
        if on.any():                                       # plants and patches per (species, trait)
            st_key = sp[on] * 16 + mine[on]
            u, n = np.unique(st_key, return_counts=True)
            pu = np.unique(st_key * (ch * cw) + cell[on])
            pk, pn = np.unique(pu // (ch * cw), return_counts=True)
            npatch = dict(zip(pk.tolist(), pn.tolist()))
            for k, c in zip(u.tolist(), n.tolist()):
                counts[(k // 16, k % 16)] = c
                patches[(k // 16, k % 16)] = npatch[k]
        white = (g[:, G.PALE] >= 0.5) & self._white_ok[sp]
        for s_ in sp[white].tolist():
            counts[(s_, len(TRAITS))] = counts.get((s_, len(TRAITS)), 0) + 1
        for v in self.found.values():
            v.count = 0
        self.new = []
        last, self._last = self._last, counts
        for (s_, t), n in counts.items():
            spc = species[s_]
            trait = self.trait_keys[t]
            k = (spc.key, trait)
            v = self.found.get(k)
            if v is None:
                if trait != "white" and (n < MIN_PLANTS or patches[(s_, t)] < MIN_PATCHES
                                         or last.get((s_, t), 0) < MIN_PLANTS):
                    continue
                if trait == "white":
                    i = np.flatnonzero(white & (sp == s_))[0]
                else:
                    i = np.flatnonzero((mine == t) & (sp == s_))[0]
                v = self.found[k] = Variety(k, variety_name(spc, trait), world.day,
                                            (int(st.x[slots[i]]), int(st.y[slots[i]])))
                self.new.append(v)
                world.events.emit("variety_found", int(st.x[slots[i]]), int(st.y[slots[i]]), spc.key)
            v.count = n
            v.peak = max(v.peak, n)
            v.last_seen = world.day

    def of_species(self, key):
        return [v for v in self.found.values() if v.key[0] == key]

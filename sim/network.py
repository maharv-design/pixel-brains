"""The underground network (PLAN.md 17): fungi linking tree roots below ground.

Most trees live with a partner fungus (mycorrhiza). Its threads wrap the tree's roots and run
through the soil: the tree pays it sugar, and the fungus brings back water and nutrients from
far more soil than the roots could reach. One fungus wraps the roots of many trees, so the trees
end up linked. The mushrooms you see are only where it comes up to drop spores.

Two kinds of partner fungus, as in real forests and meadows:

  * Ectomycorrhizal fungi (Fly Agaric, Chanterelle, King Bolete: the mushrooms whose hosts are
    trees) wrap the roots of pines, spruce, oak and aspen, and put up mushrooms.
  * Arbuscular fungi ("am") grow inside the root cells of most grasses, wildflowers, ferns,
    shrubs and cacti, and of maple, juniper and willow. They're the most common kind on Earth,
    and they never make mushrooms: only a root sample shows them. (Sedges and water plants
    mostly do without; so do they here.)

Each has a mycelium: how much of it there is in each patch of soil (CELL x CELL tiles).

  * It spreads. A colony starts where spores land among its host trees (or under its
    mushrooms), thickens toward what the roots in that patch can feed, and creeps into
    neighboring patches that have host roots: a few patches a year, so an old forest is
    threaded through and a young grove isn't yet. Without hosts it dies back; a fire kills
    most of it.
  * Sugar moves through it, step by step (message passing on a grid graph): from grown trees
    in the sun to shaded seedlings of its host trees, which then get shaded out far less.
    Well established, though how much moves is argued about.
  * Water moves through it: linked trees suffer less in a drought. Well established.
  * A drought signal moves through it: patches where linked trees are already drying send it
    on, a few patches a day. Trees hearing it get it as an extra input to their brains
    (sim/brain.py). Whether trees really "warn" each other is debated; here the instinct
    ignores it, and evolution decides whether listening pays off.

How much a plant gains depends on the soil (`soil_gain`): the fungus mostly trades nitrogen and
phosphorus, so the partnership pays most on poor ground and hardly at all on rich ground,
where the plant could get them itself.

The plants read it through `link`, `helped` and `heard` (one value per plant); the journal and
the lab through `sample` and `stats`.
"""
import numpy as np

CELL = 4                  # tiles per side of a patch of soil
SPREAD = 0.03             # chance a day that the mycelium creeps into a neighboring patch with roots
GROW = 0.02               # how fast it thickens toward what the roots in a patch can feed (per day)
FADE = 0.985              # per day, where no host roots are left
SPORES = 2                # new colonies per fungus per day, where spores land among host roots
FIRE_LEFT = 0.3           # share left alive, deep down, where a fire burned
THREADS = 0.15            # thick enough to see in a root sample, and for a tree to count as linked
FRUIT = 0.25              # thick enough to put up mushrooms
SUGAR_STEPS = 6           # message passing steps a day
SUGAR_KEEP = 0.9          # share kept each step (the fungus uses the rest)
SUGAR_FULL = 3.0          # sugar at which a seedling gets all the help it can
SIGNAL_STEPS = 3          # patches a drought signal travels a day
SIGNAL_KEEP = 0.85        # share of the signal passed on from patch to patch
SIGNAL_FADE = 0.6         # share of yesterday's signal still there today
HELP_SAVES = 0.7          # how much of the shading-out a fully helped seedling escapes
WATER_SAVES = 0.35        # how much of the drought risk a well linked tree escapes
AM = "am"                 # the arbuscular fungi: not a species, no mushrooms
AM_NAME = "Arbuscular fungi"
AM_FORMS = ("grass", "flower", "fern", "bush", "cushion", "cactus", "yucca", "tree", "conifer")
AM_SPREAD, AM_SPORES = 0.08, 8   # (everywhere in the soil already: it colonizes fast)
AM_GAIN = 0.5             # its help is smaller than a tree fungus's (grasses need less of it)
COLORS = {"amanita": (225, 70, 55), "chanterelle": (245, 185, 60), "bolete": (190, 125, 80),
          AM: (120, 205, 215)}
OTHER = (200, 200, 220)


def _sum4(a):
    """Each patch's four neighbors added up (on the last two axes)."""
    out = np.zeros_like(a)
    out[..., 1:, :] += a[..., :-1, :]
    out[..., :-1, :] += a[..., 1:, :]
    out[..., :, 1:] += a[..., :, :-1]
    out[..., :, :-1] += a[..., :, 1:]
    return out


def _max4(a):
    out = np.zeros_like(a)
    np.maximum(out[..., 1:, :], a[..., :-1, :], out=out[..., 1:, :])
    np.maximum(out[..., :-1, :], a[..., 1:, :], out=out[..., :-1, :])
    np.maximum(out[..., :, 1:], a[..., :, :-1], out=out[..., :, 1:])
    np.maximum(out[..., :, :-1], a[..., :, 1:], out=out[..., :, :-1])
    return out


def components(mask):
    """Connected patches (4 neighbors) of a 2D mask: labels (-1 outside), by label propagation
    with pointer jumping. Plain numpy, since scipy isn't around."""
    h, w = mask.shape
    big = h * w
    lab = np.where(mask, np.arange(big).reshape(h, w), big)
    while True:
        m = lab.copy()
        np.minimum(m[1:, :], lab[:-1, :], out=m[1:, :])
        np.minimum(m[:-1, :], lab[1:, :], out=m[:-1, :])
        np.minimum(m[:, 1:], lab[:, :-1], out=m[:, 1:])
        np.minimum(m[:, :-1], lab[:, 1:], out=m[:, :-1])
        m = np.where(mask, m, big)
        flat = m.ravel()
        inside = flat < big
        flat[inside] = flat[flat[inside]]            # jump: take your label's label
        if np.array_equal(m, lab):
            break
        lab = m
    return np.where(mask, lab, -1)


def soil_gain(fertility):
    """How much of the network's help a plant gets, by how rich the soil is: all of it on poor
    ground, little on rich ground (it can get the nitrogen and phosphorus itself there)."""
    return np.clip(1.25 - 1.1 * fertility, 0.15, 1.0)


class Network:
    def __init__(self, world):
        self.world = world
        sl = world.species_list
        tree = {s.key for s in sl if s.form_info.tree}
        self.fungi = [f for f in world.fungi if sl[f].hosts and all(k in tree for k in sl[f].hosts)]
        self.keys = [sl[f].key for f in self.fungi] + [AM]
        self.index = {f: k for k, f in enumerate(self.fungi)}       # species number -> fungus
        F = len(self.keys)
        self.host = np.zeros((len(sl), F), bool)       # species s partners with fungus k
        for k, f in enumerate(self.fungi):
            for key in sl[f].hosts:
                if key in world.sp_index:
                    self.host[world.sp_index[key], k] = True
        ecm = self.host.any(1)
        for i, s in enumerate(sl):
            if not s.fungus and not ecm[i] and s.form in AM_FORMS and not (s.aquatic or s.floating):
                self.host[i, F - 1] = True
        self.is_host = self.host.any(1)
        self.gain = np.array([1.0] * len(self.fungi) + [AM_GAIN], np.float32)
        self.spread = np.array([SPREAD] * len(self.fungi) + [AM_SPREAD], np.float32)[:, None, None]
        self.spores = [SPORES] * len(self.fungi) + [AM_SPORES]
        self.h, self.w = -(-world.height // CELL), -(-world.width // CELL)
        shape = (F, self.h, self.w)
        self.myc = np.zeros(shape, np.float32)        # how much mycelium in each patch, 0..1
        self.roots = np.zeros(shape, np.float32)      # host roots in each patch (grown-tree equivalents)
        self.sugar = np.zeros(shape, np.float32)      # sugar on its way through the threads
        self.help = np.zeros(shape, np.float32)       # how much a shaded seedling there gets, 0..1
        self.signal = np.zeros(shape, np.float32)     # the drought signal, 0..1
        self.need = np.zeros(shape, np.float32)       # shaded young host trees in each patch
        self.dry = np.zeros(shape, np.float32)        # share of linked trees drying out
        self.shown = set()                            # fungi drawn by the overlay (set by main.py)
        self.rng = np.random.default_rng(world.seed * 41 + 3)
        self._burn_seen = 0
        self._stats = {}

    # --- once a day ---

    def day_steps(self):
        """A day underground, in a few pieces (a generator, for the world's chores)."""
        w = self.world
        st = w.store
        slots = st.living()
        sp = st.sp[slots]
        keep = self.is_host[sp]
        slots, sp = slots[keep], sp[keep]
        age, mature = st.age[slots], w.SP_MATURE[sp]
        x, y = st.x[slots].astype(np.int64), st.y[slots].astype(np.int64)
        grown = age >= mature
        size = st.size[slots].astype(np.float32) * w.SP_HEIGHT[sp] / 5      # (a grass has small roots)
        weight = np.where(grown, 1.0, np.where(age >= mature * 0.25, 0.4, 0.15)) * size * size
        cell = (y // CELL) * self.w + x // CELL
        shade = w.shade[y, x]
        source = grown * size * size * (1 - 0.5 * shade)                     # sugar from trees in the sun
        need = ~grown * np.clip(shade - w.SP_SHADE[sp], 0, 1)                 # seedlings in too much shade
        thirst = w.SP_WATER[sp] - (w.moisture[y, x] + w.climate.wetness)
        drying = (thirst > 0.25) & (w.climate.wetness < 0)
        n = self.h * self.w
        F = len(self.keys)
        src = np.zeros((F, self.h, self.w), np.float32)
        count = np.zeros((F, self.h, self.w), np.float32)
        for k in range(F):
            sel = self.host[sp, k]
            c = cell[sel]
            self.roots[k] = np.bincount(c, weight[sel], n).reshape(self.h, self.w)
            src[k] = np.bincount(c, source[sel], n).reshape(self.h, self.w)
            self.need[k] = np.bincount(c, need[sel], n).reshape(self.h, self.w)
            count[k] = np.bincount(c, minlength=n).reshape(self.h, self.w)
            self.dry[k] = np.bincount(c, drying[sel], n).reshape(self.h, self.w)
        self.dry = np.where(count > 0, self.dry / np.maximum(count, 1), 0).astype(np.float32)
        yield

        self._grow(st, sp)
        yield

        # Sugar: each step, every patch keeps some and shares some with its neighbors, through
        # as much mycelium as there is (no threads, no flow), and the trees in the sun add more.
        s = self.sugar
        myc = self.myc
        for _ in range(SUGAR_STEPS):
            s = SUGAR_KEEP * myc * (0.4 * s + 0.15 * _sum4(s)) + 0.1 * src
        self.sugar = s.astype(np.float32)
        self.help = (np.clip(s / SUGAR_FULL, 0, 1) * np.clip(myc / FRUIT, 0, 1)).astype(np.float32)
        # The drought signal: starts where linked trees are drying, and hops from patch to patch
        # along the threads, weaker each hop.
        linked = myc > THREADS
        sig = np.maximum(self.signal * SIGNAL_FADE, self.dry * linked)
        for _ in range(SIGNAL_STEPS):
            sig = np.maximum(sig, SIGNAL_KEEP * _max4(sig)) * linked
        self.signal = sig.astype(np.float32)
        self._stats.clear()

    def _grow(self, st, sp):
        w = self.world
        feed = 1 - np.exp(-self.roots / 1.5)                  # what the roots in a patch can feed
        wet = float(np.clip(1 + w.climate.wetness, 0.3, 1.5))  # (dry soil: it grows slowly)
        has = self.myc > 0.01
        front = ~has & (feed > 0) & (_max4(self.myc) > 0.2) & (self.rng.random(self.myc.shape) < self.spread * wet)
        myc = np.where(has, np.where(feed > 0, self.myc + GROW * wet * (feed - self.myc), self.myc * FADE), 0)
        myc[front] = 0.05
        # New colonies: under its mushrooms, and where spores land among host roots.
        living = st.living()
        for k in range(len(self.keys)):
            if k < len(self.fungi):
                mush = living[st.sp[living] == self.fungi[k]]
                if len(mush):
                    cy, cx = st.y[mush] // CELL, st.x[mush] // CELL
                    here = feed[k, cy, cx] > 0
                    myc[k, cy[here], cx[here]] = np.maximum(myc[k, cy[here], cx[here]], 0.1)
            spots = np.flatnonzero(feed[k] > 0)
            if len(spots):
                pick = spots[self.rng.integers(0, len(spots), self.spores[k])]
                flat = myc[k].ravel()
                flat[pick] = np.maximum(flat[pick], 0.05)
        # Fire: most of it dies where the ground burned since we last looked.
        fires = getattr(w, "fires", None)
        if fires is not None:
            fresh = fires.burned_day > self._burn_seen
            if fresh.any():
                hh, ww = self.h * CELL, self.w * CELL
                pad = np.zeros((hh, ww), bool)
                pad[:fresh.shape[0], :fresh.shape[1]] = fresh
                burned = pad.reshape(self.h, CELL, self.w, CELL).any(axis=(1, 3))
                myc[:, burned] *= FIRE_LEFT
            self._burn_seen = w.day
        self.myc = np.clip(myc, 0, 1).astype(np.float32)

    # --- what one plant gets (arrays of species, x, y) ---

    def _per_plant(self, grid, sp, x, y, gain=False):
        out = np.zeros(len(sp), np.float32)
        i = np.flatnonzero(self.is_host[sp])
        if len(i):
            vals = grid[:, y[i] // CELL, x[i] // CELL].T          # (n, fungi)
            vals = vals * self.host[sp[i]]
            if gain:
                vals = vals * self.gain
            out[i] = vals.max(1)
        return out

    def link(self, sp, x, y):
        """How strongly each plant is linked (0 for plants with no partner fungus here)."""
        return self._per_plant(self.myc, sp, x, y)

    def watered(self, sp, x, y):
        """How much water and nutrients each plant gets through its fungus (0..1, before the soil
        decides how much that matters: soil_gain)."""
        return self._per_plant(self.myc, sp, x, y, gain=True)

    def helped(self, sp, x, y):
        """How much sugar the network passes each plant, if it's a seedling in shade (0..1)."""
        return self._per_plant(self.help, sp, x, y, gain=True)

    def heard(self, sp, x, y):
        """The drought signal each plant hears through its roots (0..1)."""
        return self._per_plant(self.signal, sp, x, y)

    def fruit_mask(self, f):
        """Tiles where fungus f's mycelium is thick enough to put up mushrooms."""
        k = self.index[f]
        m = np.repeat(np.repeat(self.myc[k] > FRUIT, CELL, 0), CELL, 1)
        return m[:self.world.height, :self.world.width]

    def thick_mask(self):
        """Tiles where any mushroom fungus's mycelium is thick (where Indian pipe can live)."""
        m = np.repeat(np.repeat((self.myc[:len(self.fungi)] > FRUIT).any(0), CELL, 0), CELL, 1)
        return m[:self.world.height, :self.world.width]

    # --- for the lab and the journal ---

    def sample(self, tx, ty):
        """A root sample: per fungus, how thick its threads are here; what flows."""
        cy, cx = ty // CELL, tx // CELL
        return {"threads": {key: float(self.myc[k, cy, cx]) for k, key in enumerate(self.keys)},
                "sugar": float(self.help[:, cy, cx].max()) if len(self.keys) else 0.0,
                "signal": float(self.signal[:, cy, cx].max()) if len(self.keys) else 0.0}

    def stats(self, key):
        """For one fungus: its separate networks, the trees linked, the biggest network, the
        hubs (patches with several big trees, thickly threaded), and what's moving."""
        hit = self._stats.get(key)
        if hit is not None:
            return hit
        k = self.keys.index(key)
        linked = self.myc[k] > THREADS
        lab = components(linked)
        trees = np.where(linked, self.roots[k], 0)
        ids, inv = np.unique(lab[linked], return_inverse=True)
        per = np.bincount(inv, trees[linked]) if len(ids) else np.zeros(0)
        size = np.bincount(inv) if len(ids) else np.zeros(0, int)
        real = size >= 3
        hit = self._stats[key] = {
            "networks": int(real.sum()),
            "trees": int(round(float(per[real].sum()))) if len(per) else 0,
            "biggest": int(round(float(per.max()))) if len(per) else 0,
            "area": int(linked.sum()),
            "hubs": int(((self.roots[k] >= 3) & (self.myc[k] > 0.6)).sum()),
            "helping": int(round(float((self.need[k] * (self.help[k] > 0.2)).sum()))),
            "signal": int((self.signal[k] > 0.3).sum()),
        }
        return hit

    def color(self, key):
        return COLORS.get(key, OTHER)

    def name(self, key, journal=None):
        """What you call a fungus: the arbuscular ones by their group (a root sample shows them;
        there's no mushroom to identify), a mushroom fungus by its name once you've identified it."""
        if key == AM:
            return AM_NAME
        if journal is None or journal.known(key):
            return self.world.species_list[self.world.sp_index[key]].name
        return "Unknown fungus"

    def overlay(self, terrain, world):
        """The overlay picture (per tile RGBA): the fungi you've traced, as threads in their
        colors; a drought signal shows as a pale glow along them."""
        h, w = world.height, world.width
        rgba = np.zeros((h, w, 4), np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        noise = (((xx * 73856093) ^ (yy * 19349663)) % 1000) / 1000.0
        best = np.zeros((h, w), np.float32)
        for k, key in enumerate(self.keys):
            if key not in self.shown:
                continue
            d = np.repeat(np.repeat(self.myc[k], CELL, 0), CELL, 1)[:h, :w]
            d = (d + np.roll(d, 2, 0) + np.roll(d, -2, 0) + np.roll(d, 2, 1) + np.roll(d, -2, 1)) / 5
            take = d > best
            best = np.where(take, d, best)
            rgba[take, :3] = np.array(self.color(key)) * 0.55 + 115     # pale, so it shows against autumn leaves
        thread = noise < best * 0.75
        rgba[..., :3] = np.where(thread[..., None], rgba[..., :3], rgba[..., :3] * 0.6)
        rgba[..., 3] = np.where(best > 0.04, np.where(thread, 245, 40 + 60 * np.clip(best * 2, 0, 1)), 0)
        shown = [k for k, key in enumerate(self.keys) if key in self.shown]
        if shown:
            sig = np.repeat(np.repeat(self.signal[shown].max(0), CELL, 0), CELL, 1)[:h, :w]
            glow = (sig > 0.15) & (best > 0.04)
            rgba[glow, :3] = rgba[glow, :3] * 0.5 + 127
        return rgba

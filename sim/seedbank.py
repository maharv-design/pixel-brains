"""The seed bank: seeds waiting in the soil. Pure data, no drawing.

Most seeds that land never sprout: the ground is taken, it's the wrong season, or it's too
shady. For some species (annuals, fireweed, meadow grass: the `bank` field, in days) those
seeds don't just vanish: they wait in the soil for months or years, slowly dying off.

  Deposit     - a banking species' seed that lands on soil and doesn't sprout joins the bank
                there. An annual that dies at the first frosts leaves its last seeds too.
  Waiting     - every few days some of the waiting seeds die (rot, mice, old age), so each kind
                keeps for about its `bank` days on average.
  Sprouting   - every day a few of them try to come up. Annuals mostly come back this way each
                spring. Disturbance wakes them: fresh ash after a fire, mud left by a flood, and
                open ground where a plant has just died, so a burn or a flood flat flushes with
                wildflowers, fireweed and sunflowers.

This is why an annual meadow survives a bad year, and why a burned slope turns pink so fast:
the seeds were already there.
"""
import numpy as np

from sim import genes as G

CAP = 30                 # most seeds of one kind waiting on one tile
SAMPLE = 40000           # tiles looked at each day (a random sample)
CELL = 16                # the genes of waiting seeds are kept as an average per 16x16 tiles


class SeedBank:
    def __init__(self, world):
        sl = world.species_list
        h, w = world.height, world.width
        self.world = world
        self.species = [i for i, s in enumerate(sl) if s.bank > 0]
        self.row_of = np.full(len(sl), -1, np.int64)
        self.row_of[self.species] = np.arange(len(self.species))
        self.longevity = np.array([sl[i].bank for i in self.species], np.float64)
        self.annual = np.array([sl[i].annual for i in self.species], bool)
        self.seeds = np.zeros((len(self.species), h, w), np.uint8)
        ch, cw = -(-h // CELL), -(-w // CELL)
        self.gsum = np.zeros((len(self.species), ch, cw, G.N), np.float64)
        self.gw = np.zeros((len(self.species), ch, cw), np.float64)
        # Brains can't be averaged (an average of two networks is neither), so each patch keeps
        # the brain of one seed left there, picked at random among all of them.
        self.brains = np.zeros((len(self.species), ch, cw, G.TOTAL - G.N), np.float32)

    def deposit(self, sp, tx, ty, n=1, genes=None, brains=None):
        """Seeds of species sp (arrays) waiting at tiles (tx, ty) from now on, with their trait
        genes and brains: an array (a row per seed) or a function giving the rows for some of
        them (so only the few brains that get kept are ever copied)."""
        rows = self.row_of[sp]
        keep = rows >= 0
        if not keep.any():
            return
        r, y, x = rows[keep], ty[keep], tx[keep]
        cur = self.seeds[r, y, x].astype(np.int32)
        self.seeds[r, y, x] = np.minimum(CAP, cur + n).astype(np.uint8)
        if genes is not None:
            cy, cx = y // CELL, x // CELL
            g = genes[keep]
            np.add.at(self.gsum, (r, cy, cx), g[:, :G.N].astype(np.float64) * n)
            np.add.at(self.gw, (r, cy, cx), n)
            if brains is not None:
                take = np.flatnonzero(self.world.rng.random(len(r)) < n / np.maximum(self.gw[r, cy, cx], 1e-9))
                if len(take):
                    rows = np.flatnonzero(keep)[take]
                    self.brains[r[take], cy[take], cx[take]] = brains(rows) if callable(brains) else brains[rows]

    def _genes(self, k, tx, ty, rng):
        """Genes for seeds coming up out of the bank: the average of what was left there (and
        the brain of one of them)."""
        cy, cx = ty // CELL, tx // CELL
        w = self.gw[k, cy, cx]
        mean = self.gsum[k, cy, cx] / np.maximum(w, 1e-9)[:, None]
        mean[w <= 0] = 0
        return G.mutate(np.concatenate([mean.astype(np.float32), self.brains[k, cy, cx]], 1), rng)

    def new_day(self, rng):
        """All of today's seed bank work at once."""
        for _ in self.day_steps(rng):
            pass

    def day_steps(self, rng):
        """Some waiting seeds die, and some come up. Done on a random sample of tiles each day
        (with the odds scaled up to match), which is much cheaper than visiting every tile."""
        world = self.world
        day = world.day
        n = world.width * world.height
        m = min(n, SAMPLE)
        pick = np.zeros(n, bool)                         # (the same as np.unique, but much faster)
        pick[rng.integers(0, n, m)] = True
        idx = np.flatnonzero(pick)
        yield
        scale = n / len(idx)
        w = world.width
        ty, tx = (idx // w).astype(np.int32), (idx % w).astype(np.int32)
        spring = world.climate.phase(day + 0.5) < 0.22
        burn = world.fires.recent(tx, ty, day)
        silt = world.floods.recent_silt(tx, ty, day)
        wake = (1 + 12 * burn + 6 * silt) * np.where(world._occ[ty, tx] == 0, 2.0, 0.4)
        if day % 10 == 0:                                # old deposits count for less and less
            self.gsum *= 0.85
            self.gw *= 0.85
        for k, sp in enumerate(self.species):
            flat = self.seeds[k].ravel()
            have = flat[idx]
            on = have > 0
            if not on.any():
                continue
            i, b = idx[on], have[on].astype(np.float64)
            die = rng.random(len(i)) < np.minimum(1.0, b / self.longevity[k] * scale)
            base = (0.05 if spring else 0.003) if self.annual[k] else 0.0015
            go = ~die & (rng.random(len(i)) < np.minimum(0.9, base * scale * wake[on]))
            flat[i[die | go]] -= 1
            if go.any():
                gx, gy = tx[on][go], ty[on][go]
                world._sprout(np.full(int(go.sum()), sp, np.int64), gx, gy, banked=False,
                              genes=self._genes(k, gx, gy, rng))
            yield

    def at(self, tx, ty):
        """[(species, seeds)] waiting on one tile."""
        sl = self.world.species_list
        return [(sl[sp], int(self.seeds[k, ty, tx])) for k, sp in enumerate(self.species)
                if self.seeds[k, ty, tx]]

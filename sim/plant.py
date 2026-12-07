"""Plants, stored for speed.

All plants live in one PlantStore: a set of numpy arrays with one slot per plant (species, tile,
age, lifespan, vigor...). The daily rules (sim/world.py) update a whole batch of slots at once
with array math instead of looping over plants one by one in Python, which is 20-50x faster
and lets the world hold many more plants. A dead plant's slot is reused by a new one.

A Plant object is a thin handle onto one slot, for the code that looks at one plant at a time
(drawing, the inspector): plant.age, plant.stage, plant.growth... read straight from the arrays.
Things that never change (species, tile, lifespan, vigor) are also kept on the handle itself,
so reading them is as fast as before.
"""
import math

import numpy as np

from sim import genes as G


class PlantStore:
    def __init__(self, capacity=4096):
        self.n = 0                       # slots in use so far (some may be free again)
        self.free = []                   # slots of dead plants, ready for reuse
        self.objs = [None] * capacity    # slot -> Plant handle (None when free)
        self.alive = np.zeros(capacity, bool)
        self.sp = np.zeros(capacity, np.int16)       # species index (World.species_list)
        self.x = np.zeros(capacity, np.int16)
        self.y = np.zeros(capacity, np.int16)
        self.size = np.ones(capacity, np.int8)
        self.age = np.zeros(capacity, np.int32)
        self.life = np.ones(capacity, np.int32)
        self.vigor = np.ones(capacity, np.float32)
        self.born = np.zeros(capacity, np.int32)     # the day it sprouted
        self.genes = np.zeros((capacity, G.N), np.float32)       # trait genes: offsets from the wild type (sim/genes.py)
        self.brain = np.zeros((capacity, G.TOTAL - G.N), np.float32)   # its brain's weights (sim/brain.py)
        self.effort = np.full((capacity, 4), 0.25, np.float32)   # its brain's latest choice (sim/brain.py)

    ARRAYS = ("alive", "sp", "x", "y", "size", "age", "life", "vigor", "born", "genes", "brain", "effort")

    def _grow(self):
        cap = len(self.alive) * 2
        for name in self.ARRAYS:
            old = getattr(self, name)
            shape = (cap,) + old.shape[1:]
            new = np.zeros(shape, old.dtype) if name != "size" else np.ones(shape, old.dtype)
            new[:len(old)] = old
            setattr(self, name, new)
        self.objs += [None] * (cap - len(self.objs))

    def add(self, plant, sp_index, day, genes=None):
        """genes: a whole row (traits, then brain), as sim/genes.py makes them."""
        if self.free:
            slot = self.free.pop()
        else:
            if self.n == len(self.alive):
                self._grow()
            slot = self.n
            self.n += 1
        self.alive[slot] = True
        self.sp[slot] = sp_index
        self.x[slot], self.y[slot] = plant.x, plant.y
        self.size[slot] = 1
        self.life[slot] = plant.lifespan
        self.vigor[slot] = plant.vigor
        self.born[slot] = day
        if genes is None:
            self.genes[slot], self.brain[slot] = 0, 0
        else:
            self.genes[slot], self.brain[slot] = genes[:G.N], genes[G.N:]
        self.effort[slot] = 0.25
        self.objs[slot] = plant
        return slot

    def remove(self, slot):
        self.alive[slot] = False
        self.objs[slot] = None
        self.free.append(slot)

    def living(self):
        """Slots of all living plants (in slot order)."""
        return np.flatnonzero(self.alive[:self.n])


class Plant:
    __slots__ = ("id", "species", "x", "y", "size", "lifespan", "vigor", "alive", "slot", "_store", "_age")
    _next_id = 0

    def __init__(self, species, x, y, lifespan, vigor, store, sp_index, day, age=0, genes=None):
        self.id = Plant._next_id
        Plant._next_id += 1
        self.species = species
        self.x, self.y = x, y      # the footprint's top tile (smallest x and y)
        self.size = 1              # grows to species.size at maturity, if there's room
        self.lifespan = lifespan
        self.vigor = vigor         # how big this one can get (good spot + good genes): ~0.6 .. 1.3
        self.alive = True
        self._store = store
        self._age = age            # only used once it has died (its slot then belongs to another)
        self.slot = store.add(self, sp_index, day, genes)
        store.age[self.slot] = age

    @property
    def age(self):
        """In days (ticks)."""
        return int(self._store.age[self.slot]) if self.alive else self._age

    @property
    def genes(self):
        return self._store.genes[self.slot] if self.alive else np.zeros(G.N, np.float32)

    @property
    def brain(self):
        """Its brain's weights (sim/brain.py): one row of brain.P numbers."""
        return self._store.brain[self.slot] if self.alive else None

    @property
    def effort(self):
        """How its brain is splitting its effort right now: shares of grow, roots, seeds, harden."""
        return self._store.effort[self.slot] if self.alive else np.full(4, 0.25, np.float32)

    @property
    def hue(self):
        """Which color step its flowers have drifted to (0 = the usual color)."""
        return G.hue_bin(self._store.genes[self.slot]) if self.alive else 0

    def died(self):
        self._age = self.age
        self.alive = False
        self._store.remove(self.slot)

    @property
    def stage(self):
        age, mature = self.age, self.species.mature_age
        if age < mature * 0.25:
            return "sprout"
        if age < mature:
            return "young"
        if age > self.lifespan * 0.85:
            return "old"
        return "mature"

    @property
    def growth(self):
        """How big it has grown: 1.0 is a typical grown-up. Like real trees, it keeps growing
        all its life, fast when young and slower later, so the oldest trees are the giants."""
        years = self.age / (self.species.mature_age * 2.5)
        return self.vigor * (0.3 + 1.3 * (1 - math.exp(-years)))

    def tiles(self):
        for dy in range(self.size):
            for dx in range(self.size):
                yield self.x + dx, self.y + dy

    @property
    def center(self):
        """Middle of the footprint, in continuous tile coordinates."""
        return self.x + self.size / 2, self.y + self.size / 2

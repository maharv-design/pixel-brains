"""A daily head count of the plants, by kind (grasses, trees...), kept for the population graph.

Kinds rather than species, so the graph never gives away a plant you haven't identified."""
import numpy as np

import config
from sim.species import SPECIES

GROUPS = [   # (name, forms, colour on the graph)
    ("Grasses & sedges", ("grass", "sedge", "reed"), (196, 186, 92)),
    ("Flowers & herbs", ("flower", "fern", "cushion", "cactus", "yucca"), (226, 128, 176)),
    ("Shrubs", ("bush",), (150, 196, 96)),
    ("Broadleaf trees", ("tree",), (84, 168, 72)),
    ("Conifers", ("conifer",), (60, 120, 100)),
    ("Water plants", ("emergent", "lily"), (90, 170, 210)),
    ("Mushrooms", ("mushroom",), (214, 160, 110)),
]
KEEP_YEARS = 12


class Census:
    def __init__(self):
        self.members = [[k for k, sp in SPECIES.items() if sp.form in forms] for _, forms, _ in GROUPS]
        self.days = []
        self.rows = []               # one count per group, per day

    def record(self, world):
        c = world.counts
        self.days.append(world.day)
        self.rows.append([sum(c[k] for k in keys) for keys in self.members])
        cut = len(self.days) - KEEP_YEARS * config.DAYS_PER_YEAR
        if cut > 0:
            del self.days[:cut], self.rows[:cut]

    def table(self):
        """(days, counts) as arrays: counts has one column per group."""
        if not self.rows:
            return np.zeros(0), np.zeros((0, len(GROUPS)))
        return np.array(self.days), np.array(self.rows, dtype=np.float64)

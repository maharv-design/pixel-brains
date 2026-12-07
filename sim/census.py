"""A daily head count of the plants, by kind (grasses, trees...), kept for the population graph.

Kinds rather than species, so the graph never gives away a plant you haven't identified."""
import numpy as np

import config
from sim.species import SPECIES

GROUPS = [   # (name, colour on the graph): each form says which group it counts in (sim/forms.py)
    ("Grasses & sedges", (196, 186, 92)),
    ("Flowers & herbs", (226, 128, 176)),
    ("Shrubs", (150, 196, 96)),
    ("Broadleaf trees", (84, 168, 72)),
    ("Conifers", (60, 120, 100)),
    ("Water plants", (90, 170, 210)),
    ("Mushrooms", (214, 160, 110)),
]
KEEP_YEARS = 12


class Census:
    def __init__(self):
        self.members = [[k for k, sp in SPECIES.items() if sp.form_info.group == name] for name, _ in GROUPS]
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

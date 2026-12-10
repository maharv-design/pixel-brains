"""The sea as something you study (PLAN.md, The beach and the sea): what a jar of sea water
tells you. sim/shore.py is the shore itself; this is the water off it. Pure data.

  Stretches - the coast is split into stretches (a beach, a cove, a rocky point), each named
              the first time you study a jar from it: Gull Beach, Kelp Point. Point at the sea
              and press E to fill a jar, as for a lake or river.
  The jar   - its temperature, how salty it is, how clear, its nutrients, oxygen and pH, the
              currents where you filled it, and (at the lab, sim/plankton.py) the plankton in
              it, counted under the microscope.
  Currents  - two at once. The coastal current runs along the shore: in spring and summer the
              north winds drive it south (as the California Current does), in winter it turns
              and runs north close in (the Davidson Current). And the tide: flooding in toward
              the shore as it rises, ebbing out as it falls, slack at the turn.
  Upwelling - those spring and summer winds push the surface water offshore, and cold water
              wells up from the deep to take its place: cold, salty, full of nutrients, low in
              oxygen and a little acid. A week or so later the diatoms bloom, then the copepods
              and krill that eat them, and the fish, seabirds, seals and whales that eat those.
              (More fish for the animals: sim/critter_sea.py.)
  Rivers    - off a river's mouth the water is fresher, muddier and richer: its plume,
              biggest after rain.
  Storms    - stir up the sand and mud, and cloud the water for days.
  Red tide  - in a warm, calm spell at the end of summer, after the upwelling slackens, the
              dinoflagellates can bloom; some make toxins that build up in mussels and clams.
"""
import math
import random

import numpy as np

from sim import plankton
from sim.shore import TIDE_PERIOD, _box_mean, tide
from sim.things import compass

SPACING = 40                  # tiles of coast between the middles of two stretches
NAME_WORDS = ["Gull", "Kelp", "Seal", "Driftwood", "Sanderling", "Otter", "Agate", "Cormorant", "Murre",
              "Puffin", "Whale", "Sand Dollar", "Anemone", "Tern", "Pelican", "Heron", "Osprey", "Limpet",
              "Fog", "Surf", "Barnacle", "Oystercatcher", "Grebe", "Mussel", "Eelgrass", "Sea Lion"]
ROCKY_ENDS = ["Point", "Head", "Rocks", "Point", "Reef"]
SANDY_ENDS = ["Beach", "Cove", "Bay", "Beach", "Strand"]


class Ocean:
    def __init__(self, world):
        t, shore, rv = world.terrain, world.shore, world.rivers
        self.has_sea = bool(shore.has_sea)
        self.upwell = 0.0          # 0..1: cold deep water welling up along the coast
        self.bloom = 0.1           # 0..1: how thick the diatoms are
        self.redtide = 0.0         # 0..1: a dinoflagellate bloom
        self.storm = 0.0           # 0..1: sand and mud stirred up by rough seas (fades over days)
        self.along = 0.0           # m/s the coastal current runs (+ south along the coast, - north)
        self.anchors = np.zeros((0, 2), np.float32)
        self.names = []
        if not self.has_sea:
            return
        # The stretches: points spread out along the shoreline (each as far as can be from the
        # ones chosen already), and every bit of coast belongs to the nearest.
        coast = np.argwhere(shore.shoreline)[:, ::-1].astype(np.float32)        # (x, y)
        rng = np.random.default_rng(world.seed * 31 + 9)
        picks = [coast[int(rng.integers(len(coast)))]]
        d = np.hypot(*(coast - picks[0]).T)
        while d.max() > SPACING:
            p = coast[int(np.argmax(d))]
            picks.append(p)
            d = np.minimum(d, np.hypot(*(coast - p).T))
        self.anchors = np.array(picks, np.float32)
        near = self._nearest(coast)
        words = NAME_WORDS[:]
        random.Random(world.seed * 31 + 9).shuffle(words)
        rock = shore.rock[coast[:, 1].astype(int), coast[:, 0].astype(int)]
        self.rocky = np.zeros(len(picks), np.float32)
        self.down = np.zeros((len(picks), 2), np.float32)      # along the coast, the southward way
        for k in range(len(picks)):
            mine = near == k
            self.rocky[k] = float(rock[mine].mean()) if mine.any() else 0.0
            pts = coast[mine]
            ax = np.array([1.0, 0.0], np.float32)
            if len(pts) > 2:
                c = np.cov((pts - pts.mean(0)).T)
                vals, vecs = np.linalg.eigh(c)
                ax = vecs[:, int(np.argmax(vals))].astype(np.float32)
            if ax[0] + ax[1] < -1e-3 or (abs(ax[0] + ax[1]) <= 1e-3 and ax[0] - ax[1] < 0):
                ax = -ax                                  # (south: down the screen)
            self.down[k] = ax
            ends = ROCKY_ENDS if self.rocky[k] > 0.45 else SANDY_ENDS
            word = words[k % len(words)] + (f" {k // len(words) + 1}" if k >= len(words) else "")
            self.names.append(f"{word} {ends[k % len(ends)]}")
        # River mouths: river tiles beside the sea, and how big each river is.
        mouths = []
        sea_near = np.zeros_like(t.sea)
        sea_near[1:] |= t.sea[:-1]
        sea_near[:-1] |= t.sea[1:]
        sea_near[:, 1:] |= t.sea[:, :-1]
        sea_near[:, :-1] |= t.sea[:, 1:]
        for i, flat in enumerate(rv.tiles.tolist()):
            y, x = divmod(flat, world.width)
            if sea_near[y, x] and not t.sea[y, x]:
                mouths.append((x + 0.5, y + 0.5, i))
        self.mouths = mouths
        big = max([float(rv.mean[i]) for _, _, i in mouths], default=1.0)
        self.mouth_size = [math.sqrt(float(rv.mean[i]) / big) if big > 0 else 0 for _, _, i in mouths]
        self.deep_near = _box_mean(shore.deep.astype(np.float32), 6)

    def _nearest(self, pts):
        d = np.hypot(pts[:, None, 0] - self.anchors[None, :, 0], pts[:, None, 1] - self.anchors[None, :, 1])
        return np.argmin(d, 1)

    # --- which bit of sea is this? ---

    def stretch_at(self, tx, ty):
        """The stretch of coast a sea tile is off (an index), or None away from the sea."""
        if not self.has_sea or not len(self.anchors):
            return None
        return int(self._nearest(np.array([[tx + 0.5, ty + 0.5]], np.float32))[0])

    def name(self, k):
        return self.names[k] if 0 <= k < len(self.names) else "The sea"

    # --- day by day ---

    def new_day(self, world):
        if not self.has_sea:
            return
        from sim.weather import RAIN, STORM
        c = world.climate
        phase = c.phase(world.day + 0.5)
        rng = random.Random(world.seed * 7919 + world.day)
        # Upwelling: spring and summer, when the north wind blows (it slackens for a few days
        # now and then when the wind drops or turns).
        season = math.sin(math.pi * (phase - 0.05) / 0.55) if 0.05 < phase < 0.6 else 0.0
        target = max(0.0, season) * (0.35 + 0.65 * c.wind)
        if rng.random() < 0.1:
            target *= 0.2
        was = self.upwell
        self.upwell += 0.35 * (target - self.upwell)
        light = max(0.0, c.day_length(world.day + 0.5) - 0.35) / 0.25    # (little bloom in the dark winter)
        self.bloom += 0.12 * (min(1.0, (self.upwell * 1.2 + 0.1) * min(1.0, light)) - self.bloom)
        calm = c.wind < 0.45 and c.weather != STORM
        if 0.42 < phase < 0.75 and self.upwell < 0.3 and calm:
            self.redtide = min(1.0, self.redtide + 0.07)
        else:
            self.redtide = max(0.0, self.redtide * 0.85 - 0.02)
        rough = 1.0 if c.weather == STORM else 0.4 if c.weather == RAIN and c.wind > 0.6 else 0.0
        self.storm = max(self.storm * 0.6, rough)
        if season > 0.05:
            self.along = 0.08 + 0.35 * self.upwell                 # south
        elif phase > 0.65 or phase < 0.05:
            self.along = -(0.06 + 0.3 * c.wind)                    # north, close in (winter)
        else:
            self.along = 0.03
        if self.upwell > 0.45 >= was:
            c.note("Cold water is welling up along the coast")
        if self.redtide > 0.5 and self.redtide - 0.07 <= 0.5:
            c.note("A red tide is blooming off the coast")

    @property
    def richness(self):
        """How much fish the sea feeds today, against an ordinary year (0.7 .. 1.3)."""
        return 0.7 + 0.6 * min(1.0, self.bloom + 0.3 * getattr(self, "upwell", 0.0))

    # --- a jar ---

    def _plume(self, world, x, y):
        """(how much of a river's fresh water is here 0..1, its mud, nutrients, warmth)."""
        rv, wh = world.rivers, world.water
        best = (0.0, 0.0, 0.0, 10.0)
        tot = 0.0
        for (mx, my, i), size in zip(self.mouths, self.mouth_size):
            d = math.hypot(mx - x, my - y)
            if d > 14:
                continue
            surge = min(3.0, float(rv.flow[i]) / max(1e-6, float(rv.mean[i])))
            p = size * surge * math.exp(-d / 5)
            if p > best[0]:
                best = (p, float(wh.mud[i]), float(wh.nutr[i]), float(wh.temp[i]))
            tot += p
        return (min(1.0, tot * 0.6),) + best[1:]

    def reading(self, world, tx, ty, time):
        """How the sea is here right now (what a jar would show at the lab)."""
        k = self.stretch_at(tx, ty)
        if k is None:
            return None
        c, shore, t = world.climate, world.shore, world.terrain
        x, y = tx + 0.5, ty + 0.5
        phase = c.phase(time)
        plume, r_mud, r_nutr, r_temp = self._plume(world, x, y)
        rocky = float(self.rocky[k])
        up, chl, red, storm = self.upwell, self.bloom, self.redtide, self.storm
        temp = 11.0 + 2.5 * math.sin(2 * math.pi * (phase - 0.2)) + 0.3 * c.anomaly - 4.0 * up
        temp += plume * (r_temp - temp) * 0.5
        salt = 32.6 + 0.8 * up - 14.0 * plume
        nutr = min(1.0, 0.15 + 0.7 * up + 0.5 * plume * r_nutr + 0.1 * storm)
        mud = min(1.0, 0.05 + 0.5 * storm * (1 - 0.5 * rocky) + plume * r_mud * 0.8)
        oxygen = max(0.3, min(1.0, 0.97 - 0.35 * up + 0.05 * chl - 0.1 * red))
        ph = 8.1 - 0.3 * up + 0.1 * chl - 0.1 * plume
        # The currents: along the coast, and the tide in or out (strongest at mid-tide).
        rate = (tide(time + 0.005) - tide(time - 0.005)) / 0.01        # tide levels a day
        tidal = min(0.6, 0.075 * abs(rate))
        e = 0.3
        gx = shore.edge_at(t, x + e, y) - shore.edge_at(t, x - e, y)      # (out to sea)
        gy = shore.edge_at(t, x, y + e) - shore.edge_at(t, x, y - e)
        dx, dy = self.down[k] * (1 if self.along >= 0 else -1)
        return {"stretch": k, "temp": temp, "salt": salt, "nutr": nutr, "mud": mud, "oxygen": oxygen, "ph": ph,
                "chl": chl, "upwell": up, "redtide": red, "plume": plume, "rocky": rocky,
                "deep": float(self.deep_near[ty, tx]), "phase": phase,
                "along": abs(self.along), "along_to": compass(float(dx), float(dy)),
                "tidal": tidal, "tide_way": "slack" if tidal < 0.06 else "flooding" if rate > 0 else "ebbing",
                "tide_to": compass(-gx, -gy) if rate > 0 else compass(gx, gy), "tide": tide(time)}


# --- in words, for the journal ---

def current_words(r):
    """"0.3 m/s south" and "ebbing, 0.4 m/s out to the west" and the like."""
    along = f"{r['along']:.1f} m/s {r['along_to']}" if r["along"] >= 0.05 else "hardly moving"
    if r["tide_way"] == "slack":
        tidal = "slack water"
    else:
        tidal = f"{r['tide_way']}, {r['tidal']:.1f} m/s " + ("in" if r["tide_way"] == "flooding" else "out")
    return along, tidal


def sea_words(r):
    return {
        "temp": f"{r['temp']:.0f} \N{DEGREE SIGN}C",
        "salt": f"{r['salt']:.1f}",          # (parts per thousand)
        "clarity": "murky" if r["mud"] > 0.5 else "cloudy" if r["mud"] > 0.25 else "clear",
        "nutrients": "high" if r["nutr"] > 0.6 else "medium" if r["nutr"] > 0.35 else "low",
        "oxygen": f"{100 * r['oxygen']:.0f}%",
        "ph": f"{r['ph']:.1f}",
        "plankton": "bloom" if r["chl"] > 0.6 or r["redtide"] > 0.5 else "plenty" if r["chl"] > 0.3 else "sparse",
    }


def sea_verdict(r, life=None):
    """One line on what a jar of sea water means."""
    bad = plankton.harmful(life or {})
    if bad:
        return f"Toxic plankton: {bad[0][0].name} in numbers that matter. Shellfish here aren't safe to eat."
    if r["redtide"] > 0.5:
        return "A red tide: dinoflagellates have taken over the warm, calm water."
    if r["plume"] > 0.35:
        return "River water: fresher, muddier and richer than the open sea, off a river's mouth."
    if r["upwell"] > 0.45:
        return "Upwelling: cold, deep water full of nutrients. The diatoms are blooming and the coast will feed well."
    if r["mud"] > 0.5:
        return "Stirred up by rough seas: sand and mud in the water."
    if r["chl"] < 0.2:
        return "Winter water: cold, clear and quiet, with little plankton."
    return "Ordinary coastal water, with a fair mix of plankton."

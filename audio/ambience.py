"""What the world around you sounds like right now, as levels 0..1 for each ambient layer.

Each level comes from what's near the player and from the weather and the time of day. The
sound board fades every looped layer toward its level, so the sound changes smoothly as you
walk from a meadow into the woods, down to a river, or as rain moves in.

A new layer: add a function here that returns its level, add it to LAYERS, and give it a loop
in data/sounds.toml under [ambient.<name>].
"""
import numpy as np

from sim.terrain import LAKE, RIVER

NEAR = 7                 # tiles around the player that count as "here"


def _around(a, tx, ty, r=NEAR):
    h, w = a.shape[:2]
    return a[max(0, ty - r):min(h, ty + r + 1), max(0, tx - r):min(w, tx + r + 1)]


class Surroundings:
    """The handful of facts the layers need, worked out once per update."""

    def __init__(self, world, player, atmosphere):
        t = world.terrain
        tx, ty = player.tile
        self.live = atmosphere.weather_shows                  # fast speeds: the world goes quiet
        _, day = atmosphere.light_color(world)
        self.day = day * atmosphere.daynight + (1 - atmosphere.daynight)
        tod = world.time % 1.0
        length = world.climate.day_length(world.time)
        self.dusk = max(0.0, 1 - min(abs(tod - (0.5 + length / 2)), abs(tod - (0.5 - length / 2))) / 0.06)
        self.rain = atmosphere.rain
        self.snow = atmosphere.snow
        self.wind = world.climate.wind
        self.temp = world.temperature_now(tx, ty)
        kind = _around(t.kind, tx, ty)
        self.river = float(np.mean(kind == RIVER)) if kind.size else 0.0
        self.lake = float(np.mean(kind == LAKE)) if kind.size else 0.0
        self.sea = float(t.sea_dist[ty, tx]) if 0 <= ty < t.height and 0 <= tx < t.width else 999.0   # tiles to the sea
        occ = _around(world._occ, tx, ty)
        self.cover = float(np.mean(occ >= 3)) if occ.size else 0.0    # bushes and trees
        self.grass = float(np.mean((occ >= 1) & (occ <= 2))) if occ.size else 0.0
        wet = _around(world.moisture, tx, ty, 4)
        self.wet = float(np.mean(wet > 0.8)) if wet.size else 0.0
        heat = _around(world.fires.heat, tx, ty, 14)
        self.fire = float(np.mean(heat > 0)) if heat.size else 0.0
        # Your camp (sim/camp.py): the campfire close by.
        camp = getattr(world, "camp", None)
        f = camp.fire if camp is not None else None
        state = f.state(world.time) if f is not None else "out"
        near = float(np.hypot(f.x + 0.5 - player.x, f.y + 0.5 - player.y)) if f is not None else 99.0
        self.campfire = ramp(10 - near, 0, 8) * (1.0 if state == "burning" else 0.25 if state == "embers" else 0.0)


def ramp(v, lo, hi):
    """0 below lo, 1 above hi, a straight line between."""
    return min(1.0, max(0.0, (v - lo) / (hi - lo)))


def rain(s):
    return s.rain


def campfire(s):
    """Your own little fire: crackles and pops, only heard close to it."""
    return s.campfire ** 1.5



def wind(s):
    return ramp(s.wind, 0.15, 0.9) * (0.6 + 0.4 * s.cover) + 0.5 * s.snow


def river(s):
    return ramp(s.river, 0.0, 0.12)


def lake(s):
    return ramp(s.lake, 0.02, 0.3) * (1 - 0.5 * ramp(s.river, 0, 0.1)) * ramp(s.sea, 3, 8)   # (the surf drowns it out)


def surf(s):
    """Waves on the beach: loud at the water's edge, carrying a long way inland."""
    return ramp(18 - s.sea, 0, 16) ** 1.5


def crickets(s):
    return (1 - s.day) * ramp(s.grass, 0.1, 0.5) * ramp(s.temp, 10, 18) * (1 - s.rain)


def frogs(s):
    return max(1 - s.day, s.dusk) * ramp(s.wet + s.lake, 0.05, 0.3) * ramp(s.temp, 8, 14) * (1 - 0.6 * s.rain)


def fire(s):
    return ramp(s.fire, 0.0, 0.05)


LAYERS = {"rain": rain, "wind": wind, "river": river, "lake": lake, "surf": surf,
          "crickets": crickets, "frogs": frogs, "fire": fire, "campfire": campfire}


def levels(world, player, atmosphere):
    """{layer: 0..1} right now."""
    s = Surroundings(world, player, atmosphere)
    return {name: max(0.0, min(1.0, f(s))) * s.live for name, f in LAYERS.items()}


def ground(world, player):
    """What you're walking on, for footsteps."""
    tx, ty = player.tile
    t = world.terrain
    if world.on_stones(tx, ty):
        return "stone"
    if world.is_wet(tx, ty):
        return "water"
    if world.temperature_now(tx, ty) < 0.5:
        return "snow"
    if t.beach[ty, tx] or t.dunes[ty, tx]:
        return "sand"
    if world.trails.on_trail[ty, tx]:
        return "trail"
    if world.shade[ty, tx] > 0.45:
        return "leaves"
    return "grass"

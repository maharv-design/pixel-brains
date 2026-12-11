"""Plant pixel art, drawn by code from each species' data (no image files).

Every plant gets two images of the same size that share one anchor point:
  flat    - things lying on the ground (grass carpet, leaf rosettes, shadows). Drawn first.
  upright - things that stick up (blades, stems, bushes, trees). Depth-sorted with the player,
            so you can walk behind a tree.
The anchor is the pixel that sits on the middle of the plant's footprint.

Images are cached per (species, stage, footprint size, variant, light): plants on a slope facing
the light are drawn brighter, on the shady side darker, so hills show even under a meadow.
"""
import math
import random
from dataclasses import replace

import numpy as np
import pygame

import config
from sim.genes import flower as gene_flower
from sim.forms import FORMS
from sim.things import RIBBONS

TW, TH = config.TILE_W, config.TILE_H
VARIANTS = 3                    # different-looking versions of each plant, so fields aren't uniform
OLD_TINT = (150, 125, 70)       # old plants fade toward this
BARK = (96, 66, 40)


class Art:
    def __init__(self, w, h, anchor):
        self.flat = pygame.Surface((w, h), pygame.SRCALPHA)
        self.upright = pygame.Surface((w, h), pygame.SRCALPHA)
        self.anchor = anchor


class PlantArt:
    def __init__(self):
        self.cache = {}

    def boulder(self, rock, light=1.0):
        """Boulders get the same treatment: a few shapes, lit by the slope they sit on."""
        step = max(-LIGHT_STEPS, min(LIGHT_STEPS, round((light - 1) * 0.7 / LIGHT_STEP)))
        key = ("boulder", rock.id % VARIANTS, step)
        art = self.cache.get(key)
        if art is None:
            if step:
                base = self.boulder(rock)
                art = Art.__new__(Art)
                art.anchor = base.anchor
                art.flat = brighten(base.flat, 1 + step * LIGHT_STEP)
                art.upright = brighten(base.upright, 1 + step * LIGHT_STEP)
            else:
                art = draw_boulder(random.Random(str(key[:2])), rock.id % VARIANTS)
            self.cache[key] = art
        return art

    def thing(self, thing, light=1.0):
        """Art for anything on a tile that isn't a plant (boulders, the lab, logs, cairns...)."""
        if thing.kind == "boulder":
            return self.boulder(thing, light)
        step = max(-LIGHT_STEPS, min(LIGHT_STEPS, round((light - 1) * 0.5 / LIGHT_STEP)))
        if thing.kind == "lab":
            key, step = ("lab",), 0                              # stands on flat ground
        elif thing.kind == "log":
            key = ("log", thing.axis, thing.rot, thing.bark, thing.id % VARIANTS)
        elif thing.kind == "marker":
            key = ("marker", thing.color_index, thing.direction)
        elif thing.kind == "jam":
            key = ("jam", thing.axis, thing.bark, thing.id % VARIANTS)
        elif thing.kind == "snag":
            key = ("snag", thing.form, round(thing.height * 5) / 5, thing.rot, thing.id % VARIANTS)
        elif thing.kind == "chair":
            key = ("chair", thing.facing)
        elif thing.kind == "campfire":
            key = ("campfire", getattr(thing, "laid", True), thing.id % VARIANTS)
        else:
            key = (thing.kind, thing.id % VARIANTS)
        full = key + (step,)
        art = self.cache.get(full)
        if art is None:
            base = self.cache.get(key + (0,))
            if base is None:
                rng = random.Random(str(key))
                if thing.kind == "lab":
                    base = draw_lab()
                elif thing.kind == "log":
                    base = draw_log(rng, thing.axis, thing.rot, thing.bark or BARK)
                elif thing.kind == "cairn":
                    base = draw_cairn(rng)
                elif thing.kind == "stones":
                    base = draw_stones(rng)
                elif thing.kind == "jam":
                    base = draw_jam(rng, thing.axis, thing.bark or BARK)
                elif thing.kind == "snag":
                    base = draw_snag(rng, thing.form, thing.height, thing.rot)
                elif thing.kind == "signpost":
                    base = draw_signpost(rng)
                elif thing.kind == "chair":
                    base = draw_camp(thing.facing)
                elif thing.kind == "campfire":
                    base = draw_fire_ring(rng, key[1])
                else:
                    base = draw_marker(RIBBONS[thing.color_index], thing.direction)
                self.cache[key + (0,)] = base
            if step:
                art = Art.__new__(Art)
                art.anchor = base.anchor
                art.flat = brighten(base.flat, 1 + step * LIGHT_STEP)
                art.upright = brighten(base.upright, 1 + step * LIGHT_STEP)
            else:
                art = base
            self.cache[full] = art
        return art

    def get(self, plant, light=1.0, look="green"):
        # Ground-hugging grass takes the full slope lighting, taller plants about half of it.
        if plant.species.form != "grass":
            light = 1 + (light - 1) * 0.5
        step = max(-LIGHT_STEPS, min(LIGHT_STEPS, round((light - 1) / LIGHT_STEP)))
        # Trees keep growing, so their size is part of the key (in steps of 10%).
        grow = round(plant.growth, 1) if plant.species.form in GROWING else None
        if look == "hidden" or (plant.species.fungus and plant.stage in ("sprout", "young")):
            return EMPTY                         # out of season (or a fungus not yet fruiting)
        hue = getattr(plant, "hue", 0) if plant.species.flower_color else 0          # drifted flower color (sim/genes.py)
        key = (plant.species.key, plant.stage, plant.size, plant.id % VARIANTS, grow, look, step, hue)
        art = self.cache.get(key)
        if art is None:
            if step:
                base = self.get(plant, 1.0, look)
                art = Art.__new__(Art)
                art.anchor = base.anchor
                art.flat = brighten(base.flat, 1 + step * LIGHT_STEP)
                art.upright = brighten(base.upright, 1 + step * LIGHT_STEP)
            else:
                sp = plant.species
                leaf = sp.leaf_color if plant.stage != "old" else mix(sp.leaf_color, OLD_TINT, 0.45)
                if look != "green" or sp.bloom != "summer":
                    leaf, sp = seasonal(sp, leaf, look)
                    if leaf is None and plant.stage == "sprout":
                        leaf = shade(BARK, 1.2)                # a bare little twig
                if hue and sp.flower_color:
                    sp = replace(sp, flower_color=gene_flower(sp.flower_color, hue))
                draw = DRAWERS[sp.form]
                rng = random.Random(str(key[:4]))
                if grow is None:
                    art = draw(sp, plant.stage, plant.size, leaf, rng)
                else:
                    art = draw(sp, plant.stage, plant.size, leaf, rng, grow)
            self.cache[key] = art
        return art


EMPTY = Art(1, 1, (0, 0))       # nothing to see
BUD = (172, 206, 96)            # fresh spring leaves
DORMANT = (168, 148, 100)       # winter straw


def seasonal(sp, leaf, look):
    """Leaf color (None = no leaves) and species data (flowers removed out of season) for a look."""
    no_flowers = replace(sp, flower_color=None) if sp.form in ("flower", "bush", "cushion", "lily", "sedge", "grass", "emergent", "cactus", "yucca") else sp
    if look == "bloom":
        return leaf, sp
    if look == "leafy":                                         # in leaf, but not in flower
        return leaf, no_flowers
    if look == "green" and sp.bloom == "autumn":
        return leaf, no_flowers
    if look == "budding":
        return mix(leaf, BUD, 0.55), no_flowers
    if look == "turning":
        return mix(leaf, sp.fall_color or DORMANT, 0.5), no_flowers
    if look == "autumn":
        return sp.fall_color or DORMANT, no_flowers
    if look == "bare":
        return None, no_flowers
    if look == "dormant":
        return mix(leaf, DORMANT, 0.75), no_flowers
    return leaf, sp


GROWING = {k for k, f in FORMS.items() if f.tree}   # forms that keep getting bigger all their life
LIGHT_STEP = 0.05               # plant brightness comes in steps of 5% ...
LIGHT_STEPS = 6                 # ... up to 30% brighter or darker


def brighten(surf, f):
    out = surf.copy()
    rgb = pygame.surfarray.pixels3d(out)
    rgb[...] = np.clip(rgb * f, 0, 255).astype(np.uint8)
    del rgb
    return out


# --- color helpers ---

def clamp(color):
    return tuple(max(0, min(255, int(v))) for v in color)


def shade(color, f):
    return clamp(v * f for v in color)


def mix(a, b, t):
    return clamp(a[i] * (1 - t) + b[i] * t for i in range(3))


# --- shape helpers ---

def put(surf, x, y, color):
    if 0 <= x < surf.get_width() and 0 <= y < surf.get_height():
        surf.set_at((int(x), int(y)), color)


def blob(surf, rng, cx, cy, rx, ry, color, holes=0.0):
    """A lumpy leafy ellipse, lit from the top-left, with a darker lower rim."""
    for y in range(int(cy - ry) - 1, int(cy + ry) + 2):
        for x in range(int(cx - rx) - 1, int(cx + rx) + 2):
            nx, ny = (x - cx) / rx, (y - cy) / ry
            d = nx * nx + ny * ny
            if d > 1 + rng.uniform(-0.2, 0.05):      # ragged edge
                continue
            if holes and rng.random() < holes:       # gaps (old, thinning plants)
                continue
            light = 1.0 - 0.22 * nx - 0.3 * ny + rng.uniform(-0.07, 0.07)
            if d > 0.7 and ny > -0.2:
                light *= 0.82
            put(surf, x, y, shade(color, light))


def ground_shadow(surf, cx, cy, rx, ry):
    pygame.draw.ellipse(surf, (0, 0, 0, 70), pygame.Rect(cx - rx, cy - ry, rx * 2, ry * 2))


# --- one drawer per growth form ---

GRASS_STYLES = {   # name: (height of the tallest blades when grown, carpet?, blades when grown)
    "round": (5, True, 14), "short": (3, True, 12), "bunch": (7, False, 20),
    "tall": (9, True, 12), "turkeyfoot": (11, True, 12), "plume": (10, True, 13),
}


def draw_grass(sp, stage, size, leaf, rng):
    """Grasses. Sod grasses make a ragged patch a bit bigger than one tile, so neighbors merge
    into one meadow (no tile-shaped squares); bunchgrasses make a separate tuft. Tall grasses
    stand up out of the sward, and grown ones carry seed heads in summer (each its own shape)."""
    style = sp.crown if sp.crown in GRASS_STYLES else "round"
    top, carpet, most = GRASS_STYLES[style]
    W, H = TW + 6, TH + 5 + top
    cx, cy = W // 2, H - TH // 2 - 2
    art = Art(W, H, (cx, cy))
    grown = {"sprout": 0.3, "young": 0.6, "mature": 1.0, "old": 0.9}[stage]
    if carpet:
        rx, ry = {"sprout": (2.5, 1.3), "young": (6.0, 3.0), "mature": (10.0, 5.0), "old": (9.0, 4.5)}[stage]
        if style == "tall" or style == "turkeyfoot" or style == "plume":
            rx, ry = rx * 0.75, ry * 0.75                       # tall grasses: a looser sward
    else:
        rx, ry = 4.5 * grown + 0.5, 2.2 * grown + 0.3
    patch = []
    for y in range(int(cy - ry) - 1, int(cy + ry) + 2):
        for x in range(int(cx - rx) - 1, int(cx + rx) + 2):
            d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            if rng.random() < 1.5 - d:          # always inside, fading out past the edge
                patch.append((x, y))
                if stage != "sprout" and (carpet or d < 0.6):
                    put(art.flat, x, y, shade(leaf, rng.uniform(0.75 if not carpet else 0.8, 1.0)))
    blades = max(3, round(most * grown))
    tallest = max(2, round(top * grown))
    tips = []
    for _ in range(blades):
        x, y = rng.choice(patch)
        if style == "bunch":                    # a tuft: blades fan out from the middle
            x, y = cx + rng.randint(-2, 2), cy + rng.randint(-1, 0)
            lean = rng.choice((-3, -2, -1, 0, 1, 2, 3))
        else:
            lean = rng.choice((-1, 0, 0, 1))    # some blades bend a little
        h = rng.randint(max(1, tallest // 2), tallest)
        for i in range(h):
            t = i / max(h - 1, 1)
            bx = x + round(lean * t * t * (1.5 if style == "bunch" else 1)) if h > 2 else x
            put(art.upright, bx, y - i, shade(leaf, 1.0 + 0.1 * t))
        tips.append((x + (lean if h > 2 else 0), y - h + 1))
    if stage == "mature" and sp.flower_color:
        head = sp.flower_color
        rng.shuffle(tips)
        for x, y in tips[:{"short": 4, "bunch": 5, "turkeyfoot": 2}.get(style, 3)]:
            if style == "tall":                 # timothy: a stiff little cylinder
                for i in range(3):
                    put(art.upright, x, y - 1 - i, shade(head, 1.0 - 0.08 * i))
            elif style == "turkeyfoot":         # big bluestem: three prongs
                for i in (1, 2, 3):
                    put(art.upright, x, y - i, head)
                put(art.upright, x - 1, y - 2, shade(head, 0.85))
                put(art.upright, x + 1, y - 3, shade(head, 0.85))
            elif style == "plume":              # bluejoint: a soft nodding plume
                for dx, dy in ((0, -1), (0, -2), (1, -2), (0, -3), (1, -3), (1, -4)):
                    put(art.upright, x + dx, y + dy, shade(head, 1.05 if dy < -2 else 0.9))
            elif style == "short":              # blue grama: a sideways eyelash
                put(art.upright, x, y - 1, head)
                put(art.upright, x + 1, y - 1, head)
                put(art.upright, x + 1, y, shade(head, 0.8))
            else:                               # airy seed sprays
                for dx, dy in ((0, -1), (-1, -2), (1, -2)):
                    put(art.upright, x + dx, y + dy, shade(head, 1.0 + 0.1 * dy))
    return art


def draw_flower(sp, stage, size, leaf, rng):
    if sp.crown == "spike":
        return _spike(sp, stage, leaf, rng)
    if sp.crown == "pipe":
        return _pipe(sp, stage, rng)
    H = TH + 10
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    for _ in range({"sprout": 2, "young": 5, "mature": 7, "old": 5}[stage]):
        put(art.flat, cx + rng.randint(-3, 3), cy + rng.randint(-1, 1), shade(leaf, rng.uniform(0.8, 1.0)))
    if stage == "sprout":
        put(art.upright, cx, cy, shade(leaf, 1.2))
        put(art.upright, cx, cy - 1, shade(leaf, 1.2))
        return art
    if sp.flower_color is None:                                # out of season: just stems
        for _ in range(3):
            x, base = cx + rng.randint(-4, 4), cy + rng.randint(-1, 2)
            for i in range(rng.randint(2, 5)):
                put(art.upright, x, base - i, shade(leaf, 0.85))
        return art
    petal = sp.flower_color if stage == "mature" else mix(sp.flower_color, OLD_TINT, 0.6)
    for _ in range({"young": 2, "mature": 4, "old": 3}[stage]):
        x, base = cx + rng.randint(-4, 4), cy + rng.randint(-1, 2)
        h = rng.randint(2, 4) if stage == "young" else rng.randint(4, 8)
        for i in range(h):
            put(art.upright, x, base - i, shade(leaf, 0.9))
        tip = base - h
        if stage == "young":
            put(art.upright, x, tip, shade(leaf, 1.3))          # a green bud
        else:
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                put(art.upright, x + dx, tip + dy, petal)
            put(art.upright, x, tip, (250, 220, 90) if stage == "mature" else petal)
    return art


def _pipe(sp, stage, rng):
    """Indian pipe: a little clump of waxy white stems, no green anywhere, each bent over at the
    top into a nodding bell. Old ones stand up straight and turn black."""
    H = TH + 10
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    white = sp.leaf_color
    if stage == "old":
        white = mix(white, (40, 34, 36), 0.75)
    if stage == "sprout":
        put(art.upright, cx, cy, white)
        put(art.upright, cx, cy - 1, shade(white, 0.9))
        return art
    for k in range({"young": 3, "mature": 5, "old": 4}[stage]):
        x, base = cx - 2 + k + rng.randint(-1, 1), cy + rng.randint(-1, 1)
        h = rng.randint(2, 3) if stage == "young" else rng.randint(4, 6)
        for i in range(h):
            put(art.upright, x, base - i, shade(white, 0.92 + 0.04 * (i % 2)))
        top = base - h
        if stage == "old":                                      # upright seed capsule
            put(art.upright, x, top, shade(white, 0.8))
            put(art.upright, x, top - 1, shade(white, 0.7))
            continue
        d = 1 if k % 2 else -1                                  # the bell nods to one side
        put(art.upright, x, top, shade(white, 1.05))
        put(art.upright, x + d, top, shade(sp.flower_color or white, 1.0))
        put(art.upright, x + d, top + 1, shade(sp.flower_color or white, 0.85))
    return art


def _spike(sp, stage, leaf, rng):
    """Fireweed: a few tall, leafy stems, each topped with a spike of magenta flowers that open
    from the bottom up (buds at the tip). Old plants carry white seed fluff instead."""
    H = TH + 16
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    for _ in range({"sprout": 2, "young": 4, "mature": 6, "old": 5}[stage]):
        put(art.flat, cx + rng.randint(-3, 3), cy + rng.randint(-1, 1), shade(leaf, rng.uniform(0.75, 0.95)))
    if stage == "sprout":
        for i in range(3):
            put(art.upright, cx, cy - i, shade(leaf, 1.15))
        return art
    stems = {"young": 2, "mature": 3, "old": 3}[stage]
    for k in range(stems):
        x, base = cx + rng.randint(-4, 4), cy + rng.randint(-1, 2)
        h = rng.randint(4, 6) if stage == "young" else rng.randint(9, 14)
        for i in range(h):
            put(art.upright, x, base - i, shade(leaf, 0.85 if i % 2 else 0.95))
            if i % 3 == 1 and i < h * 0.6:                       # narrow leaves along the stem
                side = 1 if (i // 3) % 2 else -1
                put(art.upright, x + side, base - i, shade(leaf, 1.1))
        if stage == "young" or sp.flower_color is None:
            put(art.upright, x, base - h, shade(leaf, 1.25))
            continue
        top = base - h
        spike = max(3, h // 2)
        for i in range(spike):
            y = top + i
            if stage == "old":                                  # gone to seed: silky white fluff
                if rng.random() < 0.7:
                    put(art.upright, x + rng.choice((-1, 1)), y, (236, 232, 226))
                continue
            if i < 2:
                put(art.upright, x, y, shade(sp.flower_color, 0.7))    # buds at the tip
            else:
                put(art.upright, x - 1 if i % 2 else x + 1, y, sp.flower_color)
                put(art.upright, x, y, shade(sp.flower_color, 1.15 if i % 2 else 0.9))
    return art


def draw_bush(sp, stage, size, leaf, rng):
    """Bushes, by style (species.crown): "round" (a leafy mound), "spreading" (a low prickly mat,
    common juniper), "arching" (a loose thicket of canes, rose), "stems" (upright colored stems
    under the leaves, red-osier dogwood). Flowers or berries in season."""
    style = sp.crown
    H = 18
    W = TW + 8 if style == "spreading" else TW
    cx, cy = W // 2, H - TH // 2
    art = Art(W, H, (cx, cy))
    twig = sp.bark_color or BARK
    if stage == "sprout":
        for dx, dy in ((0, 0), (-1, -1), (1, -1), (0, -2)):
            put(art.upright, cx + dx, cy + dy, shade(leaf, 1.1))
        return art
    grown = stage != "young"
    if style == "spreading":
        rx, ry = (4.5, 2.0) if not grown else (9.0, 3.4)
    elif style == "stems":
        rx, ry = (3.0, 2.2) if not grown else (5.0, 3.5)
    else:
        rx, ry = (3.5, 2.5) if not grown else (6, 4.5)
    if leaf is None and style == "stems":                      # winter: a thicket of bright stems
        for k in range(7):
            x0 = cx + (k - 3) * rx * 0.28 + rng.uniform(-0.5, 0.5)
            lean = (x0 - cx) / rx * 0.5 + rng.uniform(-0.1, 0.1)
            length = ry * 2.2 * rng.uniform(0.6, 1.0)
            for i in range(int(length)):
                put(art.upright, x0 + lean * i, cy - i, shade(twig, 0.8 + 0.35 * i / length))
        return art
    if leaf is None:                                           # winter: a tangle of bare twigs
        upright = False
        for _ in range(int(rx * 3)):
            a = rng.uniform(math.pi * 0.35, math.pi * 0.65) if upright else rng.uniform(math.pi * 0.15, math.pi * 0.85)
            for i in range(int(ry * (2.2 if upright else 1.6))):
                put(art.upright, cx + math.cos(a) * i * rx / ry, cy - math.sin(a) * i, shade(twig, 1.1))
        return art
    ground_shadow(art.flat, cx, cy, int(rx) + 1, 2)
    holes = 0.18 if stage == "old" else 0
    if style == "stems":                                       # colored stems showing below the leaves
        for _ in range(7):
            x = cx + rng.randint(-int(rx), int(rx))
            for i in range(int(ry * 1.2)):
                put(art.upright, x + (i // 4) * (1 if x > cx else -1), cy - i, shade(twig, rng.uniform(0.9, 1.1)))
        blob(art.upright, rng, cx, cy - ry * 1.4, rx, ry * 0.8, leaf, holes=holes + 0.1)
    elif style == "arching":                                   # canes arching out past the leaves
        blob(art.upright, rng, cx, cy - ry + 1, rx * 0.85, ry, leaf, holes=holes + 0.12)
        for _ in range(5):
            d = rng.choice((-1, 1))
            for i in range(int(rx * 1.3)):
                t = i / (rx * 1.3)
                put(art.upright, cx + d * i, cy - ry * 1.6 * math.sin(t * math.pi * 0.9) + 1, shade(leaf, 0.85))
    elif style == "spreading":                                 # a low prickly mat, scaly
        blob(art.upright, rng, cx, cy - ry + 1.5, rx, ry, leaf, holes=holes)
        for _ in range(3):                                     # lumpy, not a flat puddle
            blob(art.upright, rng, cx + rng.uniform(-rx * 0.6, rx * 0.6), cy - ry - rng.uniform(0, 1.5),
                 rx * 0.35, ry * 0.7, shade(leaf, rng.uniform(1.0, 1.12)))
        w, h = art.upright.get_size()
        for _ in range(40):
            x, y = rng.randrange(w), rng.randrange(h)
            if art.upright.get_at((x, y)).a:
                art.upright.set_at((x, y), shade(leaf, rng.choice((0.75, 1.25))))
    else:
        blob(art.upright, rng, cx, cy - ry + 1, rx, ry, leaf, holes=holes)
    if stage == "mature" and sp.flower_color:                  # flowers or berries
        w, h = art.upright.get_size()
        want, tries = (16 if sp.bloom == "autumn" else 9 if style == "spreading" else 6), 0
        while want and tries < 300:
            tries += 1
            x, y = cx + rng.randint(-int(rx) + 1, int(rx) - 1), rng.randrange(h)
            if art.upright.get_at((x, y)).a:
                want -= 1
                art.upright.set_at((x, y), sp.flower_color)
                if style == "arching" and rng.random() < 0.6:  # rose: a little yellow middle
                    put(art.upright, x + 1, y, sp.flower_color)
    return art


def draw_tree(sp, stage, size, leaf, rng, grow=1.0):
    """A broadleaf tree. `grow` (from the plant's age and vigor) sets its size: saplings are
    knee-high, a typical grown oak is about 4 people tall, and the oldest ones are giants."""
    if size < sp.size and stage in ("mature", "old"):
        grow *= 0.6                                            # stunted: never had room to spread
    bark = sp.bark_color or BARK
    if sp.crown == "narrow":                                   # tall and slim (aspen)
        trunk_h = round(7 + 20 * grow)
        rx = 2 + 5.5 * grow
        ry = rx * 1.8
    elif sp.crown == "gnarled":                                # bushy to the ground, lumpy (juniper)
        trunk_h = round(6 + 20 * grow)                         # (here: the whole height)
        rx = 3 + 8 * grow
        ry = 3
    elif sp.crown == "oval":                                   # tall dense oval (maple)
        trunk_h = round(6 + 14 * grow)
        rx = 3 + 9 * grow
        ry = rx * 1.3
    elif sp.crown == "weeping":                                # wide, with hanging curtains (willow)
        trunk_h = round(5 + 13 * grow)
        rx = 3 + 11 * grow
        ry = rx * 0.7
    else:
        trunk_h = round(6 + 18 * grow)
        rx = 3 + 12 * grow
        ry = rx * 0.85
    W = int(rx * (2.5 if sp.crown == "cloud" else 2)) + 10
    H = trunk_h + int(ry * 2) + 8 + TH
    cx, cy = W // 2, H - (TH // 2) * size     # middle of a 1x1 or 2x2 footprint
    art = Art(W, H, (cx, cy))
    if stage == "sprout":
        put(art.upright, cx, cy, shade(leaf, 0.9))
        put(art.upright, cx - 1, cy - 1, shade(leaf, 1.15))
        put(art.upright, cx + 1, cy - 1, shade(leaf, 1.15))
        return art

    if sp.crown == "gnarled":
        return _gnarled(art, sp, stage, leaf, rng, grow, cx, cy, trunk_h, rx, ry, bark)
    tw = 1 if grow < 0.45 else 2 if grow < 0.8 else 3 if grow < 1.3 else 4
    if grow > 0.5:
        ground_shadow(art.flat, cx, cy, int(rx * 0.8) + 1, max(2, int(ry * 0.3)))
    for i in range(trunk_h + 2):
        for j in range(tw):
            put(art.upright, cx - tw // 2 + j, cy - i, shade(bark, 0.75 if j == tw - 1 and tw > 1 else 1.0))
        if sp.bark_color and rng.random() < 0.18:              # dark marks on pale bark
            put(art.upright, cx - tw // 2 + rng.randrange(tw), cy - i, (60, 56, 50))
    if tw > 1:
        put(art.upright, cx - tw // 2 - 1, cy, shade(bark, 0.9))   # roots
        put(art.upright, cx - tw // 2 + tw, cy, shade(bark, 0.7))

    old = stage == "old"
    crown_y = cy - trunk_h - ry + 4
    if grow > 0.8:                                             # branches showing below the crown
        for d in (-1, 1):
            for i in range(int(rx * 0.4)):
                put(art.upright, cx + d * (tw // 2 + 1 + i), crown_y + ry * 0.6 - i * 0.6, shade(bark, 0.85))
    if leaf is None:                                           # winter: bare branches
        for _ in range(4 + int(grow * 5)):
            a = rng.uniform(math.pi * 0.12, math.pi * 0.88)
            start = crown_y + ry * rng.uniform(0.1, 0.7)
            length = rng.uniform(0.6, 1.0) * max(rx, ry)
            for i in range(int(length)):
                t = i / max(length, 1)
                put(art.upright, cx + math.cos(a) * i * rx / max(rx, ry), start - math.sin(a) * i * ry / max(rx, ry),
                    shade(bark, 0.95 - 0.15 * t))
        return art
    holes = 0.18 if old else 0
    if sp.crown == "weeping":
        blob(art.upright, rng, cx, crown_y, rx, ry, leaf, holes)
        # long thin strands hanging from the crown almost to the ground
        for x in range(int(cx - rx), int(cx + rx) + 1):
            if rng.random() < 0.45:
                continue
            nx = (x - cx) / rx
            start = crown_y + ry * math.sqrt(max(0.0, 1 - nx * nx)) * 0.7
            length = (trunk_h + ry * 0.3) * rng.uniform(0.45, 0.85) * (1 - 0.35 * abs(nx))
            for i in range(int(length)):
                put(art.upright, x, start + i, shade(leaf, 1.05 - 0.25 * i / max(length, 1) - 0.1 * nx))
        return art
    if sp.crown == "cloud":
        return _cloud(art, rng, cx, crown_y, rx, ry, leaf, holes, grow)
    if sp.crown == "oval":
        return _oval(art, rng, cx, crown_y, rx, ry, leaf, holes)
    blob(art.upright, rng, cx, crown_y, rx, ry, leaf, holes)
    for _ in range(3 + int(grow * 3)):                         # lighter clumps make it look lumpy
        blob(art.upright, rng, cx + rng.uniform(-rx * 0.55, rx * 0.55), crown_y + rng.uniform(-ry * 0.55, ry * 0.2),
             rx * 0.42, ry * 0.42, shade(leaf, rng.uniform(1.02, 1.12)), holes)
    return art


def _cloud(art, rng, cx, cy, rx, ry, leaf, holes, grow):
    """A lumpy, cloud-like crown (oak): separate rounded clumps of leaves around a dome, each lit
    from the top-left with a dark underside, so you see the crown's structure."""
    n = 4 + int(grow * 4)
    lumps = []
    for k in range(n):
        a = math.pi * (0.04 + 0.92 * k / max(1, n - 1)) + rng.uniform(-0.15, 0.15)
        lumps.append((cx + math.cos(a) * rx * 0.72, cy + ry * 0.3 - math.sin(a) * ry * 0.62,
                      rx * rng.uniform(0.36, 0.48)))
    lumps.append((cx + rng.uniform(-1, 1), cy, rx * 0.5))
    for x, y, r in sorted(lumps, key=lambda l: -l[1]):
        blob(art.upright, rng, x, y + 1, r, r * 0.85, shade(leaf, 0.72), holes)     # shadowed undersides
    for x, y, r in sorted(lumps, key=lambda l: -l[1]):
        blob(art.upright, rng, x, y, r, r * 0.8, shade(leaf, rng.uniform(0.95, 1.06)), holes)
        blob(art.upright, rng, x - r * 0.3, y - r * 0.3, r * 0.45, r * 0.35, shade(leaf, 1.16), holes)
    return art


def _oval(art, rng, cx, cy, rx, ry, leaf, holes):
    """A tall, dense oval crown (maple) with a leafy texture: small clusters of leaves in light
    and shade over a darker body, and a few deep holes."""
    blob(art.upright, rng, cx, cy, rx, ry, shade(leaf, 0.84), holes)
    for _ in range(int(rx * ry * 0.9)):
        a, d = rng.uniform(0, math.tau), math.sqrt(rng.random())
        x, y = cx + math.cos(a) * d * rx * 0.95, cy + math.sin(a) * d * ry * 0.95
        if holes and rng.random() < holes:
            continue
        nx, ny = (x - cx) / rx, (y - cy) / ry
        c = shade(leaf, 1.08 - 0.25 * nx - 0.3 * ny + rng.uniform(-0.1, 0.1))
        put(art.upright, x, y, c)
        put(art.upright, x + 1, y, c)
        if rng.random() < 0.5:
            put(art.upright, x, y - 1, shade(c, 1.1))
    for _ in range(int(rx)):
        put(art.upright, cx + rng.uniform(-rx, rx) * 0.6, cy + rng.uniform(-ry, ry) * 0.5, shade(leaf, 0.6))
    return art


def _gnarled(art, sp, stage, leaf, rng, grow, cx, cy, trunk_h, rx, ry, bark):
    """A juniper: a twisting trunk that often forks, shreddy bark, and foliage in lumpy clumps
    with sky showing between them. Old ones get a dead silver branch or two."""
    old = stage == "old"
    if grow > 0.5:
        ground_shadow(art.flat, cx, cy, int(rx * 0.8) + 1, max(2, int(ry * 0.3)))
    tops = []
    stems = 1 if grow < 0.6 else rng.choice((1, 2, 2, 3))
    for k in range(stems):
        lean = (k - (stems - 1) / 2) * 0.18 + rng.uniform(-0.1, 0.1)
        phase, x = rng.uniform(0, 6.3), float(cx + (k - (stems - 1) / 2))
        h = trunk_h * rng.uniform(0.8, 1.1)
        w = 2 if grow > 0.9 and k == 0 else 1
        for i in range(int(h) + 1):
            x += lean + 0.45 * math.sin(phase + i * 0.5)          # it twists as it climbs
            for j in range(w):
                c = shade(bark, (0.75 if j == w - 1 and w > 1 else 1.0) * rng.uniform(0.85, 1.1))
                put(art.upright, x + j, cy - i, c)
        tops.append((x, cy - h))
    if grow > 0.6:                                              # crooked side branches
        for _ in range(2):
            x0, y0 = tops[0][0], cy - trunk_h * rng.uniform(0.5, 0.9)
            d = rng.choice((-1, 1))
            for i in range(int(rx * 0.6)):
                put(art.upright, x0 + d * i, y0 - i * 0.5 - 0.6 * (i % 2), shade(bark, 0.85))
    # Foliage in lumps all the way up the trunk(s), from just above the ground: an irregular,
    # broad cone, widest low down. Young trees are dense; old ones open up so the trunk shows.
    gap = 0.4 if old else 0.12 if grow > 1.0 else 0.0
    clumps = 5 + int(grow * 10)
    for c in range(clumps):
        frac = 0.12 + 0.88 * (c + rng.uniform(0, 0.8)) / clumps          # height up the tree
        if rng.random() < gap and 0.2 < frac < 0.85:
            continue                                            # a gap: the trunk shows here
        tx, ty = tops[c % len(tops)]
        y = cy - trunk_h * frac
        along = (cy - y) / max(1, cy - ty)
        x = cx + (tx - cx) * along
        spread = rx * (1.0 - 0.7 * frac)                        # how far out the tree reaches here
        width = spread * rng.uniform(0.55, 0.9) * (0.65 if old else 1.0)   # old ones open up
        blob(art.upright, rng, x + rng.uniform(-1, 1) * (spread - width), y, max(1.5, width),
             max(1.5, width * 0.6 + 0.5), shade(leaf, rng.uniform(0.9, 1.08)), 0.15 if old else 0.04)
    w, h = art.upright.get_size()
    for _ in range(int(rx * ry * 0.5)):                         # scaly texture
        x, y = rng.randrange(w), rng.randrange(h)
        if art.upright.get_at((x, y)).a and rng.random() < 0.5:
            art.upright.set_at((x, y), shade(leaf, rng.choice((0.78, 1.2))))
    if old:                                                     # a dead, silvery limb
        x0, y0 = tops[-1]
        d = rng.choice((-1, 1))
        for i in range(int(rx * 0.9)):
            put(art.upright, x0 + d * i, y0 - i * 0.7, (196, 190, 176))
    if sp.flower_color and stage in ("mature", "old"):          # blue berries
        for _ in range(10):
            x, y = rng.randrange(w), rng.randrange(h)
            if art.upright.get_at((x, y)).a and art.upright.get_at((x, y))[:3] != shade(bark, 1.0):
                art.upright.set_at((x, y), sp.flower_color)
    return art


def draw_conifer(sp, stage, size, leaf, rng, grow=1.0):
    """A conifer: a trunk under a cone of jagged tiers, lit from the left. Grows from a knee-high
    seedling to a spire several people tall; old ones get gappy. A grown ponderosa-style pine
    loses the cone shape: see _ponderosa."""
    if sp.crown == "ponderosa" and grow >= 0.75 and stage in ("mature", "old"):
        return _ponderosa(sp, stage, leaf, rng, grow)
    if sp.crown == "windswept" and stage != "sprout":
        return _windswept(sp, stage, leaf, rng, grow)
    if sp.crown == "spire":                     # spruce: slim, tall, many drooping tiers
        trunk, cone_h, r, tiers = round(1 + 3 * grow), round(8 + 40 * grow), 2 + 5 * grow, 3 + int(7 * grow)
    elif sp.crown == "lodgepole":               # lodgepole: a tall bare pole, a short narrow crown
        trunk, cone_h, r, tiers = round(2 + 22 * grow ** 1.3), round(7 + 18 * grow), 2 + 3.2 * grow, 2 + int(3 * grow)
    else:                                       # pine
        trunk, cone_h, r, tiers = round(2 + 5 * grow), round(7 + 32 * grow), 2.5 + 7 * grow, 2 + int(4 * grow)
    W = int(r * 2) + 8
    H = trunk + cone_h + 6 + TH
    cx, cy = W // 2, H - TH // 2
    art = Art(W, H, (cx, cy))
    if stage == "sprout":
        for dx, dy in ((0, 0), (0, -1), (-1, -1), (1, -1), (0, -2)):
            put(art.upright, cx + dx, cy + dy, shade(leaf, 1.15))
        return art
    if grow > 0.5:
        ground_shadow(art.flat, cx, cy, int(r * 0.8), 2 + int(grow))
    tw = 1 if grow < 0.6 else 2 if grow < 1.4 else 3
    bark = (sp.bark_color or BARK) if sp.crown == "lodgepole" else BARK
    for i in range(trunk + 1):
        for j in range(tw):
            put(art.upright, cx + j - tw // 2, cy - i, shade(bark, 0.75 if j == tw - 1 and tw > 1 else 1.0))
    holes = 0.14 if stage == "old" else 0.0
    top = cy - trunk - cone_h
    for row in range(cone_h):
        frac = (row + 1) / cone_h
        within = (frac * tiers) % 1.0                           # 0 at the top of each tier
        if sp.crown == "spire":                                 # spruce: ragged, drooping tiers
            hw = r * (0.1 + 0.9 * frac ** 0.85) * (0.5 + 0.5 * within ** 0.6) * rng.uniform(0.88, 1.1)
            if within > 0.82:
                hw += 1                                         # the tier's tips hang down
        else:
            hw = r * (0.15 + 0.85 * frac) * (0.55 + 0.45 * within)
        for x in range(int(cx - hw), int(cx + hw) + 2):
            if holes and rng.random() < holes:
                continue
            side = (x - cx) / max(hw, 1)
            light = 1.12 - 0.3 * side - ((0.25 if sp.crown == "spire" else 0.15) if within > 0.8 else 0)                 + rng.uniform(-0.06, 0.06)
            put(art.upright, x, top + row, shade(leaf, light))
    if sp.flower_color and stage in ("mature", "old"):          # berries (juniper)
        for _ in range(8):
            x, y = cx + rng.randint(-int(r), int(r)), top + rng.randint(2, max(3, cone_h - 1))
            if art.upright.get_at((int(x), int(y))).a:
                art.upright.set_at((int(x), int(y)), sp.flower_color)
    return art


def _windswept(sp, stage, leaf, rng, grow):
    """A pine shaped by the salt wind off the sea: a short, crooked trunk leaning inland and flat,
    flag-like tufts of needles streaming to one side, with a flattened top."""
    g = max(0.35, min(grow, 1.4))
    h = round(10 + 18 * g)                                    # trunk height
    W, H = round(18 + 16 * g), h + 12 + TH
    cx, cy = W // 2 - round(3 * g), H - TH // 2
    art = Art(W, H, (cx, cy))
    ground_shadow(art.flat, cx + 2, cy, round(4 + 4 * g), 2)
    bark = sp.bark_color or BARK
    x = float(cx)
    tops = []
    for i in range(h + 1):                                    # a crooked, leaning trunk
        x += 0.18 + rng.uniform(-0.25, 0.3)
        tw = 2 if g > 0.6 and i < h * 0.6 else 1
        for j in range(tw):
            put(art.upright, round(x) + j, cy - i, shade(bark, 0.8 if j else 1.0))
        if i > h * 0.35 and i % 4 == 0:
            tops.append((round(x), cy - i))
    tops.append((round(x), cy - h))
    for k, (tx, ty) in enumerate(tops):                       # tufts blown downwind (to the right)
        frac = k / max(1, len(tops) - 1)
        rx = (3 + 5 * g) * (1.1 - 0.4 * frac)
        blob(art.upright, rng, tx + rx * 0.55, ty - 1, rx, 2.0 + 0.8 * g, leaf,
             holes=0.12 if stage == "old" else 0.03)
    return art


def _ponderosa(sp, stage, leaf, rng, grow):
    """A grown pine: a tall, bare, orange-brown trunk with plated bark, and up top an open,
    irregular crown of needle tufts at the ends of a few crooked limbs, rounded or flat-topped.
    (Young ones are still cone-shaped; the cone opens up as the tree matures.)"""
    bark = sp.bark_color or BARK
    leaf = leaf or DORMANT
    th = round(10 + 22 * grow)
    cw = 4 + 8 * grow
    W = int(cw * 2.4) + 10
    H = th + int(cw * 1.7) + 8 + TH
    cx, cy = W // 2, H - TH // 2
    art = Art(W, H, (cx, cy))
    ground_shadow(art.flat, cx, cy, int(cw * 0.7), 2 + int(grow))
    tw = 2 if grow < 1.2 else 3
    for i in range(th + 4):
        for j in range(tw):
            put(art.upright, cx - tw // 2 + j, cy - i, shade(bark, 1.15 if j == 0 else 0.72 if j == tw - 1 else 1.0))
    for i in range(1, th, 3):                                   # bark plates
        put(art.upright, cx - tw // 2 + rng.randrange(tw), cy - i, shade(bark, 0.68))
    put(art.upright, cx - tw // 2 - 1, cy, shade(bark, 0.85))   # root flare
    put(art.upright, cx + tw - tw // 2, cy, shade(bark, 0.65))
    holes = 0.12 if stage == "old" else 0.0
    top = cy - th
    tufts = []
    for k in range(5 + int(grow * 3)):
        y = top - rng.uniform(0, cw * 1.1)
        spread = cw * (1 - (top - y) / (cw * 1.7))
        d = -1 if k % 2 else 1
        x = cx + d * rng.uniform(0.25, 1.0) * spread
        for i in range(int(abs(x - cx))):                       # crooked limb out to the tuft
            put(art.upright, cx + d * i, y + 2 + i * 0.25, shade(bark, 0.7))
        tufts.append((x, y))
    tufts.append((cx, top - cw * 1.15))
    for x, y in sorted(tufts, key=lambda t: t[1]):
        r = cw * rng.uniform(0.32, 0.45)
        blob(art.upright, rng, x, y + 1, r, r * 0.6, shade(leaf, 0.7), holes)
        blob(art.upright, rng, x, y, r * 0.9, r * 0.55, leaf, holes)
        for _ in range(int(r * 1.5)):                           # needle sprays catching the light
            put(art.upright, x + rng.uniform(-r, r) * 0.7, y - r * 0.4 + rng.uniform(-1, 1), shade(leaf, 1.25))
    return art


def draw_reed(sp, stage, size, leaf, rng):
    """Cattails: a clump of straight stalks, with brown seed heads once grown up."""
    H = TH + 18
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    stalks = {"sprout": 2, "young": 4, "mature": 6, "old": 5}[stage]
    tallest = {"sprout": 3, "young": 7, "mature": 13, "old": 11}[stage]
    leaf_now = leaf if stage != "old" else mix(leaf, OLD_TINT, 0.4)
    for _ in range(stalks):
        x, base = cx + rng.randint(-4, 4), cy + rng.randint(-1, 1)
        h = rng.randint(max(2, tallest - 5), tallest)
        lean = rng.choice((-1, 0, 0, 1))
        for i in range(h):
            bx = x + (lean if i > h * 0.7 else 0)
            put(art.upright, bx, base - i, shade(leaf_now, 0.9 + 0.2 * (i / h)))
        if stage in ("mature", "old") and rng.random() < 0.7:  # the sausage-shaped head
            hx = x + lean
            for i in range(3):
                put(art.upright, hx, base - h + 2 + i, sp.flower_color)
                put(art.upright, hx + 1, base - h + 2 + i, shade(sp.flower_color, 0.8))
    return art


def draw_fern(sp, stage, size, leaf, rng):
    """A fern: arching fronds from one point, each with little leaflets."""
    H = TH + 12
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    fronds = {"sprout": 2, "young": 4, "mature": 7, "old": 6}[stage]
    length = {"sprout": 2.5, "young": 4.5, "mature": 7.0, "old": 6.5}[stage]
    color = leaf if stage != "old" else mix(leaf, OLD_TINT, 0.55)
    for f in range(fronds):
        direction = -1 if f % 2 else 1
        spread = rng.uniform(0.4, 1.0) * direction
        lift = rng.uniform(0.6, 1.1) * length
        steps = int(length * 2)
        for k in range(steps + 1):
            t = k / steps
            x = cx + spread * length * t
            y = cy - math.sin(t * math.pi * 0.8) * lift
            put(art.upright, x, y, shade(color, 1.0 + 0.15 * (1 - t)))
            if k % 2 and 0.15 < t < 0.9:                       # leaflets
                put(art.upright, x, y + 1, shade(color, 0.85))
    return art


def draw_cushion(sp, stage, size, leaf, rng):
    """An alpine cushion plant: a low, tight mound, dotted with tiny flowers when grown."""
    H = TH + 6
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    rx, ry = {"sprout": (1.5, 1.0), "young": (3.0, 1.8), "mature": (5.0, 2.8), "old": (4.5, 2.5)}[stage]
    blob(art.upright, rng, cx, cy - ry + 1.5, rx, ry, leaf, holes=0.15 if stage == "old" else 0)
    if stage == "mature" and sp.flower_color:
        for _ in range(5):
            x, y = cx + rng.randint(-3, 3), int(cy - ry + 1) + rng.randint(-1, 1)
            if art.upright.get_at((x, y)).a:
                art.upright.set_at((x, y), sp.flower_color)
    return art


def draw_sedge(sp, stage, size, leaf, rng):
    """A sedge tussock: a dense clump of thin arching leaves, with brown spikes in summer."""
    H = TH + 12
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    blades = {"sprout": 3, "young": 7, "mature": 13, "old": 10}[stage]
    length = {"sprout": 2.5, "young": 5.0, "mature": 8.0, "old": 7.0}[stage]
    color = leaf if stage != "old" else mix(leaf, OLD_TINT, 0.5)
    put(art.flat, cx, cy, shade(color, 0.7))
    for _ in range(blades):
        lean = rng.uniform(-1.4, 1.4)
        h = length * rng.uniform(0.6, 1.0)
        base = cx + rng.randint(-1, 1)
        steps = int(h * 2) + 1
        for k in range(steps):
            t = k / steps
            x = base + lean * h * (0.2 * t + 0.6 * t * t)        # arches outward near the tip
            y = cy - h * t * (1 - 0.4 * abs(lean) * t)
            put(art.upright, x, y, shade(color, 0.8 + 0.3 * t + rng.uniform(-0.05, 0.05)))
    if stage == "mature" and sp.flower_color:
        for _ in range(3):
            x, top = cx + rng.randint(-2, 2), cy - int(length) - rng.randint(0, 2)
            for i in range(int(length)):
                put(art.upright, x, top + i + 2, shade(color, 0.8))
            put(art.upright, x, top + 1, sp.flower_color)
            put(art.upright, x, top + 2, shade(sp.flower_color, 0.85))
    return art


def draw_lily(sp, stage, size, leaf, rng):
    """Water lily: round notched pads lying on the water, and a white flower in summer."""
    W, H = TW + 4, TH + 6
    cx, cy = W // 2, H - TH // 2 - 1
    art = Art(W, H, (cx, cy))
    pads = {"sprout": 1, "young": 3, "mature": 5, "old": 4}[stage]
    big = {"sprout": 1.5, "young": 2.4, "mature": 3.4, "old": 3.1}[stage]
    color = leaf if stage != "old" else mix(leaf, OLD_TINT, 0.45)
    for _ in range(pads):
        px, py = cx + rng.uniform(-5, 5), cy + rng.uniform(-2, 2)
        r = big * rng.uniform(0.75, 1.1)
        notch = rng.uniform(0, 2 * math.pi)
        for y in range(int(py - r * 0.5) - 1, int(py + r * 0.5) + 2):
            for x in range(int(px - r) - 1, int(px + r) + 2):
                dx, dy = (x - px) / r, (y - py) / (r * 0.5)
                if dx * dx + dy * dy > 1:
                    continue
                a = math.atan2(dy, dx)
                if abs((a - notch + math.pi) % (2 * math.pi) - math.pi) < 0.35:
                    continue                                    # the slit in each pad
                put(art.flat, x, y, shade(color, 1.05 - 0.2 * dy + rng.uniform(-0.05, 0.05)))
    if stage == "mature" and sp.flower_color:
        fx, fy = cx + rng.randint(-3, 3), cy + rng.randint(-1, 1)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (-1, -1), (1, -1), (0, 0)):
            put(art.upright, fx + dx, fy + dy - 1, shade(sp.flower_color, 0.92 if dy == 0 else 1.0))
        put(art.upright, fx, fy - 1, (248, 210, 80))
    return art


def draw_emergent(sp, stage, size, leaf, rng):
    """Leafy plants standing in shallow water, by style (species.crown):
    "heart" (pickerelweed: heart-shaped leaves on stalks, a purple flower spike),
    "arrow" (arrowhead: arrow-shaped leaves, white flowers on a separate stalk),
    "rush" (bulrush: a stand of bare, dark round stems with brown spikelets near the top)."""
    style = sp.crown
    H = TH + 18
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    grown = {"sprout": 0.35, "young": 0.65, "mature": 1.0, "old": 0.9}[stage]
    color = leaf if stage != "old" else mix(leaf, OLD_TINT, 0.45)
    if style == "rush":
        for _ in range(max(3, round(12 * grown))):
            x, base = cx + rng.randint(-4, 4), cy + rng.randint(-1, 1)
            h = round(rng.uniform(8, 15) * grown)
            lean = rng.uniform(-0.12, 0.12)
            for i in range(h):
                put(art.upright, x + lean * i, base - i, shade(color, 0.85 + 0.3 * i / max(h, 1)))
            if stage == "mature" and sp.flower_color and rng.random() < 0.5:
                put(art.upright, x + lean * (h - 3) + 1, base - h + 3, sp.flower_color)
                put(art.upright, x + lean * (h - 3) + 1, base - h + 4, shade(sp.flower_color, 0.8))
        return art
    for _ in range(max(2, round(6 * grown))):
        x, base = cx + rng.randint(-4, 4), cy + rng.randint(-1, 1)
        h = round(rng.uniform(4, 9) * grown) + 1
        for i in range(h):
            put(art.upright, x, base - i, shade(color, 0.8))          # the leaf stalk
        tip = base - h
        d = rng.choice((-1, 1))
        if style == "arrow":                                         # an arrowhead pointing up
            for row, half in enumerate((0, 1, 1, 2, 2)):
                for dx in range(-half, half + 1):
                    put(art.upright, x + dx, tip + row, shade(color, 1.1 - 0.05 * row - 0.05 * dx * d))
            put(art.upright, x - 2, tip + 5, shade(color, 0.9))          # the two back lobes
            put(art.upright, x + 2, tip + 5, shade(color, 0.85))
        else:                                                        # a heart, tilted a little
            for dy, xs in ((0, (-1, 0, 1)), (1, (-2, -1, 0, 1, 2)), (2, (-2, -1, 0, 1, 2)), (3, (-1, 0, 1)), (4, (0,))):
                for dx in xs:
                    put(art.upright, x + dx + (d if dy < 2 else 0), tip + dy, shade(color, 1.12 - 0.06 * dy))
    if stage == "mature" and sp.flower_color:
        for _ in range(2):
            x, base = cx + rng.randint(-3, 3), cy + rng.randint(-1, 1)
            h = round(rng.uniform(9, 12) * grown)
            for i in range(h):
                put(art.upright, x, base - i, shade(color, 0.75))
            if style == "arrow":                                     # white flowers in whorls
                for k in range(2):
                    put(art.upright, x - 1, base - h + 2 * k, sp.flower_color)
                    put(art.upright, x + 1, base - h + 2 * k, sp.flower_color)
                    put(art.upright, x, base - h + 2 * k, (236, 210, 90))
            else:                                                    # a purple spike
                for i in range(4):
                    put(art.upright, x, base - h - i, shade(sp.flower_color, 1.0 + 0.06 * i))
                    if i % 2 == 0:
                        put(art.upright, x + 1, base - h - i, shade(sp.flower_color, 0.85))
    return art


def draw_mushroom(sp, stage, size, leaf, rng):
    """Mushrooms (only drawn while fruiting): leaf_color is the stalk or underside, flower_color
    the cap. A few in a cluster; brackets climb up the side of a log instead."""
    H = TH + 10
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    cap, stem = sp.flower_color, sp.leaf_color
    old = stage == "old"
    if old:
        cap = mix(cap, OLD_TINT, 0.35)
    if sp.crown == "bracket":                                   # turkey tail: banded shelves
        for _ in range(rng.randint(3, 5)):
            bx, by = cx + rng.randint(-4, 4), cy - rng.randint(2, 6)
            w = rng.randint(2, 3)
            for k in range(-w, w + 1):                          # cream rim, rusty bands inside
                put(art.upright, bx + k, by, cap if abs(k) == w else shade(stem, 1.0 + 0.25 * (k % 2)))
                if abs(k) < w:
                    put(art.upright, bx + k, by + 1, cap)
            put(art.upright, bx, by - 1, shade(stem, 1.3))
        return art
    for _ in range(rng.randint(2, 4)):
        x, base = cx + rng.randint(-4, 4), cy + rng.randint(-1, 1)
        if sp.crown == "funnel":                                # chanterelle: a golden trumpet
            h = rng.randint(2, 3)
            for i in range(h):
                put(art.upright, x, base - i, shade(stem, 0.9))
            for dx in (-2, -1, 0, 1, 2):
                put(art.upright, x + dx, base - h, shade(cap, 1.1 - 0.06 * dx))
            for dx in (-1, 0, 1):
                put(art.upright, x + dx, base - h + 1, shade(cap, 0.85))
            put(art.upright, x, base - h - 1 if rng.random() < 0.3 else base - h, shade(cap, 0.75))
        elif sp.crown == "morel":                               # morel: a pitted cone on a pale stalk
            h = rng.randint(1, 2)
            for i in range(h):
                put(art.upright, x, base - i, stem)
                put(art.upright, x + 1, base - i, shade(stem, 0.85))
            top = base - h
            ch = rng.randint(4, 5)
            for i in range(ch):                                 # widest at the bottom, a point on top
                w = 2 if i < ch - 2 else 1 if i < ch - 1 else 0
                for dx in range(-w + 1, w + 1) if w else (0,):
                    pit = (dx + i) % 2 == 0
                    put(art.upright, x + dx, top - i, shade(cap, 0.7 if pit else 1.25 - 0.1 * dx))
        elif sp.crown == "bolete":                              # bolete: a fat stalk, a brown bun
            h = rng.randint(2, 3)
            for i in range(h):
                put(art.upright, x, base - i, stem)
                put(art.upright, x + 1, base - i, shade(stem, 0.85))
            for dx in range(-2, 4):
                put(art.upright, x + dx, base - h, shade(cap, 1.0 - 0.07 * dx))
            for dx in range(-1, 3):
                put(art.upright, x + dx, base - h - 1, shade(cap, 1.18 - 0.07 * dx))
            put(art.upright, x, base - h - 2, shade(cap, 1.25))
            put(art.upright, x - 1, base - h + 1, shade(stem, 1.08))      # pale pores under the rim
            put(art.upright, x + 2, base - h + 1, shade(stem, 0.95))
        else:                                                   # agaric: a stalk and a domed cap
            h = rng.randint(2, 4)
            for i in range(h):
                put(art.upright, x, base - i, stem)
            r = 2 if h < 4 else 3
            for dx in range(-r, r + 1):
                put(art.upright, x + dx, base - h, shade(cap, 1.05 - 0.08 * dx / r))
                if abs(dx) < r:
                    put(art.upright, x + dx, base - h - 1, shade(cap, 1.15 - 0.08 * dx / r))
            put(art.upright, x - r + 1, base - h + 1, shade(stem, 0.85))   # gills under the rim
            if sp.key == "amanita":
                put(art.upright, x - 1, base - h - 1, (246, 242, 230))      # white warts
                put(art.upright, x + 1, base - h, (246, 242, 230))
    return art


ROCK_COLOR = (132, 128, 120)


def draw_boulder(rng, variant):
    """A big lumpy rock, lit from the top-left, with a few cracks and a shadow."""
    W, H = TW + 4, 22
    cx, cy = W // 2, H - TH // 2
    art = Art(W, H, (cx, cy))
    rx, ry = [(7.0, 6.0), (8.5, 7.0), (6.0, 5.0)][variant]
    ground_shadow(art.flat, cx, cy, int(rx) + 1, 3)
    base = mix(ROCK_COLOR, (150, 140, 120), rng.random() * 0.5)
    blob(art.upright, rng, cx, cy - ry + 2, rx, ry, base)
    blob(art.upright, rng, cx + rng.uniform(-2, 2), cy - ry - 1, rx * 0.55, ry * 0.5, shade(base, 1.08))
    if variant != 2:                                           # one faint crack
        x, y = cx + rng.randint(0, 3), int(cy - ry) + rng.randint(1, 3)
        for i in range(rng.randint(2, 3)):
            if art.upright.get_at((int(x), int(y + i))).a:
                put(art.upright, x + (i // 2), y + i, shade(base, 0.78))
    return art


# --- the field lab and trail things ---

def iso_point(ax, ay, dx, dy, h=0.0):
    """Pixel for a point (dx, dy) tiles from the anchor, h pixels above the ground."""
    return ax + (dx - dy) * TW / 2, ay + (dx + dy) * TH / 2 - h


def draw_lab():
    """A small wooden cabin with a metal roof, a door facing the trail, windows, a stovepipe
    and a weather mast. Footprint 3 x 3 tiles; the anchor is the middle of the footprint."""
    W, H = 60, 60
    ax, ay = W // 2, 42
    art = Art(W, H, (ax, ay))
    up, flat = art.upright, art.flat
    P = lambda dx, dy, h=0.0: iso_point(ax, ay, dx, dy, h)
    r, R, wall, roof = 1.3, 1.5, 15, 11
    WOOD, WOOD_DARK = (156, 112, 70), (116, 82, 50)
    ROOF_FRONT, ROOF_BACK = (82, 94, 92), (110, 122, 116)

    pygame.draw.polygon(flat, (0, 0, 0, 60), [P(-R, -R + 0.4), P(R + 0.4, -R + 0.4), P(R + 0.4, R + 0.3), P(-R, R + 0.3)])
    pygame.draw.polygon(flat, (120, 96, 66), [P(-0.35, r), P(0.35, r), P(0.35, r + 0.45), P(-0.35, r + 0.45)])  # porch step

    # Back slope of the roof, then the right wall with its gable, then the front wall, then the front slope.
    pygame.draw.polygon(up, ROOF_BACK, [P(-R, -R, wall - 1), P(R, -R, wall - 1), P(R, 0, wall + roof), P(-R, 0, wall + roof)])
    pygame.draw.polygon(up, WOOD_DARK, [P(r, -r), P(r, r), P(r, r, wall), P(r, 0, wall + roof - 1), P(r, -r, wall)])
    pygame.draw.polygon(up, WOOD, [P(-r, r), P(r, r), P(r, r, wall), P(-r, r, wall)])
    for h in range(3, wall, 3):                                         # planks
        pygame.draw.line(up, shade(WOOD, 0.86), P(-r, r, h), P(r, r, h))
        pygame.draw.line(up, shade(WOOD_DARK, 0.86), P(r, -r, h), P(r, r, h))
    pygame.draw.line(up, shade(WOOD, 0.7), P(r, r), P(r, r, wall))       # corner post
    # Door (facing the trail) and windows.
    pygame.draw.polygon(up, (72, 50, 32), [P(-0.22, r), P(0.22, r), P(0.22, r, 10), P(-0.22, r, 10)])
    put(up, *P(0.12, r, 5), (210, 180, 90))
    pygame.draw.polygon(up, (60, 50, 40), [P(-1.0, r, 6), P(-0.55, r, 6), P(-0.55, r, 11), P(-1.0, r, 11)])
    pygame.draw.polygon(up, (150, 196, 214), [P(-0.95, r, 7), P(-0.6, r, 7), P(-0.6, r, 10), P(-0.95, r, 10)])
    pygame.draw.polygon(up, (60, 50, 40), [P(r, -0.3, 6), P(r, 0.3, 6), P(r, 0.3, 11), P(r, -0.3, 11)])
    pygame.draw.polygon(up, (120, 160, 180), [P(r, -0.22, 7), P(r, 0.22, 7), P(r, 0.22, 10), P(r, -0.22, 10)])
    # Front slope of the roof, with a bright ridge and a dark eave.
    pygame.draw.polygon(up, ROOF_FRONT, [P(-R, R, wall - 1), P(R, R, wall - 1), P(R, 0, wall + roof), P(-R, 0, wall + roof)])
    for k in (0.5, 1.0):
        pygame.draw.line(up, shade(ROOF_FRONT, 0.9), P(-R, R * k, wall - 1 + roof * (1 - k) + 0.5),
                         P(R, R * k, wall - 1 + roof * (1 - k) + 0.5))
    pygame.draw.line(up, shade(ROOF_FRONT, 0.7), P(-R, R, wall - 1), P(R, R, wall - 1))
    pygame.draw.line(up, (150, 160, 154), P(-R, 0, wall + roof), P(R, 0, wall + roof))
    # Stovepipe and a little weather mast with a wind cup.
    x, y = P(0.7, -0.5, wall + roof * 0.66)
    pygame.draw.rect(up, (60, 60, 64), (int(x), int(y) - 6, 2, 7))
    x, y = P(-1.0, 0, wall + roof)
    pygame.draw.line(up, (90, 90, 96), (x, y), (x, y - 12))
    pygame.draw.line(up, (200, 200, 205), (x - 2, y - 12), (x + 2, y - 12))
    put(up, x + 2, y - 13, (220, 80, 60))
    return art


def draw_log(rng, axis, rot, bark):
    """A fallen trunk lying across the trail: a torn-up root plate at one end, broken branches at
    the other. Mossier, darker and more broken up as it rots."""
    W, H = TW * 2 + 12, 26
    ax, ay = W // 2, 17
    art = Art(W, H, (ax, ay))
    L = 1.05
    along = (lambda t, h: iso_point(ax, ay, t, 0, h)) if axis == "x" else (lambda t, h: iso_point(ax, ay, 0, t, h))
    color = mix(bark, (66, 72, 48), 0.22 * rot)
    dark = shade(color, 0.58)
    pygame.draw.line(art.flat, (0, 0, 0, 70), along(-L, -1), along(L, -1), 6)            # shadow
    # Root plate: a ragged disc of earth and roots standing up at the far end.
    if rot < 2:
        rx, ry = along(-L, 5)
        soil = mix((104, 82, 58), (80, 90, 60), 0.4 * rot)
        blob(art.upright, rng, rx, ry, 5, 6 - rot, soil, holes=0.15)
        for _ in range(5):
            put(art.upright, rx + rng.randint(-5, 5), ry + rng.randint(-6, 6), shade(soil, 0.7))
    # The trunk: dark underside, bark, and a light top edge. It tapers toward the crown end.
    for k in range(10):
        t0, t1 = -L + 2 * L * k / 10, -L + 2 * L * (k + 1) / 10
        width = 7 - k * 0.35
        a, b = along(t0, 3.5), along(t1, 3.5)
        pygame.draw.line(art.upright, dark, a, b, round(width))
        pygame.draw.line(art.upright, color, (a[0], a[1] - 1), (b[0], b[1] - 1), max(1, round(width) - 2))
        pygame.draw.line(art.upright, shade(color, 1.22), (a[0], a[1] - width / 2 + 0.5),
                         (b[0], b[1] - width / 2 + 0.5), 1)
    for _ in range(4):                                               # bark furrows
        x, y = along(rng.uniform(-L * 0.8, L * 0.8), 3.5)
        put(art.upright, x, y, shade(color, 0.75))
    # Broken branches at the crown end (they snap off as it rots).
    for _ in range(3 - rot):
        x, y = along(rng.uniform(0.3, L), 5)
        dx, dy = rng.choice((-3, -2, 2, 3)), -rng.randint(2, 5)
        pygame.draw.line(art.upright, shade(color, 0.85), (x, y), (x + dx, y + dy))
        put(art.upright, x + dx, y + dy - 1, shade(color, 0.95))
    for _ in range(4 + 8 * rot):                                     # moss and bracket fungus
        x, y = along(rng.uniform(-L, L), 4 + rng.uniform(-1.5, 1.5))
        if art.upright.get_at((int(x), int(y))).a:
            put(art.upright, x, y, (96, 134, 58) if rng.random() < 0.8 else (220, 204, 160))
    return art


def draw_snag(rng, form, height, rot):
    """A tree killed by fire, still standing: a charred black trunk with a broken top. Conifers
    keep short stubs of branches all the way up; broadleaf trees a few forked limbs. Over the
    years the char weathers off to silver-gray and the limbs drop."""
    th = round((10 + 30 * height) if form == "conifer" else (8 + 22 * height))
    W, H = 30, th + 10
    cx, cy = W // 2, H - TH // 2
    art = Art(W, H, (cx, cy))
    char = mix((34, 28, 26), (150, 146, 138), 0.45 * rot)
    tw = 1 if height < 0.8 else 2 if height < 1.3 else 3
    ground_shadow(art.flat, cx, cy, 3 + tw, 2)
    top = cy - th
    for i in range(th + 1):
        y = cy - i
        w = tw if i < th * 0.75 else max(1, tw - 1)
        for j in range(w):
            light = 1.25 if j == 0 and w > 1 else 0.8 if j == w - 1 and w > 1 else 1.0
            put(art.upright, cx + j - w // 2, y, shade(char, light))
    for _ in range(2):                                          # jagged broken top
        put(art.upright, cx + rng.choice((-1, 0)), top - rng.randint(1, 2), shade(char, 0.9))
    if form == "conifer":
        stubs = max(2, int(th / 4)) - 2 * rot
        for k in range(stubs):
            y = top + 3 + int(k * (th * 0.8) / max(1, stubs))
            side = 1 if k % 2 else -1
            n = 1 + int(rng.random() * (2 + (y - top) / th * 3))
            for d in range(1, n + 1):
                put(art.upright, cx + side * (d + tw // 2), y + d // 2, shade(char, 0.9))
    else:
        for k in range(3 - rot):
            y = top + rng.randint(2, max(3, th // 3))
            side = rng.choice((-1, 1))
            n = rng.randint(3, 6)
            for d in range(1, n + 1):
                put(art.upright, cx + side * (d + tw // 2), y - d // 2, shade(char, 0.95))
            put(art.upright, cx + side * (n + tw // 2), y - n // 2 - 1, shade(char, 0.95))
    if rot == 0:                                                # glowing embers just after
        for _ in range(2):
            put(art.upright, cx + rng.randint(-1, 1) * (tw // 2), cy - rng.randint(0, 3), (120, 60, 40))
    return art


def draw_cairn(rng):
    """A little stack of stones that marks the way where the trail is hard to see."""
    W, H = 12, 15
    ax, ay = W // 2, 12
    art = Art(W, H, (ax, ay))
    ground_shadow(art.flat, ax, ay, 4, 2)
    y = ay
    for rx, ry in ((3.5, 2.0), (3.0, 1.7), (2.3, 1.4), (1.6, 1.1)):
        c = mix(ROCK_COLOR, (168, 160, 146), rng.random())
        x = ax + rng.uniform(-0.6, 0.6)
        pygame.draw.ellipse(art.upright, shade(c, 0.8), (x - rx, y - 2 * ry, 2 * rx, 2 * ry))
        pygame.draw.ellipse(art.upright, c, (x - rx, y - 2 * ry - 0.5, 2 * rx - 0.5, 2 * ry - 0.5))
        put(art.upright, x - rx * 0.4, y - 2 * ry + 0.5, shade(c, 1.2))
        y -= 2 * ry - 0.6
    return art


def draw_stones(rng):
    """Flat stones laid across a ford, just breaking the water."""
    W, H = TW + 4, TW // 2 + 6
    ax, ay = W // 2, H // 2 + 1
    art = Art(W, H, (ax, ay))
    for k in range(4):
        t = -0.75 + k * 0.5 + rng.uniform(-0.08, 0.08)
        x, y = iso_point(ax, ay, t, t * 0.15 + rng.uniform(-0.1, 0.1), 0)
        rx, ry = rng.uniform(2.6, 3.4), rng.uniform(1.4, 1.8)
        c = mix(ROCK_COLOR, (176, 168, 152), rng.random() * 0.6)
        pygame.draw.ellipse(art.flat, (40, 52, 60, 120), (x - rx - 0.5, y - ry + 0.5, 2 * rx + 1, 2 * ry + 0.5))
        pygame.draw.ellipse(art.flat, shade(c, 0.8), (x - rx, y - ry - 0.5, 2 * rx, 2 * ry))
        pygame.draw.ellipse(art.flat, c, (x - rx + 0.5, y - ry - 1, 2 * rx - 1, 2 * ry - 1))
        put(art.flat, x - rx * 0.3, y - ry * 0.6, shade(c, 1.2))
    return art


def draw_jam(rng, axis, bark):
    """A tree wedged across a creek, with snapped branches and drift piled against it."""
    W, H = TW * 2 + 12, 26
    ax, ay = W // 2, 18
    art = Art(W, H, (ax, ay))
    across = (lambda t, h: iso_point(ax, ay, t, 0, h)) if axis == "x" else (lambda t, h: iso_point(ax, ay, 0, t, h))
    side = (lambda t, h: iso_point(ax, ay, 0, t, h)) if axis == "x" else (lambda t, h: iso_point(ax, ay, t, 0, h))
    color = mix(bark, (110, 84, 56), 0.2)
    dark = shade(color, 0.55)
    # Drift: sticks and leaves piled on the upstream side.
    for _ in range(26):
        t = rng.uniform(-0.9, 0.9)
        x, y = across(t, 1.5)
        dx, dy = side(-0.25 + rng.uniform(-0.1, 0.1), 0)
        x, y = x + dx - ax, y + dy - ay
        c = rng.choice(((112, 92, 64), (86, 70, 50), (140, 120, 82), (96, 110, 60)))
        pygame.draw.line(art.upright, c, (x, y), (x + rng.randint(-3, 3), y - rng.randint(0, 2)))
    # Two trunks, one a little across the other.
    for off, h, L in ((0.0, 3.0, 1.0), (0.12, 5.0, 0.7)):
        for k in range(8):
            t0, t1 = -L + 2 * L * k / 8, -L + 2 * L * (k + 1) / 8
            a, b = across(t0 + off, h), across(t1 + off, h)
            width = 6 - k * 0.3
            pygame.draw.line(art.upright, dark, a, b, round(width))
            pygame.draw.line(art.upright, color, (a[0], a[1] - 1), (b[0], b[1] - 1), max(1, round(width) - 2))
            pygame.draw.line(art.upright, shade(color, 1.2), (a[0], a[1] - width / 2 + 0.5),
                             (b[0], b[1] - width / 2 + 0.5), 1)
    for _ in range(5):                                               # snapped branches sticking up
        x, y = across(rng.uniform(-0.8, 0.8), 5)
        dx, dy = rng.choice((-3, -2, 2, 3)), -rng.randint(3, 6)
        pygame.draw.line(art.upright, shade(color, 0.9), (x, y), (x + dx, y + dy))
    for _ in range(8):                                               # foam where the water pours over
        x, y = across(rng.uniform(-1, 1), 0)
        put(art.upright, x + rng.uniform(-1, 1), y + 1, (226, 236, 236))
    return art


def draw_signpost(rng):
    """A wooden post with two arrow boards (the trail crew puts these at forks near the lab)."""
    W, H = 18, 18
    ax, ay = W // 2, 15
    art = Art(W, H, (ax, ay))
    ground_shadow(art.flat, ax, ay, 3, 1)
    post, board = (110, 80, 50), (192, 154, 102)
    pygame.draw.rect(art.upright, post, (ax - 1, ay - 12, 2, 12))
    for y, d in ((ay - 11, 1), (ay - 7, -1)):
        x0 = ax - 1 if d > 0 else ax - 6
        pygame.draw.rect(art.upright, board, (x0, y, 7, 3))
        tip = x0 + 7 if d > 0 else x0 - 1
        pygame.draw.line(art.upright, board, (tip, y), (tip, y + 2))
        put(art.upright, tip + d, y + 1, board)
        for k in range(1, 5, 2):                                     # carved letters
            put(art.upright, x0 + k + (1 if d > 0 else 1), y + 1, shade(board, 0.6))
        pygame.draw.line(art.upright, shade(board, 0.75), (x0, y + 2), (x0 + 6, y + 2))
    return art


CHAIR_FRAME = (58, 60, 66)
CHAIR_CLOTH = (150, 72, 48)       # a rust-red folding chair


def draw_camp(facing):
    """Your folding camp chair (render/sprites.py draws you sitting in it)."""
    W, H = 20, 18
    ax, ay = W // 2, 15
    art = Art(W, H, (ax, ay))
    _draw_chair(art, ax, ay, facing)
    return art


def _draw_chair(art, ax, ay, facing):
    """A small folding camp chair: crossed legs, a cloth seat and back."""
    up = art.upright
    ground_shadow(art.flat, ax, ay, 4, 2)
    frame, cloth, dark = CHAIR_FRAME, CHAIR_CLOTH, shade(CHAIR_CLOTH, 0.72)
    if facing in ("down", "up"):
        # Seen from the front (or the back): four legs, seat across, the back above it.
        for x in (ax - 3, ax + 2):
            pygame.draw.line(up, frame, (x, ay), (x + (1 if x < ax else -1), ay - 4))
        seat = pygame.Rect(ax - 3, ay - 5, 6, 2)
        back = pygame.Rect(ax - 3, ay - 11, 6, 6)
        if facing == "down":                       # the back behind the seat
            pygame.draw.rect(up, dark, back)
            pygame.draw.rect(up, cloth, seat)
        else:                                      # the back toward you, the seat behind it
            pygame.draw.rect(up, dark, seat.move(0, -1))
            pygame.draw.rect(up, cloth, back.move(0, 2))
        pygame.draw.line(up, frame, (ax - 4, ay - 11), (ax - 4, ay - 4))
        pygame.draw.line(up, frame, (ax + 3, ay - 11), (ax + 3, ay - 4))
    else:
        d = 1 if facing == "right" else -1         # the side, facing right (or left)
        pygame.draw.line(up, frame, (ax - 3 * d, ay), (ax + 2 * d, ay - 4))
        pygame.draw.line(up, frame, (ax + 2 * d, ay), (ax - 3 * d, ay - 4))
        pygame.draw.line(up, cloth, (ax - 3 * d, ay - 5), (ax + 3 * d, ay - 5), 2)
        pygame.draw.line(up, dark, (ax - 3 * d, ay - 5), (ax - 4 * d, ay - 11), 2)
        pygame.draw.line(up, frame, (ax - 4 * d, ay - 12), (ax - 3 * d, ay - 5))


def draw_fire_ring(rng, laid=True):
    """A ring of stones round a bed of ash, with wood laid in it (or, an old ring you've left,
    just blackened stones round the ash)."""
    W, H = 18, 14
    ax, ay = W // 2, 9
    art = Art(W, H, (ax, ay))
    pygame.draw.ellipse(art.flat, (52, 46, 42), (ax - 5, ay - 2.5, 10, 5))       # ash and char
    pygame.draw.ellipse(art.flat, (88, 82, 76), (ax - 3, ay - 1.5, 6, 3))
    for k in range(9):
        a = k / 9 * math.tau + rng.uniform(-0.1, 0.1)
        x, y = ax + math.cos(a) * 6, ay + math.sin(a) * 3
        c = mix(ROCK_COLOR, (172, 164, 150), rng.random())
        if not laid:
            c = mix(c, (54, 48, 44), 0.35)                           # smoke-blackened
        surf = art.upright if math.sin(a) > 0 else art.flat          # the near stones stand up
        pygame.draw.ellipse(surf, shade(c, 0.78), (x - 1.8, y - 1.6, 3.6, 2.6))
        pygame.draw.ellipse(surf, c, (x - 1.6, y - 2.0, 3.0, 2.2))
    wood = (118, 84, 54)
    if not laid:
        put(art.flat, ax - 1, ay, (40, 34, 30)), put(art.flat, ax + 1, ay - 1, (40, 34, 30))   # charcoal bits
        return art
    for dx, top in ((-3, -1), (3, 1), (0, 0)):                       # a little teepee of sticks
        pygame.draw.line(art.upright, shade(wood, 0.8 if dx else 1.0), (ax + dx, ay), (ax + top, ay - 5))
    put(art.upright, ax, ay - 6, shade(wood, 1.15))
    return art


def draw_marker(ribbon, direction):
    """A stick with a colored ribbon, and an arrow of pebbles on the ground pointing back the
    way you came."""
    W, H = 26, 22
    ax, ay = W // 2, 16
    art = Art(W, H, (ax, ay))
    if direction:
        dx, dy = direction
        n = math.hypot(dx, dy)
        tip = iso_point(ax, ay, dx / n * 0.7, dy / n * 0.7)
        tail = iso_point(ax, ay, -dx / n * 0.15, -dy / n * 0.15)
        pebble = (214, 204, 182)
        pygame.draw.line(art.flat, (0, 0, 0, 60), (tail[0], tail[1] + 1), (tip[0], tip[1] + 1))
        pygame.draw.line(art.flat, pebble, tail, tip)
        sx, sy = tip[0] - tail[0], tip[1] - tail[1]
        length = math.hypot(sx, sy) or 1
        ux, uy = sx / length, sy / length
        for side in (1, -1):                                         # the arrow head
            hx = tip[0] - ux * 3.5 + side * -uy * 2.5
            hy = tip[1] - uy * 3.5 + side * ux * 2.5
            pygame.draw.line(art.flat, pebble, tip, (hx, hy))
    pygame.draw.line(art.upright, (120, 88, 56), (ax, ay), (ax, ay - 10))
    pygame.draw.rect(art.upright, ribbon, (ax + 1, ay - 10, 4, 2))
    put(art.upright, ax + 5, ay - 8, ribbon)
    put(art.upright, ax + 3, ay - 8, shade(ribbon, 0.75))
    put(art.upright, ax, ay - 11, (150, 110, 70))
    return art


def _pad(surf, rng, cx, cy, rx, ry, color, tilt=0.0):
    """One prickly-pear pad: a flat oval, lit from the left, with pale spine dots."""
    for y in range(int(cy - ry) - 1, int(cy + ry) + 2):
        for x in range(int(cx - rx) - 2, int(cx + rx) + 3):
            dx, dy = x - cx - tilt * (cy - y), y - cy
            d = (dx / rx) ** 2 + (dy / ry) ** 2
            if d > 1:
                continue
            light = 1.12 - 0.28 * (dx / rx) - 0.1 * (dy / ry)
            if d > 0.65:
                light *= 0.84                                   # rim
            put(surf, x, y, shade(color, light))
    for _ in range(int(rx * ry * 0.45)):                        # areoles: little tufts of spines
        a, r = rng.uniform(0, math.tau), rng.uniform(0, 0.8)
        put(surf, cx + math.cos(a) * r * rx, cy + math.sin(a) * r * ry, shade(color, 1.45))


def _ribbed(surf, x0, y0, w, h, color, top_round=True):
    """An upright ribbed column (barrel or saguaro trunk): vertical ribs, lit from the left,
    with a rounded top."""
    for y in range(h):
        for x in range(w):
            if top_round and y < 2 and (x == 0 or x == w - 1) and w > 2:
                continue
            light = 1.18 - 0.42 * x / max(1, w - 1)
            if x % 2 == 1:
                light *= 0.88                                   # the grooves between ribs
            put(surf, x0 + x, y0 + y, shade(color, light))


def draw_cactus(sp, stage, size, leaf, rng):
    """Cacti, by species.crown: "pads" (prickly pear: a clump of flat oval pads), "barrel" (a squat
    ribbed ball), "column" (saguaro: a tall ribbed trunk with arms turned up). Flowers in bloom."""
    style = sp.crown
    color = leaf or sp.leaf_color
    if style == "column":
        tall = {"sprout": 3, "young": 10, "mature": 30, "old": 34}[stage]
        H, W = tall + 10, TW + 6
        cx, cy = W // 2, H - TH // 2
        art = Art(W, H, (cx, cy))
        ground_shadow(art.flat, cx, cy, 3, 1)
        tw = 3 if stage in ("sprout", "young") else 5
        top = cy - tall
        _ribbed(art.upright, cx - tw // 2, top, tw, tall + 1, color)
        tips = [(cx, top)]
        if stage in ("mature", "old"):                          # arms: out, then up
            for k in range(rng.choice((1, 2, 2, 3)) if stage == "mature" else 3):
                side = (-1, 1)[k % 2]
                at = cy - rng.randint(int(tall * 0.35), int(tall * 0.6))
                reach = rng.randint(3, 4)
                up = rng.randint(5, int(tall * 0.35))
                ax = cx + side * (tw // 2 + 1)
                for i in range(reach):                          # the elbow
                    put(art.upright, ax + side * i, at, shade(color, 1.0 if side < 0 else 0.8))
                    put(art.upright, ax + side * i, at - 1, shade(color, 1.1 if side < 0 else 0.85))
                ex = ax + side * (reach - 1) - 1
                _ribbed(art.upright, ex, at - up, 3, up, color)
                tips.append((ex + 1, at - up))
        if stage == "mature" and sp.flower_color:
            for x, y in tips:
                for dx in (-1, 0, 1):
                    put(art.upright, x + dx, y - 1, sp.flower_color)
                put(art.upright, x, y - 2, sp.flower_color)
        return art
    H = TH + 16
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    if style == "barrel":
        r = {"sprout": 1, "young": 2, "mature": 4, "old": 4}[stage]
        h = {"sprout": 2, "young": 4, "mature": 9, "old": 8}[stage]
        ground_shadow(art.flat, cx, cy, r + 1, 1)
        _ribbed(art.upright, cx - r, cy - h, 2 * r + 1, h + 1, color)
        if stage == "mature" and sp.flower_color:               # a ring of flowers on top
            for dx in range(-r + 1, r):
                put(art.upright, cx + dx, cy - h - (1 if abs(dx) < r - 1 else 0), sp.flower_color)
        return art
    # pads
    n = {"sprout": 1, "young": 3, "mature": 7, "old": 6}[stage]
    rx, ry = (1.5, 2.0) if stage == "sprout" else (2.4, 3.2)
    ground_shadow(art.flat, cx, cy, 5 if n > 2 else 3, 1)
    spots = [(cx + rng.uniform(-1, 1), cy - ry)]
    tops = []
    for i in range(n):
        if i == 0:
            x, y = spots[0]
        else:                                                   # a new pad on the edge of an older one
            px, py = spots[rng.randrange(len(spots))]
            a = rng.uniform(-2.4, -0.7)
            x, y = px + math.cos(a) * rx * 1.5, py + math.sin(a) * ry * 1.4
            x = max(rx + 1, min(TW - rx - 2, x))
            y = max(ry + 1, y)
        _pad(art.upright, rng, x, y, rx, ry, shade(color, rng.uniform(0.92, 1.06)), rng.uniform(-0.3, 0.3))
        spots.append((x, y))
        tops.append((x, y - ry))
    if stage == "mature" and sp.flower_color:
        for x, y in rng.sample(tops, min(3, len(tops))):
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1)):
                put(art.upright, x + dx, y + dy, sp.flower_color)
    return art


def draw_yucca(sp, stage, size, leaf, rng):
    """A yucca: a rosette of stiff, sword-like leaves (on a short shaggy trunk when old), and in
    bloom a tall stalk hung with creamy bells."""
    color = leaf or sp.leaf_color
    H = TH + 30
    cx, cy = TW // 2, H - TH // 2
    art = Art(TW, H, (cx, cy))
    if stage == "sprout":
        for dx, dy in ((0, 0), (0, -1), (-1, -1), (1, -2)):
            put(art.upright, cx + dx, cy + dy, shade(color, 1.1))
        return art
    trunk = {"young": 0, "mature": 3, "old": 6}[stage]
    length = {"young": 4, "mature": 7, "old": 6}[stage]
    ground_shadow(art.flat, cx, cy, 4, 1)
    for i in range(trunk):                                      # dead leaves hanging as a skirt
        for dx in (-1, 0, 1):
            put(art.upright, cx + dx, cy - i, shade((150, 130, 92), 0.9 + 0.1 * dx))
    base = cy - trunk
    leaves = 14 if stage != "young" else 8
    for k in range(leaves):
        a = math.pi * (0.08 + 0.84 * k / (leaves - 1)) + rng.uniform(-0.08, 0.08)
        l = length * rng.uniform(0.7, 1.0) * (0.75 + 0.35 * math.sin(a))
        for i in range(int(l) + 1):
            x, y = cx + math.cos(a) * i, base - math.sin(a) * i
            put(art.upright, x, y, shade(color, 1.05 - 0.25 * (math.cos(a) > 0.3) + 0.15 * i / max(1, l)))
    if stage == "mature" and sp.flower_color:                   # the flower stalk
        top = base - length - 14
        for y in range(top, base - 2):
            put(art.upright, cx, y, shade((120, 110, 70), 1.0))
        for y in range(top, top + 9):
            for dx in (-1, 1):
                if (y + dx) % 2 == 0:
                    put(art.upright, cx + dx, y, shade(sp.flower_color, 1.0 - 0.1 * (dx > 0)))
            put(art.upright, cx, y, sp.flower_color)
    return art


DRAWERS = {"grass": draw_grass, "flower": draw_flower, "bush": draw_bush, "tree": draw_tree,
           "conifer": draw_conifer, "reed": draw_reed, "fern": draw_fern, "cushion": draw_cushion,
           "sedge": draw_sedge, "lily": draw_lily, "mushroom": draw_mushroom, "emergent": draw_emergent,
           "cactus": draw_cactus, "yucca": draw_yucca}

# Every growth form needs a drawing function (a new form: add it to sim/forms.py and here).
_missing = [f for f in FORMS if f not in DRAWERS]
if _missing:
    raise RuntimeError(f"render/plant_art.py: no drawing function for form(s) {', '.join(_missing)} "
                       f"(add them to DRAWERS)")

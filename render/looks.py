"""What the field guide sees of a plant (sim/guide.py): measured from its picture, the same
pixels you see on screen in this season and at this age, plus the spot it grows on.

So it gets fooled the way you might: autumn colors, bare winter trees, a young tree that
hasn't got its grown-up shape yet, a white-flowered sport.
"""
import numpy as np
import pygame

from sim.guide import D


def _pixels(art):
    """(alpha mask, rgb) of the picture, flat and upright parts together."""
    a = np.maximum(pygame.surfarray.array_alpha(art.upright), pygame.surfarray.array_alpha(art.flat))
    rgb = pygame.surfarray.array3d(art.upright).astype(np.float32)
    flat = pygame.surfarray.array3d(art.flat).astype(np.float32)
    up = pygame.surfarray.array_alpha(art.upright) > 0
    rgb[~up] = flat[~up]
    return a.T > 0, rgb.transpose(1, 0, 2)


_cache = {}


def picture_features(art):
    """height, width, fullness, color, top color, colorful share and color, pale share (14 numbers)."""
    hit = _cache.get(id(art))
    if hit is not None and hit[0] is art:
        return hit[1]
    mask, rgb = _pixels(art)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        out = np.zeros(14, np.float32)
    else:
        top, h = ys.min(), ys.max() - ys.min() + 1
        w = xs.max() - xs.min() + 1
        px = rgb[ys, xs]
        upper = px[ys < top + max(1, h // 3)]
        r, g, b = px[:, 0], px[:, 1], px[:, 2]
        bright = px.max(1)
        green = (g >= r * 0.95) & (g >= b)
        bark = (r > g) & (g > b) & (bright < 150) & ((r - b) < 90)
        colorful = ~green & ~bark
        pale = px.min(1) > 190
        bright_px = px[colorful] if colorful.any() else np.zeros((1, 3), np.float32)
        out = np.array([art.anchor[1] - top, w, len(ys) / (h * w), *px.mean(0), *upper.mean(0),
                        colorful.mean(), *bright_px.mean(0), pale.mean()], np.float32)
    if len(_cache) > 4000:
        _cache.clear()
    _cache[id(art)] = (art, out)
    return out


def observe(world, plant, plant_art):
    """The guide's view of one plant (D numbers), or None if there's nothing to see yet."""
    if plant.stage == "sprout":
        return None
    look = world.season_look(plant)
    if look == "hidden":
        return None
    art = plant_art.get(plant, 1.0, look)
    pic = picture_features(art)
    if not pic[0]:
        return None
    x, y = plant.x, plant.y
    t = world.terrain
    out = np.concatenate([pic, [world.moisture[y, x], world.shade[y, x], t.temperature[y, x],
                                float(t.is_water[y, x])]]).astype(np.float32)
    assert out.size == D
    return out

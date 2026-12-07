"""Pictures of the animals (sim/critters.py): tiny pixel sprites, drawn from each kind's colors.

A bird is a few pixels seen side-on: sitting (on the ground or a branch), and two flying frames
(wings up, wings down) that alternate as it flaps. Facing right; flipped for left.
"""
import pygame

# Templates, facing right. h head, k beak, c crest, a back, t tail, w wing, e belly, l legs.
SIT = ("....c..",
       "...hhk.",
       "taawwe.",
       ".aweee.",
       "..l.l..")
FLY_UP = ("..ww...",
          "...ww..",
          "taaahhk",
          "..eee..",
          ".......")
FLY_DOWN = (".......",
            "taaahhk",
            "..eee..",
            "..ww...",
            "...ww..")
FRAMES = {"sit": SIT, "up": FLY_UP, "down": FLY_DOWN}
LEGS = (40, 36, 34)


def _dark(c, f=0.75):
    return tuple(int(v * f) for v in c)


class CritterArt:
    def __init__(self):
        self.cache = {}
        self.shadow = pygame.Surface((3, 1), pygame.SRCALPHA)
        self.shadow.fill((0, 0, 0, 70))

    def get(self, kind, frame, facing):
        """(surface, anchor): the anchor is the pixel at the bird's feet."""
        key = (kind.key, frame, facing)
        hit = self.cache.get(key)
        if hit is None:
            c = kind.colors
            colors = {"h": c["head"], "k": c["beak"], "c": c["head"] if kind.crest else None,
                      "a": c["back"], "t": _dark(c["back"]), "w": c["wing"], "e": c["belly"], "l": LEGS}
            rows = FRAMES[frame]
            img = pygame.Surface((len(rows[0]), len(rows)), pygame.SRCALPHA)
            for y, row in enumerate(rows):
                for x, ch in enumerate(row):
                    col = colors.get(ch)
                    if col is not None:
                        img.set_at((x, y), col)
            if facing < 0:
                img = pygame.transform.flip(img, True, False)
            hit = self.cache[key] = (img, (img.get_width() // 2, len(rows) - 1))
        return hit

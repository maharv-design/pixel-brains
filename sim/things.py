"""Things that sit on tiles but aren't plants: boulders, the field lab, fallen logs, burned
snags, cairns, signposts and the markers you leave at forks. Pure data, no drawing.

They all look enough like a plant (id, x, y, size, center, tiles()) for the renderer to sort,
draw and pick them. `solid` things can't be walked through.
"""
import math

COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
RIBBONS = [(220, 60, 50), (240, 170, 40), (70, 140, 220), (240, 240, 240), (150, 80, 200), (60, 180, 90)]
RIBBON_NAMES = ["red", "orange", "blue", "white", "purple", "green"]


def compass(dx, dy):
    """A direction in tiles, named as it looks on screen (north = up the screen)."""
    sx, sy = dx - dy, dx + dy                    # screen right, screen down
    if sx == 0 and sy == 0:
        return "here"
    angle = math.degrees(math.atan2(sx, -sy)) % 360
    return COMPASS[int((angle + 22.5) // 45) % 8]


class Thing:
    kind = "thing"
    alive = False            # never treated as a living plant
    species = None
    size = 1
    solid = False
    tall = False             # turns see-through when the character walks behind it
    name = "Thing"

    def __init__(self, x, y, id_):
        self.x, self.y, self.id = x, y, id_

    @property
    def center(self):
        return self.x + self.size / 2, self.y + self.size / 2

    def tiles(self):
        return [(self.x + dx, self.y + dy) for dy in range(self.size) for dx in range(self.size)]


class Boulder(Thing):
    kind = "boulder"
    solid = True
    name = "Boulder"


class Lab(Thing):
    kind = "lab"
    solid = True
    tall = True
    name = "Field Lab"

    def __init__(self, x, y, id_, size):
        super().__init__(x, y, id_)
        self.size = size


class Log(Thing):
    """A fallen tree lying across the trail. On the well-kept trail near the lab a trail crew
    saws it up within a few weeks; farther out it just lies there and slowly rots away."""
    kind = "log"
    solid = True

    def __init__(self, x, y, id_, axis, tree_name, bark, lifetime, age=0):
        super().__init__(x, y, id_)
        self.axis = axis                 # "x" or "y": which way the trunk lies
        self.tree_name = tree_name
        self.bark = bark
        self.lifetime = lifetime         # days until it has rotted away (or is cleared)
        self.age = age

    @property
    def name(self):
        return f"Fallen {self.tree_name.lower()}" if self.tree_name else "Fallen tree"

    @property
    def rot(self):
        """0 (fresh) .. 2 (mossy and crumbling)."""
        return min(2, int(3 * self.age / self.lifetime))


class Snag(Thing):
    """A tree killed by fire, still standing: a charred trunk with a few broken limbs. It stands
    for a few years, then falls and becomes a log."""
    kind = "snag"
    tall = True

    def __init__(self, x, y, id_, tree_name, form, height, lifetime):
        super().__init__(x, y, id_)
        self.tree_name = tree_name
        self.form = form                 # "tree" or "conifer": how it branches
        self.height = height             # the tree's growth when it burned (0.6 .. 1.6)
        self.lifetime = lifetime         # days until it falls
        self.age = 0

    @property
    def name(self):
        return f"Burned {self.tree_name.lower()} (dead, standing)"

    @property
    def rot(self):
        """0 (freshly burned, black) .. 2 (weathered silver-gray, losing limbs)."""
        return min(2, int(3 * self.age / self.lifetime))


class Cairn(Thing):
    kind = "cairn"
    name = "Cairn"


class Signpost(Thing):
    kind = "signpost"
    name = "Signpost"

    def __init__(self, x, y, id_, lines):
        super().__init__(x, y, id_)
        self.lines = lines               # [(direction, "the summit, the marsh"), ...]


class Marker(Thing):
    """A stick with a colored ribbon you push into the ground at a fork. Its arrow (scratched
    into the dirt) points back the way you came, so you can find your way home."""
    kind = "marker"

    def __init__(self, x, y, id_, number, direction, placed):
        super().__init__(x, y, id_)
        self.number = number
        self.color_index = (number - 1) % len(RIBBONS)
        self.direction = direction       # (dx, dy) in tiles, one of the 8 neighbors
        self.placed = placed             # text: when it was put here

    @property
    def name(self):
        return f"Marker {self.number}"

    @property
    def color_name(self):
        return RIBBON_NAMES[self.color_index]

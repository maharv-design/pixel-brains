"""Signs animals leave behind (PLAN.md 19b): tracks, droppings, feathers, owl pellets, a
squirrel's heap of cone scales, what's left where a hunter made a kill, twigs bitten off by
deer and hares, a woodpecker's wood chips, a chewed cone, and in spring nests and dens.

They're made by the simulation, where the animals really are and from what they really do:
a deer that walks through snow leaves tracks there, a fox's droppings are full of what it ate
(rabbit fur, berry seeds), an owl drops pellets of fur and bones under its roost, and a kill
leaves fur or plucked feathers where it happened. So signs are how you find the shy, rare and
night animals you hardly ever see (a cougar, an owl).

Each sign lies on one tile for a while and then weathers away (tracks in a few days, a pellet
in weeks). Point at one and press E to take it (or sketch it) for the lab, which tells you who
left it and what it ate.

Signs are kept in `Critters.signs` ({(x, y): Sign}): pure data; render/renderer.py draws them.
"""
import math
from dataclasses import dataclass, field

# type -> (days it lasts, what you see, how you take it)
TYPES = {
    "tracks": (3, "Tracks", "You sketch the tracks"),
    "scat": (25, "Droppings", "You bag the droppings"),
    "feathers": (30, "A few feathers", "You pick up the feathers"),
    "pellet": (40, "A pellet of fur and tiny bones", "You bag the pellet"),
    "remains": (12, "Remains of a kill", "You bag a tuft of what's left"),
    "midden": (60, "A heap of cone scales", "You sketch the heap and bag some chewed cones"),
    "browse": (20, "Bitten-off twigs", "You sketch the bitten twigs"),
    "chips": (25, "Fresh wood chips", "You bag a handful of the wood chips"),
    "cone": (30, "A chewed cone", "You bag the chewed cone"),
    "nest": (6, "A nest", "You sketch the nest from a little way off, and leave it be"),
}
SKETCHED = ("tracks", "midden", "browse", "nest")   # taken by sketching: they stay where they are
KEEP = ("midden", "nest")    # a new sign never lands on top of these
MAX_SIGNS = 2500
# A day, per animal: the chance it leaves each kind of sign (see Critters._leave_signs).
TRACKS_A_DAY = 0.25          # mammals, where the ground takes a print (snow, mud)
SCAT_A_DAY = 0.06            # mammals
FEATHERS_A_DAY = 0.015       # birds (three times as many while they molt, late summer)
MOLT = (0.45, 0.7)
PELLETS_A_DAY = 0.35         # owls, under the roost
REMAINS_DAILY = 0.5          # chance a kill away from you leaves something to find
BROWSE_A_DAY = 0.04          # deer and hares (browsers)
CHIPS_A_DAY = 0.08           # woodpeckers
CONES_A_DAY = 0.1            # red squirrels, eating a cone away from the midden
SPREAD = 2                   # tiles from the animal a sign lands
LIVE_TRACKS = 0.6            # chance a mammal walking past you on snow or mud leaves prints on a tile

# What tracks and droppings look like, by the animal's shape (anyone could describe them).
TRACK_WORDS = {
    "squirrel": "tiny prints in bounding groups of four",
    "rabbit": "small prints in Y-shaped groups: big hind feet landing ahead of the front ones",
    "deer": "split, heart-shaped hoofprints",
    "canid": "oval, dog-like prints in a neat straight line, claws showing",
    "cat": "big round prints with no claw marks",
}
SCAT_WORDS = {
    "squirrel": "tiny dark droppings",
    "rabbit": "a scatter of small round pellets",
    "deer": "a pile of dark oval pellets",
    "canid": "twisted droppings, full of fur",
    "cat": "large, segmented droppings, full of hair",
}
# Deer have no top front teeth, so they tear twigs off ragged; hares and rabbits snip them clean.
BROWSE_WORDS = {
    "deer": ["Twigs torn off ragged, waist high:", "whatever ate them has no top front teeth."],
    "rabbit": ["Twigs snipped off clean at a slant,", "low to the ground, as if with a knife."],
}
# Nests and dens, by shape (only in spring, while there are eggs or young).
NEST_WORDS = {
    "bird": ["A neat cup of grass and twigs", "tucked into a low fork."],
    "woodpecker": ["A round hole freshly drilled into a trunk,", "fresh chips below."],
    "duck": ["A hollow in the grass lined with soft down,", "near the water."],
    "heron": ["A big platform of sticks high in a tree."],
    "raptor": ["A bulky nest of sticks high in a tree."],
    "owl": ["An old stick nest taken over,", "streaks of white below it."],
    "squirrel": ["A ball of leaves and twigs high in a tree:", "a drey."],
    "canid": ["A burrow dug into a bank: fresh earth", "fanned out, and bones lying about."],
    "rabbit": ["A shallow scrape lined with fur,", "hidden in the grass."],
}
NEST_NAMES = {"canid": "A den", "squirrel": "A drey", "rabbit": "A nest of fur"}


@dataclass
class Sign:
    """One sign on one tile. `who` is the animal kind that left it (the truth: you find out at
    the lab), `prey` the kind it ate, for remains, pellets and a hunter's droppings."""
    x: int
    y: int
    type: str
    who: str
    day: float
    id: int
    prey: str = None
    ground: str = ""          # tracks: "snow" or "mud"
    color: tuple = (120, 110, 100)
    shape: str = ""           # the animal's shape (for the nest's name)
    # (looks enough like a plant or a thing for the renderer, the inspector and E)
    species = None
    critter = False
    sign = True
    kind = "sign"
    size = 1
    alive = True

    @property
    def lasts(self):
        return TYPES[self.type][0]

    def tiles(self):
        return [(self.x, self.y)]

    @property
    def center(self):
        return self.x + 0.5, self.y + 0.5

    def name(self):
        if self.type == "tracks":
            return f"Tracks in the {self.ground}"
        if self.type == "nest":
            return NEST_NAMES.get(self.shape, "A nest")
        return TYPES[self.type][1]

    def age_text(self, today):
        days = today - self.day
        if self.type == "tracks":
            return "Fresh: made today" if days < 1 else "A day or two old, edges blurring"
        if days < 2:
            return "Fresh"
        return "A few days old" if days < 8 else "Old, weathering away"


def color_word(rgb):
    """A plain word for a color (for feathers and fur)."""
    r, g, b = rgb
    hi, lo = max(rgb), min(rgb)
    if hi < 60:
        return "black"
    if hi - lo < 28:
        return "white" if hi > 190 else "gray"
    if b >= r and b >= g:
        return "blue-gray" if hi - lo < 60 else "blue"
    if g > r and g >= b:
        return "green"
    if r > 170 and g < 110:
        return "rusty red" if r < 210 else "red"
    if r > 160 and g > 110 and b < 90:
        return "orange-brown" if g < 150 else "tawny"
    return "brown" if hi < 170 else "buff"


def describe(sign, kinds):
    """What you can see of a sign without a lab: [lines]. `kinds`: key -> Kind."""
    k = kinds.get(sign.who)
    if sign.type == "tracks":
        return [TRACK_WORDS.get(k.shape, "small prints") + "."]
    if sign.type == "scat":
        return [SCAT_WORDS.get(k.shape, "droppings") + "."]
    if sign.type == "feathers":
        return [f"{color_word(sign.color).capitalize()} feathers, dropped as a bird molts."]
    if sign.type == "pellet":
        return ["Something swallowed its prey whole and", "coughed up the fur and bones."]
    if sign.type == "remains":
        p = kinds.get(sign.prey)
        what = "plucked feathers" if p is not None and p.group == "bird" else "tufts of fur"
        return [f"A scatter of {color_word(sign.color)} {what}:", "something was caught here."]
    if sign.type == "midden":
        return ["Stripped cone cores and scales, piled", "on a favorite stump: someone eats here."]
    if sign.type == "browse":
        return list(BROWSE_WORDS.get(k.shape, ["Twigs bitten off."]))
    if sign.type == "chips":
        return ["Fresh wood chips on the ground: something", "chiseled deep into the wood after grubs."]
    if sign.type == "cone":
        return ["A cone stripped down to its core, the", "scales scattered: chewed, not pecked."]
    if sign.type == "nest":
        return NEST_WORDS.get(k.shape, ["A nest."]) + ["Busy: there are eggs or young in it."]
    return []

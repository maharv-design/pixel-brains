"""Growth forms: the kinds of plant the game knows how to draw and run (tree, grass, lily...).

Every species has a form. The form decides what the rules and the screens do with it by
default: what it's called before you know it, what you take as a sample, how it burns, whether
it bends when you walk through it, and so on. A species can then override some of it (its own
fuel, its own fire response) in its data file.

A new species of an existing form needs nothing here: just its data file in data/species/.
A new form needs an entry here AND a drawing function in render/plant_art.py (DRAWERS); the
game checks both when it starts.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Form:
    key: str
    unknown: str                 # what an unidentified plant of this form is called
    sample: str                  # what you take from it as a sample
    category: str                # journal chapter (aquatic flowers go to "Wetland & water")
    group: str                   # line on the population graph (sim/census.py)
    crowns: tuple = ("round",)   # the shapes its drawing function knows (species "crown")
    fuel: float = None           # how easily it catches fire, 0..1+ (None: doesn't burn)
    burn: tuple = (1, 0.7)       # (half-hours it burns, how hot) once it catches
    bend: int = 0                # how far it bends in the wind and when walked through (0: stiff)
    shadow: bool = False         # casts a shadow on the ground
    tree: bool = False           # a tree: big canopy, falls in storms, leaves a log
    canopy: float = 0.0          # shade it casts on its tile (trees get theirs from their growth)
    white: str = None            # can have a white form: "flowers" or "berries" (None: no)
    woody: bool = False          # woody (varieties are "Dwarf" rather than "Low")


FORMS = {f.key: f for f in [
    Form("tree", "Unknown tree", "a twig and a few leaves", "Trees", "Broadleaf trees",
         crowns=("round", "cloud", "oval", "narrow", "weeping", "gnarled"),
         fuel=0.5, burn=(10, 1.4), shadow=True, tree=True, canopy=1.0, woody=True),
    Form("conifer", "Unknown conifer", "a sprig and a cone", "Trees", "Conifers",
         crowns=("round", "ponderosa", "spire", "windswept", "lodgepole"),
         fuel=0.8, burn=(8, 1.6), shadow=True, tree=True, canopy=1.0, woody=True),
    Form("bush", "Unknown shrub", "a sprig", "Shrubs", "Shrubs",
         crowns=("round", "spreading", "arching", "stems"),
         fuel=0.9, burn=(5, 1.3), bend=1, shadow=True, canopy=0.25, white="berries", woody=True),
    Form("grass", "Unknown grass", "a few blades and a seed head", "Grasses & sedges", "Grasses & sedges",
         crowns=("round", "short", "bunch", "tall", "turkeyfoot", "plume"),
         fuel=1.0, burn=(2, 1.0), bend=3),
    Form("sedge", "Unknown grass-like plant", "a few blades", "Grasses & sedges", "Grasses & sedges",
         fuel=0.5, burn=(2, 0.8), bend=3),
    Form("flower", "Unknown flower", "a stem and a flower", "Wildflowers & ferns", "Flowers & herbs",
         crowns=("round", "spike", "pipe"), fuel=0.7, burn=(2, 0.9), bend=3, white="flowers"),
    Form("fern", "Unknown fern", "a frond", "Wildflowers & ferns", "Flowers & herbs",
         fuel=0.6, burn=(2, 0.9), bend=3),
    Form("cushion", "Unknown cushion plant", "a pinch of the cushion", "Wildflowers & ferns", "Flowers & herbs",
         fuel=0.3, burn=(3, 0.8), white="flowers"),
    Form("cactus", "Unknown cactus", "a spine and a sliver of flesh (carefully)", "Cacti & succulents",
         "Flowers & herbs", crowns=("pads",), fuel=0.1, burn=(3, 0.5), white="flowers"),
    Form("yucca", "Unknown spiky plant", "the tip of a leaf", "Cacti & succulents", "Flowers & herbs",
         fuel=0.5, burn=(4, 1.0), white="flowers"),
    Form("reed", "Unknown reed", "a stalk", "Wetland & water", "Grasses & sedges", bend=2),
    Form("emergent", "Unknown water plant", "a leaf and a stalk", "Wetland & water", "Water plants",
         crowns=("heart", "arrow", "rush"), bend=2, white="flowers"),
    Form("lily", "Unknown floating plant", "a pad and a flower", "Wetland & water", "Water plants",
         white="flowers"),
    Form("mushroom", "Unknown mushroom", "a mushroom", "Mushrooms", "Mushrooms",
         crowns=("agaric", "funnel", "bracket", "morel", "bolete")),
]}

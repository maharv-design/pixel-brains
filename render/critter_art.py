"""Pictures of the animals (sim/critters.py): tiny pixel sprites, drawn from each kind's colors.

A bird is a few pixels seen side-on: sitting (on the ground or a branch), and two flying frames
(wings up, wings down) that alternate as it flaps. A squirrel sits up with its tail curled over
its back, stretches out in two bounding frames as it runs, and hangs head-up on a trunk as it
climbs. A rabbit sits hunched, nibbles with its head down and stretches out to run; a deer
stands, grazes, bounds in two frames and lies bedded down. An animal with a winter coat
(snowshoe hare) is drawn in it through the winter. A woodpecker clings upright to trunks, a
duck sits low on the water, and a heron stands tall on long legs. Facing right; flipped for left.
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
# Birds with their own shapes. r a red cap, n a neck ring, c a crest (its own color if it has one).
BIRDS = {
    "bird": FRAMES,
    "woodpecker": {                     # clings upright to a trunk, propped on its tail
        "cling": (".r..",
                  ".hhk",
                  "awe.",
                  "awe.",
                  "awe.",
                  ".a..",
                  ".t.."),
        "sit": ("..r....",
                "..hhkk.",
                "taawwe.",
                ".aweee.",
                "..l.l.."),
        "up": FLY_UP, "down": FLY_DOWN,
    },
    "duck": {
        "swim": ("....hh..",
                 "....hhkk",
                 "....n...",
                 "taaawwa.",
                 ".aawwwa."),
        "sit": ("....hh..",
                "....hhkk",
                "....n...",
                "taaawwa.",
                ".eeeeea.",
                "...l.l.."),
        "up": ("...ww....",
               "....ww...",
               "taaaaanhk",
               "..eeee...",
               "........."),
        "down": (".........",
                 "taaaaanhk",
                 "..eeee...",
                 "...ww....",
                 "....ww..."),
    },
    "raptor": {                         # perches upright; broad wings, a hooked beak
        "sit": ("..hh..",
                ".hhhk.",
                ".awee.",
                ".awee.",
                ".awee.",
                "..ll..",
                ".tt...",
                ".t...."),
        "up": ("...www.......",
               "....www......",
               "..ttaaaaahhk.",
               ".....eee.....",
               "............."),
        "down": (".............",
                 "..ttaaaaahhk.",
                 ".....eee.....",
                 "....www......",
                 "...www......."),
    },
    "owl": {                            # round and upright, ear tufts, big eyes
        "sit": (".c..c.",
                ".hhhh.",
                ".hyyh.",
                ".hhkh.",
                "awwee.",
                "awwee.",
                "awwee.",
                ".wee..",
                "..ll.."),
        "up": ("...www.......",
               "....www......",
               "..ttaaaaahhk.",
               ".....eee.....",
               "............."),
        "down": (".............",
                 "..ttaaaaahhk.",
                 ".....eee.....",
                 "....www......",
                 "...www......."),
    },
    "heron": {                          # tall, neck in an S; flies with it folded and legs trailing
        "sit": ("cc.....",
                ".hhh...",
                ".hhkkk.",
                ".e.....",
                "..e....",
                "..e....",
                ".aaaa..",
                "aawwwa.",
                ".awwwt.",
                "..l.l..",
                "..l.l..",
                "..l.l.."),
        "up": ("...www.....",
               "....www....",
               "lltaaaaehkk",
               ".....ee....",
               "..........."),
        "down": ("...........",
                 "lltaaaaehkk",
                 ".....ee....",
                 "....www....",
                 "...www....."),
    },
    "gull": {                           # white head and belly, gray back, black wingtips
        "sit": ("......hh.",
                ".....hhhk",
                "ttaawwee.",
                ".aawweee.",
                "...eeee..",
                "....l.l.."),
        "up": ("...ttww.....",
               ".....www....",
               "..taaaaehhk.",
               "....eeee....",
               "............"),
        "down": ("............",
                 "..taaaaehhk.",
                 "....eeee....",
                 ".....www....",
                 "...ttww....."),
    },
    "sandpiper": {                      # small, round, a short black bill; legs a blur as it runs
        "sit": ("..hh..",
                ".hhhkk",
                "taawe.",
                ".aeee.",
                "..l.l."),
        "run_a": ("..hh..",
                  ".hhhkk",
                  "taawe.",
                  ".aeee.",
                  ".l...l"),
        "run_b": ("..hh..",
                  ".hhhkk",
                  "taawe.",
                  ".aeee.",
                  "...ll."),
        "up": FLY_UP, "down": FLY_DOWN,
    },
}
# Sea and shore animals (sim/critter_sea.py): a back, e belly, t tail, k eye, n nose, l legs.
SEA = {
    "seal": {                           # hauled out banana-shaped, head and tail up; in the sea just a head
        "sit": ("........aa..",
                "t......aaakn",
                "taa..aaaaee.",
                ".aaaaaaaee..",
                "..eeeeeee..."),
        "swim": (".aa.",
                 "aakn",
                 ".ee."),
    },
    "porpoise": {                       # a dark back and fin rolling over, then just the back
        "sit": ("....a....",
                "...aa....",
                ".aaaaaa..",
                "aaaaaaaa."),
        "swim": (".........",
                 ".........",
                 "..aaaa...",
                 ".aaaaaa.."),
    },
    "crab": {                           # eyes on stalks, a wide shell, claws, legs out to the sides
        "sit": (".k.k.",
                "aaaaa",
                "eaaae",
                "l.l.l"),
        "run_a": (".k.k.",
                  "aaaaa",
                  "eaaae",
                  ".l.l."),
        "run_b": (".k.k.",
                  "aaaaa",
                  "eaaae",
                  "l.l.l"),
    },
    "seastar": {                        # five stiff arms, flat on the rock
        "sit": ("..a..",
                "aaeaa",
                ".a.a."),
    },
}
# Mammals (squirrels): a back, e belly, t tail, k eye, n nose.
MAMMAL = {
    "sit": (".tt.....",
            "tt...a..",
            "t...aak.",
            "tt.aaen.",
            ".taaee..",
            "..aa.a.."),
    "run_a": ("......a..",
              "tt.aaaak.",
              ".ttaeeean",
              "...a...a."),
    "run_b": ("..........",
              ".ttaaaaak.",
              "tt..aeeean",
              ".....aa..."),
    "climb": ("..a..",
              ".kan.",
              ".aae.",
              ".aae.",
              "aaae.",
              ".aa..",
              ".tt..",
              "ttt..",
              "tt..."),
}
# Rabbits and deer: a back, e belly, t tail (a cotton tail, a white rump), k eye, n nose, l legs.
RABBIT = {                    # round and hunched, long ears, a white puff of a tail: never long and flat
    "sit": ("....la...",
            "....la...",
            "...aaaa..",
            "..aaaaakn",
            ".aaaaaae.",
            "taaaaaee.",
            ".llaall.."),
    "graze": ("..........",
              "...aalla..",
              "..aaaaaaa.",
              "taaaaaaaak",
              ".aaeeeeaan",
              ".ll...ll.."),
    "run_a": ("......la..",
              "...aaaaaa.",
              "taaaaaaakn",
              ".aaeeeea..",
              "l.......l."),
    "run_b": ("......la.",
              "......aa.",
              "...aaaakn",
              "taaaaaae.",
              ".aaeeea..",
              "..lll.l.."),
}
RABBIT["lie"] = RABBIT["sit"]
# Foxes and coyotes: a dog shape with a bushy tail held low. ("graze": nose down, hunting.)
CANID = {
    "sit": ("........a.a.",
            "........aaa.",
            "........aakn",
            "tt.....aae..",
            ".ttaaaaaae..",
            "..taaaaaa...",
            "...eeeeee...",
            "...l.l..l.l.",
            "...l.l..l.l."),
    "graze": ("............",
              "............",
              "............",
              "tt..........",
              ".ttaaaaaa...",
              "..taaaaaaaa.",
              "...eeeeeeaaa",
              "...l.l..l.ak",
              "...l.l..l.ln"),
    "run_a": ("............",
              ".........a.a",
              ".........aak",
              "ttt.....aaan",
              "..ttaaaaaa..",
              "...aeeeeea..",
              "..l......l..",
              ".l........l.",
              "............"),
    "run_b": ("............",
              ".........a.a",
              ".........aak",
              ".tt.....aaan",
              "tt.taaaaaa..",
              "...aeeeeea..",
              "....ll.ll...",
              "....l...l...",
              "............"),
    "lie": ("............",
            "............",
            "............",
            "............",
            ".........a.a",
            ".........aak",
            "tt.....aaaan",
            ".ttaaaaaaa..",
            "..eeeeeeee.."),
}
# A cougar: long and low, small round head, a long tail curving down. ("graze": crouched, stalking.)
CAT = {
    "sit": ("...........aa.",
            "..........aaak",
            "..........aaan",
            ".........aae..",
            "...aaaaaaaae..",
            "t.aaaaaaaaa...",
            "t..eeeeeee....",
            ".t.l.l...l.l..",
            ".t.l.l...l.l..",
            "tt.l.l...l.l.."),
    "graze": ("..............",
              "..............",
              "..............",
              "..............",
              "..............",
              "....aaaaaaa...",
              "..aaaaaaaaaaak",
              "t.eeeeeeeeaaan",
              ".t.ll....ll...",
              "..tt.l....l..."),
    "run_a": ("..............",
              "...........aa.",
              "..........aaak",
              "..........aaan",
              "...aaaaaaaaa..",
              "ttaaaaaaaaa...",
              "...eeeeeee....",
              "..l.......l...",
              ".l.........l..",
              ".............."),
    "run_b": ("..............",
              "...........aa.",
              "..........aaak",
              "..........aaan",
              "...aaaaaaaaa..",
              "tta.aaaaaaa...",
              "....eeeeeee...",
              ".....ll.ll....",
              ".....l...l....",
              ".............."),
    "lie": ("..............",
            "..............",
            "..............",
            "..............",
            "..............",
            "..............",
            "...........aa.",
            "..........aaak",
            "ttaaaaaaaaaaan",
            ".teeeeeeeeee.."),
}
for _frames in (CANID, CAT):
    for _f, _rows in _frames.items():
        assert len({len(r) for r in _rows}) == 1, _f
DEER = {
    "sit": ("........a.a.",
            "........aak.",
            "........aaan",
            ".......aa...",
            ".taaaaaaa...",
            "taaaaaaaa...",
            "..eeeeeea...",
            "..l.l..l.l..",
            "..l.l..l.l..",
            "..l.l..l.l.."),
    "graze": ("............",
              "............",
              "............",
              "............",
              ".taaaaaaa...",
              "taaaaaaaaa..",
              "..eeeeeeaaa.",
              "..l.l..l.laa",
              "..l.l..l..ak",
              "..l.l..l...n"),
    "run_a": ("..........a.",
              ".........aak",
              "........aaan",
              ".taaaaaaaa..",
              "taaaaaaaa...",
              "..eeeeee....",
              ".l......l...",
              "l........l..",
              "............",
              "............"),
    "run_b": ("..........a.",
              ".........aak",
              "........aaan",
              ".taaaaaaaa..",
              "taaaaaaaa...",
              "..eeeeee....",
              "...ll..ll...",
              "...l....l...",
              "............",
              "............"),
    "lie": ("............",
            "............",
            "............",
            "............",
            "........a.a.",
            "........aak.",
            "........aaan",
            "..taaaaaaa..",
            "taaaaaaaaa..",
            ".eeeeeeee..."),
}
EYE = (26, 20, 16)
ANTLER = (206, 186, 150)
# Antlers, drawn up and back from the eye (dx, dy): a main beam with tines.
ANTLER_PIXELS = ((-1, -2), (0, -2), (-1, -3), (-2, -3), (1, -3), (-2, -4), (0, -4), (-3, -4))
LEGS = (40, 36, 34)


def _dark(c, f=0.75):
    return tuple(int(v * f) for v in c)


class CritterArt:
    def __init__(self):
        self.cache = {}
        self.shadow = pygame.Surface((3, 1), pygame.SRCALPHA)
        self.shadow.fill((0, 0, 0, 70))

    def get(self, kind, frame, facing, winter=False, female=False, antlers=False):
        """(surface, anchor): the anchor is the pixel at the animal's feet."""
        winter = bool(winter and kind.winter_colors)
        female = bool(female and kind.female_colors)
        key = (kind.key, frame, facing, winter, female, antlers)
        hit = self.cache.get(key)
        if hit is None:
            c = kind.winter_colors if winter else kind.colors
            if female:
                c = {**c, **{n: v for n, v in kind.female_colors.items() if kind.female_colors[n] != kind.colors[n]}}
            if kind.shape in ("rabbit", "deer", "canid", "cat"):
                colors = {"a": c["back"], "e": c["belly"], "t": c["tail"], "k": EYE,
                          "n": _dark(c["back"], 0.5), "l": _dark(c["back"], 0.62)}
                rows = {"rabbit": RABBIT, "deer": DEER, "canid": CANID, "cat": CAT}[kind.shape][frame]
            elif kind.shape in SEA:
                colors = {"a": c["back"], "e": c["belly"], "t": c.get("tail", _dark(c["back"])), "k": EYE,
                          "n": _dark(c["back"], 0.5), "l": _dark(c["back"], 0.62)}
                rows = SEA[kind.shape].get(frame) or SEA[kind.shape]["sit"]
            elif kind.group == "mammal":
                colors = {"a": c["back"], "e": c["belly"], "t": c["tail"], "k": EYE, "n": _dark(c["back"], 0.55)}
                rows = MAMMAL[frame]
            else:
                colors = {"h": c["head"], "k": c["beak"], "c": c.get("crest", c["head"]) if kind.crest else None,
                          "a": c["back"], "t": c.get("tail", _dark(c["back"])), "w": c["wing"], "e": c["belly"],
                          "y": c.get("eyes", (230, 190, 40)),
                          "l": c.get("legs", LEGS), "r": c.get("cap", c["head"]), "n": c.get("ring", c["head"])}
                shape = BIRDS.get(kind.shape, FRAMES)
                rows = shape.get(frame) or shape["sit"]
            top = 0
            if antlers:
                ey = next(y for y, row in enumerate(rows) if "k" in row)
                top = max(0, 4 - ey)                       # room above the head for them
            img = pygame.Surface((len(rows[0]) + (1 if antlers else 0), len(rows) + top), pygame.SRCALPHA)
            for y, row in enumerate(rows):
                for x, ch in enumerate(row):
                    col = colors.get(ch)
                    if col is not None:
                        img.set_at((x, y + top), col)
            if antlers:
                ex = rows[ey].index("k")
                for dx, dy in ANTLER_PIXELS:
                    px, py = ex + dx, ey + top + dy
                    if 0 <= px < img.get_width() and 0 <= py < img.get_height():
                        img.set_at((px, py), ANTLER)
            if facing < 0:
                img = pygame.transform.flip(img, True, False)
            hit = self.cache[key] = (img, (len(rows[0]) // 2, len(rows) + top - 1))
        return hit

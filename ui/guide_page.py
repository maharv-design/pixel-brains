"""The journal's Field guide page: the classifier you've trained (sim/guide.py).

There are two: the plant guide (from your plant samples) and the animal guide (from the
animals you've watched); G or a click on the heading switches between them.

Left: which guide you carry (Matching, or the Small network once you've studied enough), and
how it did on your last trip. Right: how often it's right on samples it hadn't seen, what it
looks at, what it mixes up, a picture of your samples as it sees them, and what to sample next.
"""
import numpy as np
import pygame

from sim.critters import KINDS as ANIMALS
from sim.guide import BOLD_ORDER, KIND_NAMES, KINDS, NET_AFTER, NET_MIN_SPECIES

TEXT = (235, 235, 220)
DIM = (150, 150, 138)
FAINT = (95, 95, 88)
GOLD = (255, 236, 160)
BAR = (230, 200, 90)

ABOUT = {
    "match": "Finds the 3 samples you've studied that look most like this one and lets them vote. "
             "Good from your very first sample, but it weighs every feature the same.",
    "net": "A small neural network trained on your samples ({d} inputs, 24 hidden, one output per "
           "species). It learns which features matter, so with enough samples it beats matching.",
}
SCIENCE = ("Plant-ID apps work like this: people's confirmed photos train the model that names the "
           "next photo. Yours learns only from samples the lab has named, so it's only as good as "
           "they are: a species you've only seen in summer can fool it in winter, and a new variety "
           "can look like nothing it knows.")
ANIMAL_SCIENCE = ("Bird-ID apps work the same way, from people's confirmed sightings. Yours learns only from "
                  "animals you've watched and the lab has named: what you could see (size, colors, where it "
                  "was, when). A hen mallard, a hare in its white winter coat or a young one can fool it.")
ANIMAL_BLANK = ("Your animal guide is blank. Every animal you watch (hold Q) and study at the lab teaches it "
                "what that kind looks like. Then, out in the field, it names animals for you (point at one), "
                "and says how sure it is.")
BLANK = ("Your field guide is blank. Every plant sample you study at the lab teaches it what that "
         "species looks like. Then, out in the field, it names plants for you (point at one), and "
         "says how sure it is. It can only name species you've studied, and it's only as good as "
         "the samples it learned from.")


def _wrap(font, text, width):
    words, lines, line = text.split(), [], ""
    for w in words:
        trial = f"{line} {w}".strip()
        if font.size(trial)[0] > width and line:
            lines.append(line)
            line = w
        else:
            line = trial
    if line:
        lines.append(line)
    return lines


class GuidePage:
    def __init__(self, font, small, head, title):
        self.font, self.small, self.head, self.title = font, small, head, title
        self._rows = []
        self._dots = None
        self.which = "plants"          # which guide the page shows: "plants" or "animals"
        self._switch = None

    def _g(self, journal):
        return journal.guide if self.which == "plants" else journal.animal_guide

    def switch(self):
        self.which = "animals" if self.which == "plants" else "plants"
        return True

    def move(self, step, journal):
        """W/S: switch which guide you carry."""
        g = self._g(journal)
        if not g.net_ready():
            return False
        g.kind = KINDS[(KINDS.index(g.kind) + step) % len(KINDS)]
        return True

    def bolder(self, step, journal):
        """A/D: how bold the guide is."""
        g = self._g(journal)
        i = max(0, min(len(BOLD_ORDER) - 1, BOLD_ORDER.index(g.boldness) + step))
        changed = BOLD_ORDER[i] != g.boldness
        g.boldness = BOLD_ORDER[i]
        return changed

    def click(self, pos, journal):
        if self._switch is not None and self._switch.collidepoint(pos):
            return self.switch()
        g = self._g(journal)
        for rect, kind in self._rows:
            if rect.collidepoint(pos) and (kind == "match" or g.net_ready()):
                changed = g.kind != kind
                g.kind = kind
                return changed
        return False

    def _text(self, screen, text, pos, color=TEXT, font=None):
        screen.blit((font or self.font).render(text, True, color), pos)

    def _para(self, screen, text, x, y, width, color=TEXT, font=None):
        font = font or self.font
        for line in _wrap(font, text, width):
            self._text(screen, line, (x, y), color, font)
            y += font.get_linesize()
        return y

    def draw(self, screen, rect, journal, world, list_w):
        g = self._g(journal)
        plants = self.which == "plants"
        names = ({s.key: s.name for s in world.species_list} if plants else {k.key: k.name for k in ANIMALS.values()})
        x0, y0 = rect.x - 1, rect.y - 1
        self._rows = []
        title = "Field guide: plants" if plants else "Field guide: animals"
        self._text(screen, title, (x0 + 14, y0 + 12), GOLD, self.head)
        other = "  (G: animals)" if plants else "  (G: plants)"
        tw = self.head.size(title)[0]
        self._text(screen, other, (x0 + 14 + tw, y0 + 14), DIM, self.small)
        self._switch = pygame.Rect(x0 + 8, y0 + 8, tw + self.small.size(other)[0] + 12, 22)
        kinds = len(set(g.keys))
        what = "sample" if plants else "watched animal"
        self._text(screen, f"Learned from {g.n} {what}{'s' if g.n != 1 else ''} of {kinds} "
                           + ("species" if plants else "kinds"), (x0 + 14, y0 + 32), DIM, self.small)

        # --- which guide you carry ---
        y = y0 + 58
        self._text(screen, "The guide you carry", (x0 + 14, y), GOLD, self.small)
        y += self.small.get_linesize() + 4
        lh = self.font.get_linesize()
        for kind in KINDS:
            ready = kind == "match" or g.net_ready()
            r = pygame.Rect(x0 + 8, y, list_w - 16, lh)
            self._rows.append((r, kind))
            if kind == g.kind:
                glow = pygame.Surface(r.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 36))
                screen.blit(glow, r)
                pygame.draw.rect(screen, (255, 240, 150), r, 1)
            score = g.report.get(kind)
            label = KIND_NAMES[kind] + (f"  {score['accuracy']:.0%} right" if score else "")
            self._text(screen, label, (x0 + 18, y + 1), TEXT if ready else FAINT)
            y += lh
            if not ready:
                y = self._para(screen, f"The lab can train it once you've studied {NET_AFTER} samples "
                                       f"of at least {NET_MIN_SPECIES} species.", x0 + 22, y, list_w - 40, FAINT,
                               self.small)
            y = self._para(screen, ABOUT[kind].format(d=g.d), x0 + 22, y + 2, list_w - 40, DIM, self.small) + 8

        # --- how bold ---
        self._text(screen, "How bold (A / D)", (x0 + 14, y), GOLD, self.small)
        y += self.small.get_linesize() + 2
        for b in BOLD_ORDER:
            on = b == g.boldness
            r = g.bold_report.get(b)
            what = f": names {r['named']:.0%}, fooled by {r['fooled']:.0%}" if r else ""
            self._text(screen, ("> " if on else "   ") + b.capitalize() + what, (x0 + 14, y),
                       TEXT if on else DIM, self.small)
            y += self.small.get_linesize()
        y = self._para(screen, "Names: your samples it names right without hedging. Fooled: samples it "
                               "names confidently when it's never seen their species.", x0 + 14, y + 2,
                       list_w - 28, FAINT, self.small) + 6

        # --- the last trip ---
        check = journal.last_check if plants else journal.animal_check
        if check and check[1]:
            right, marked, misses = check
            y += 4
            self._text(screen, "Your last trip", (x0 + 14, y), GOLD, self.small)
            y += self.small.get_linesize() + 2
            y = self._para(screen, f"It had {right} of {marked} right before the lab checked them.",
                           x0 + 14, y, list_w - 28, TEXT, self.small)
            for was, said in misses[:3]:
                y = self._para(screen, f"- took {was} for {said}", x0 + 14, y, list_w - 28, DIM, self.small)
        self._para(screen, SCIENCE if plants else ANIMAL_SCIENCE, x0 + 14, max(y + 10, rect.bottom - 118), list_w - 28,
                   FAINT, self.small)

        px, py, pw = x0 + list_w + 20, y0 + 16, rect.w - list_w - 40
        if not g.n:
            self._text(screen, "Nothing learned yet", (px, py), TEXT, self.title)
            self._para(screen, BLANK if plants else ANIMAL_BLANK, px, py + 46, min(pw, 520), DIM)
            return
        score = g.report.get(g.kind)
        if score is None:
            return

        # --- column A: how good, what it looks at, what it mixes up ---
        aw = 330
        self._text(screen, KIND_NAMES[g.kind], (px, py), TEXT, self.title)
        y = py + 40
        self._text(screen, f"Right {score['accuracy']:.0%} of the time", (px, y), GOLD, self.head)
        y += 24
        y = self._para(screen, "Checked fairly: each of your samples is hidden from it in turn, and it "
                               "has to name that one.", px, y, aw, DIM, self.small)
        other = [k for k in KINDS if k != g.kind and k in g.report]
        for k in other:
            y = self._para(screen, f"{KIND_NAMES[k]}: {g.report[k]['accuracy']:.0%} right.", px, y + 2, aw,
                           DIM, self.small)
        y += 12
        self._text(screen, "What it looks at", (px, y), GOLD, self.small)
        y += self.small.get_linesize() + 4
        rely = score["rely"]
        top = max(rely.values()) or 1.0
        for label, _ in g.groups:
            v = rely[label] / top
            self._text(screen, label, (px, y), TEXT if v > 0.05 else FAINT, self.small)
            pygame.draw.rect(screen, (50, 52, 60), (px + 150, y + 3, 160, 8))
            if v > 0:
                pygame.draw.rect(screen, BAR, (px + 150, y + 3, max(1, int(160 * v)), 8))
            y += self.small.get_linesize() + 1
        y = self._para(screen, "(How much worse it does when that one is scrambled.)", px, y + 2, aw, FAINT,
                       self.small) + 10
        self._text(screen, "What it mixes up", (px, y), GOLD, self.small)
        y += self.small.get_linesize() + 2
        if not score["mixups"]:
            y = self._para(screen, "Nothing yet: try it in other seasons and places.", px, y, aw,
                           DIM, self.small)
        for (was, said), n in score["mixups"][:5]:
            y = self._para(screen, f"{names[was]} as {names[said]}" + (f" ({n} times)" if n > 1 else ""),
                           px, y, aw, TEXT, self.small)

        # --- column B: what it sees, and what to sample next ---
        bx, bw = px + aw + 24, pw - aw - 24
        y = py + 4
        self._text(screen, "Your samples as it sees them", (bx, y), GOLD, self.small)
        y += self.small.get_linesize() + 4
        size = min(bw, 230)
        self._draw_dots(screen, g, world, bx, y, size)
        y += size + 4
        y = self._para(screen, f"Each dot is a sample: its {g.d} measurements squashed down to 2. Dots close "
                               "together look alike to it.", bx, y, bw, FAINT, self.small) + 10
        self._text(screen, "Sample more of" if plants else "Watch more", (bx, y), GOLD, self.small)
        y += self.small.get_linesize() + 2
        weak = sorted(score["per"].items(), key=lambda kv: (kv[1][0] / max(kv[1][1], 1), kv[1][1]))
        shown = 0
        for key, (r, n) in weak:
            if shown >= 5 or (n >= 3 and r == n):
                continue
            why = f"only {n} sample" + ("s" if n != 1 else "") if n < 3 else f"right {r} of {n}"
            y = self._para(screen, f"{names[key]}: {why}", bx, y, bw, TEXT, self.small)
            shown += 1
        if not shown:
            self._para(screen, "Everything it knows, it knows well. Kinds you haven't studied, and other "
                               "seasons, are still new to it.", bx, y, bw, DIM, self.small)

    def _draw_dots(self, screen, g, world, x, y, size):
        key = (g.version, size, self.which)
        if self._dots is None or self._dots[0] != key:
            img = pygame.Surface((size, size), pygame.SRCALPHA)
            img.fill((14, 15, 20, 255))
            pts, keys = g.projection()
            if len(pts):
                lo, hi = pts.min(0), pts.max(0)
                span = np.maximum(hi - lo, 1e-6)
                xy = ((pts - lo) / span * (size - 12) + 6).astype(int)
                sp = {s.key: s for s in world.species_list}
                for (u, v), k in zip(xy, keys):
                    if k in sp:
                        s = sp[k]
                        c = s.flower_color if s.flower_color and not s.fungus else s.leaf_color
                    else:
                        c = ANIMALS[k].colors.get("head", ANIMALS[k].colors["back"])
                    c = tuple(min(255, int(ch * 1.3) + 30) for ch in c)
                    pygame.draw.rect(img, c, (u - 1, size - v - 2, 3, 3))
            pygame.draw.rect(img, (255, 240, 150, 60), img.get_rect(), 1)
            self._dots = (key, img)
        screen.blit(self._dots[1], (x, y))

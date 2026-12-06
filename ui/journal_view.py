"""The field journal (J): every species, grouped by kind. The ones you've identified get a page
with a picture, field notes and what you've learned; the rest are blank lines to fill.

W/S or the arrow keys (or the mouse wheel, or a click) move through the list; J or Esc closes it.
"""
import pygame

import config
from sim.field_notes import NOTES
from sim.journal import CAPACITY, CATEGORIES, category, unknown_name

TEXT = (235, 235, 220)
DIM = (150, 150, 138)
FAINT = (95, 95, 88)
GOLD = (255, 236, 160)
PAPER = (24, 26, 34, 255)
W, H = 780, 580
LIST_W = 240
PICTURE = 150


class _Specimen:
    """A stand-in plant for drawing a species' page picture: grown, typical size."""
    def __init__(self, sp, i):
        self.species, self.stage, self.id, self.size, self.growth = sp, "mature", i, 1, 1.0


def habitat_text(sp):
    soil = "poor" if sp.soil < 0.3 else "rich" if sp.soil > 0.6 else "average"
    if sp.floating:
        water = "standing in lake water"
    elif sp.water > 0.8:
        water = "soaked"
    elif sp.water > 0.55:
        water = "moist"
    elif sp.water > 0.3:
        water = "fairly dry"
    else:
        water = "dry"
    temp = ("cold" if sp.temp < 4 else "cool" if sp.temp < 10 else "mild" if sp.temp < 15 else "warm")
    return f"{temp}, {water} ground, {soil} soil" if not sp.floating else f"{temp}, {water}"


def light_text(sp):
    if sp.fungus:
        return "needs no light"
    return ("needs full sun", "likes sun", "takes some shade", "takes deep shade", "a shade lover")[min(4, int(sp.shade * 5))]


def year_text(sp):
    if sp.fungus:
        return "out of sight, except in late summer and autumn"
    if sp.bloom == "autumn":
        return "evergreen; blooms in autumn"
    return {"deciduous": "leaves turn and fall in autumn", "evergreen": "evergreen",
            "dieback": "gone in winter, back in spring", "herb": "goes straw-colored in winter"}[sp.leaves]


def wrap(font, text, width):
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


class JournalView:
    def __init__(self):
        self.open = False
        self.selected = 0
        self.scroll = 0
        self.font = pygame.font.Font(None, 19)
        self.small = pygame.font.Font(None, 17)
        self.head = pygame.font.Font(None, 22)
        self.title = pygame.font.Font(None, 34)
        self._pictures = {}
        self._rows = []              # (screen rect, species index) of the list, for clicks

    def order(self, world):
        """Species in journal order: by category, then as listed in species.py."""
        return [sp for c in CATEGORIES for sp in world.species_list if category(sp) == c]

    def move(self, step, world):
        n = len(world.species_list)
        self.selected = (self.selected + step) % n

    def click(self, pos):
        for rect, i in self._rows:
            if rect.collidepoint(pos):
                self.selected = i
                return True
        return False

    def _picture(self, plant_art, sp, i):
        hit = self._pictures.get(sp.key)
        if hit is None:
            look = "fruiting" if sp.fungus else "bloom" if sp.bloom == "autumn" else "green"
            art = plant_art.get(_Specimen(sp, i), 1.0, look)
            img = art.flat.copy()
            img.blit(art.upright, (0, 0))
            rect = img.get_bounding_rect()
            img = img.subsurface(rect).copy() if rect.w and rect.h else img
            w, h = img.get_size()
            scale = max(1, min(5, PICTURE // max(w, 1), PICTURE // max(h, 1)))
            hit = self._pictures[sp.key] = pygame.transform.scale(img, (w * scale, h * scale))
        return hit

    def _text(self, screen, text, pos, color=TEXT, font=None):
        screen.blit((font or self.font).render(text, True, color), pos)

    def draw(self, screen, journal, world, plant_art):
        x0, y0 = (config.WINDOW_W - W) // 2, (config.WINDOW_H - H) // 2
        panel = pygame.Surface((W, H), pygame.SRCALPHA)
        panel.fill(PAPER)
        pygame.draw.rect(panel, (255, 240, 150, 90), panel.get_rect(), 1)
        pygame.draw.line(panel, (255, 240, 150, 50), (LIST_W, 12), (LIST_W, H - 40))
        screen.blit(panel, (x0, y0))
        species = self.order(world)
        found = sum(journal.known(sp.key) for sp in species)
        self._text(screen, "Field Journal", (x0 + 14, y0 + 12), GOLD, self.head)
        self._text(screen, f"{found} of {len(species)} species identified", (x0 + 14, y0 + 32), DIM, self.small)

        # --- the list, with category headers; scrolls to keep the selection in view ---
        counts = journal.counts(species)
        lines = []                                    # (kind, text, species index or None)
        for c in CATEGORIES:
            k, n = counts[c]
            lines.append(("head", f"{c}  {k}/{n}", None))
            for i, sp in enumerate(species):
                if category(sp) == c:
                    lines.append(("sp", sp.name if journal.known(sp.key) else "? ? ?", i))
        lh = self.font.get_linesize()
        top, room = y0 + 54, (H - 54 - 44) // lh
        sel_line = next(n for n, l in enumerate(lines) if l[2] == self.selected)
        self.scroll = min(max(self.scroll, sel_line - room + 1), sel_line - 1 if sel_line > 0 else 0)
        self.scroll = max(0, min(self.scroll, len(lines) - room))
        self._rows = []
        for n, (kind, text, i) in enumerate(lines[self.scroll:self.scroll + room]):
            y = top + n * lh
            if kind == "head":
                self._text(screen, text, (x0 + 14, y + 2), GOLD, self.small)
                continue
            rect = pygame.Rect(x0 + 8, y, LIST_W - 16, lh)
            self._rows.append((rect, i))
            if i == self.selected:
                glow = pygame.Surface(rect.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 36))
                screen.blit(glow, rect)
                pygame.draw.rect(screen, (255, 240, 150), rect, 1)
            known = journal.known(species[i].key)
            self._text(screen, text, (x0 + 24, y + 1), TEXT if known else FAINT)

        # --- the page ---
        sp = species[self.selected]
        px, py, pw = x0 + LIST_W + 20, y0 + 16, W - LIST_W - 40
        if not journal.known(sp.key):
            self._text(screen, "? ? ?", (px, py), FAINT, self.title)
            self._text(screen, category(sp), (px, py + 34), DIM)
            hint = ("You have a sample of this one in your backpack: study it at the lab."
                    if journal.carrying(sp.key) else
                    "Not identified yet. Take samples of plants you don't know (E) and study them "
                    "at the lab door.")
            for n, line in enumerate(wrap(self.font, hint, pw)):
                self._text(screen, line, (px, py + 70 + n * lh), DIM)
        else:
            e = journal.entries[sp.key]
            pic = self._picture(plant_art, sp, self.selected)
            box = pygame.Rect(px + pw - PICTURE, py, PICTURE, PICTURE)
            screen.blit(pic, (box.centerx - pic.get_width() // 2, box.bottom - pic.get_height()))
            tw = pw - PICTURE - 12
            self._text(screen, sp.name, (px, py), TEXT, self.title)
            self._text(screen, category(sp), (px, py + 34), DIM)
            y = py + 62
            for line in wrap(self.font, NOTES.get(sp.key, ""), tw):
                self._text(screen, line, (px, y))
                y += lh
            y = max(y + 12, py + PICTURE + 16)
            facts = [("Grows in", habitat_text(sp)), ("Light", light_text(sp)), ("Through the year", year_text(sp))]
            if sp.fungus:
                hosts = ["fallen logs" if k == "log" else "freshly burned ground" if k == "burn" else world.species_list[world.sp_index[k]].name for k in sp.hosts]
                facts.append(("Lives on", ", ".join(hosts)))
            facts += [("First sampled", f"{e.first_date}, {e.first_biome.lower()}"),
                      ("Found in", ", ".join(b.lower() for b in e.biomes)),
                      ("Identified", e.identified),
                      ("Samples studied", str(e.studied)),
                      ("In this world now", f"about {world.counts[sp.key]}")]
            for label, value in facts:
                self._text(screen, label, (px, y), DIM)
                for n, line in enumerate(wrap(self.font, value, pw - 140)):
                    self._text(screen, line, (px + 140, y + n * lh))
                y += lh * max(1, len(wrap(self.font, value, pw - 140))) + 2

        # --- footer: the backpack ---
        names = [unknown_name(world.species_list[world.sp_index[s.key]]) for s in journal.backpack]
        bag = f"Backpack {len(journal.backpack)}/{CAPACITY}" + (":  " + ", ".join(names) if names else ":  empty")
        self._text(screen, bag if self.font.size(bag)[0] < W - 28 else bag[:110] + "...", (x0 + 14, y0 + H - 30), DIM)
        hint = "W/S move   J close"
        self._text(screen, hint, (x0 + W - 14 - self.small.size(hint)[0], y0 + H - 28), FAINT, self.small)

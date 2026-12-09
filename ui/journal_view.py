"""The field journal (J): the one book you open. Its pages, each with a bookmark tab along the top:

  Plants          every species, grouped by kind. The ones you've identified get a page with a
                  picture, field notes and what you've learned; the rest are blank lines to fill.
  Animals         every kind of animal, named from your notebook (ui/animal_page.py).
  Field guide     the classifier you've trained from your samples (ui/guide_page.py).
  Lakes & Rivers  the waters you've tested, with every reading.
  Brains          the brain inspector: plant brains read at the lab (ui/brain_page.py), and
                  with G, animal brains worked out from what you watched (ui/animal_brain_page.py).
  Underground     the fungus network under the trees: clues, root samples, a map (ui/network_page.py).
  Web of plants   every species and variety as a graph (ui/evo_graph.py).
  Populations     how many of each kind of plant, year by year (ui/graph.py).

Tab / Shift+Tab, the number keys 1-8 or a click on a bookmark turn to a page; W/S or the arrow
keys (or the mouse wheel, or a click) move through a list; A/D change the situation on the
Brains page; J or Esc closes the book.
"""
import pygame

import config
from sim.journal import CAPACITY, CATEGORIES, NOTEBOOK, RootSample, WaterSample, category, unknown_name
from ui.animal_page import AnimalPage
from sim.waters import verdict, words
from ui.brain_page import BrainPage
from ui.evo_graph import EvolutionGraph
from ui.animal_brain_page import AnimalBrainPage
from ui.guide_page import GuidePage
from ui.inspector import SPECIAL_HOST_WORDS
from ui.network_page import NetworkPage
from ui.graph import PopulationGraph

TEXT = (235, 235, 220)
DIM = (150, 150, 138)
FAINT = (95, 95, 88)
GOLD = (255, 236, 160)
PAPER = (24, 26, 34, 255)
TAB_OFF = (16, 17, 23, 255)
EDGE = (255, 240, 150, 90)
TAB = 30                     # the bookmark strip above the page
W, H = 1040, 630             # a page (the whole book is TAB taller)
FOOT = 40                    # the backpack line at the bottom of every page
LIST_W = 260
PICTURE = 180
SECTIONS = [("plants", "Plants"), ("animals", "Animals"), ("guide", "Field guide"), ("waters", "Lakes & Rivers"), ("brains", "Brains"), ("underground", "Underground"),
            ("web", "Web of plants"),
            ("populations", "Populations")]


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
    if "network" in sp.hosts:
        return "needs no light: it has no green leaves, and lives off the fungus threads"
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
        self.mode = "plants"         # which page: a key of SECTIONS
        self.water_sel = 0
        self.selected = 0
        self.scroll = 0
        self.font = pygame.font.Font(None, 19)
        self.small = pygame.font.Font(None, 17)
        self.head = pygame.font.Font(None, 22)
        self.title = pygame.font.Font(None, 34)
        self._pictures = {}
        self._rows = []              # (screen rect, species index) of the list, for clicks
        self._tabs = []              # (screen rect, section key) of the bookmarks
        self.web = EvolutionGraph()
        self.populations = PopulationGraph()
        self.plant_brains = BrainPage(self.font, self.small, self.head, self.title)
        self.animal_brains = AnimalBrainPage(self.font, self.small, self.head, self.title)
        self.brains = self.plant_brains          # the one showing on the Brains page (G switches)
        self.underground = NetworkPage(self.font, self.small, self.head, self.title)
        self.guide = GuidePage(self.font, self.small, self.head, self.title)
        self.animals = AnimalPage(self.font, self.small, self.head, self.title)

    def order(self, world):
        """Species in journal order: by category, then as listed in species.py."""
        return [sp for c in CATEGORIES for sp in world.species_list if category(sp) == c]

    def move(self, step, world, journal=None):
        """Up or down a list. False if this page has no list (nothing moved)."""
        if self.mode in ("web", "populations"):
            return False
        if self.mode == "brains":
            return self.brains.move(step, journal)
        if self.mode == "underground":
            return self.underground.move(step, journal)
        if self.mode == "guide":
            return self.guide.move(step, journal)
        if self.mode == "animals":
            return self.animals.move(step, journal)
        if self.mode == "waters":
            n = len(journal.world_waters(world)) if journal else 0
            self.water_sel = (self.water_sel + step) % n if n else 0
            return bool(n)
        n = len(world.species_list)
        self.selected = (self.selected + step) % n
        return True

    def switch_brains(self):
        """G on the Brains page: plants or animals."""
        self.brains = self.animal_brains if self.brains is self.plant_brains else self.plant_brains

    def turn_to(self, mode):
        """Open to a page. True if that's a different page from the one showing."""
        if mode == self.mode:
            return False
        self.mode = mode
        self._rows = []
        if mode == "web":
            self.web.show()
        return True

    def turn(self, step):
        keys = [k for k, _ in SECTIONS]
        return self.turn_to(keys[(keys.index(self.mode) + step) % len(keys)])

    def mouse(self, ev, world, journal):
        """A mouse event while the book is open. True if a page turned or the selection moved."""
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for rect, key in self._tabs:
                if rect.collidepoint(ev.pos):
                    return self.turn_to(key)
        if self.mode == "web":
            if ev.type != pygame.MOUSEBUTTONDOWN or self.web.rect.collidepoint(ev.pos):
                self.web.event(ev)
            return False
        if self.mode == "underground":
            if ev.type == pygame.MOUSEWHEEL:
                return self.underground.move(-ev.y, journal)
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                return self.underground.click(ev.pos)
            return False
        if self.mode == "guide":
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                return self.guide.click(ev.pos, journal)
            return False
        if self.mode == "brains":
            if ev.type == pygame.MOUSEWHEEL:
                return self.brains.move(-ev.y, journal)
            return self.brains.event(ev)
        if self.mode == "animals":
            if ev.type == pygame.MOUSEWHEEL:
                return self.animals.wheel(-ev.y, pygame.mouse.get_pos(), journal)
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                return self.animals.click(ev.pos)
            return False
        if ev.type == pygame.MOUSEWHEEL:
            return self.move(-ev.y, world, journal)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            return self.click(ev.pos)
        return False

    def click(self, pos):
        for rect, i in self._rows:
            if rect.collidepoint(pos):
                if self.mode == "waters":
                    self.water_sel = i
                else:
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

    def draw(self, screen, journal, world, plant_art, dt=0.016):
        x0 = (config.WINDOW_W - W) // 2
        y0 = (config.WINDOW_H - H - TAB) // 2 + TAB            # the page's top; the tabs sit above
        panel = pygame.Surface((W, H), pygame.SRCALPHA)
        panel.fill(PAPER)
        pygame.draw.rect(panel, EDGE, panel.get_rect(), 1)
        if self.mode in ("plants", "animals", "guide", "waters", "brains", "underground"):
            pygame.draw.line(panel, (255, 240, 150, 50), (LIST_W, 12), (LIST_W, H - FOOT))
        pygame.draw.line(panel, (255, 240, 150, 40), (12, H - FOOT + 2), (W - 12, H - FOOT + 2))
        screen.blit(panel, (x0, y0))
        self._draw_tabs(screen, x0, y0)
        page = pygame.Rect(x0 + 1, y0 + 1, W - 2, H - FOOT)
        if self.mode == "waters":
            self._draw_waters(screen, journal, world, x0, y0)
        elif self.mode == "web":
            self.web.draw(screen, world, journal, plant_art, dt, page)
        elif self.mode == "populations":
            self.populations.draw(screen, world, page)
        elif self.mode == "brains":
            self.brains.draw(screen, page, journal, world, LIST_W)
        elif self.mode == "underground":
            self.underground.draw(screen, page, journal, world, LIST_W)
        elif self.mode == "guide":
            self.guide.draw(screen, page, journal, world, LIST_W)
        elif self.mode == "animals":
            self.animals.draw(screen, page, journal, world, LIST_W)
        else:
            self._draw_plants(screen, journal, world, plant_art, x0, y0)
        self._footer(screen, journal, world, x0, y0)

    def _draw_tabs(self, screen, x0, y0):
        """Bookmarks along the top edge; the open page's tab joins the paper below it."""
        self._tabs = []
        x = x0 + 14
        for n, (key, label) in enumerate(SECTIONS):
            text = f"{n + 1}  {label}"
            w = self.head.size(text)[0] + 28
            on = key == self.mode
            rect = pygame.Rect(x, y0 - TAB + (0 if on else 5), w, TAB - (0 if on else 5) + (1 if on else 0))
            tab = pygame.Surface(rect.size, pygame.SRCALPHA)
            tab.fill(PAPER if on else TAB_OFF)
            pygame.draw.rect(tab, EDGE, (0, 0, rect.w, rect.h + (2 if on else 0)), 1)
            screen.blit(tab, rect)
            if on:
                pygame.draw.line(screen, PAPER[:3], (rect.x + 1, y0), (rect.right - 2, y0))
                pygame.draw.line(screen, GOLD, (rect.x + 1, rect.y), (rect.right - 2, rect.y))
            color = GOLD if on else DIM
            self._text(screen, text, (rect.x + 14, rect.y + (8 if on else 5)), color, self.head)
            self._tabs.append((rect, key))
            x += w + 6

    def _footer(self, screen, journal, world, x0, y0):
        names = [f"water ({s.name if journal.water_page(world, s.body) else 'unnamed'})"
                 if isinstance(s, WaterSample) else "roots" if isinstance(s, RootSample)
                 else world.species_list[world.sp_index[s.key]].name if journal.known(s.key)
                 else unknown_name(world.species_list[world.sp_index[s.key]])
                 for s in journal.backpack]
        bag = (f"Notebook {len(journal.notebook)}/{NOTEBOOK}    Backpack {len(journal.backpack)}/{CAPACITY}"
               + (":  " + ", ".join(names) if names else ":  empty"))
        self._text(screen, bag if self.font.size(bag)[0] < W - 300 else bag[:100] + "...", (x0 + 14, y0 + H - 27), DIM)
        hint = ("drag to move   wheel zoom   click a node   Tab pages   J close" if self.mode == "web" else
                "Tab pages   J close" if self.mode == "populations" else
                "W/S move   A/D situation   drag sliders   G plants/animals   Tab pages   J close" if self.mode == "brains" else
                "W/S move   Tab pages   J close")
        self._text(screen, hint, (x0 + W - 14 - self.small.size(hint)[0], y0 + H - 25), FAINT, self.small)

    def _draw_waters(self, screen, journal, world, x0, y0):
        waters = journal.world_waters(world)
        self._text(screen, "Lakes & Rivers", (x0 + 14, y0 + 12), GOLD, self.head)
        self._text(screen, f"{len(waters)} tested in this world", (x0 + 14, y0 + 32), DIM, self.small)
        lh = self.font.get_linesize()
        px, py, pw = x0 + LIST_W + 20, y0 + 16, W - LIST_W - 40
        self._rows = []
        if not waters:
            hint = ("No water tested yet. Point at a lake or river and press E to fill a sample jar, "
                    "then study it at the lab: you'll learn the water's name and start its record.")
            for n, line in enumerate(wrap(self.font, hint, pw)):
                self._text(screen, line, (px, py + 40 + n * lh), DIM)
            return
        self.water_sel = min(self.water_sel, len(waters) - 1)
        top = y0 + 54
        for n, (body, page) in enumerate(waters[:(H - 100) // lh]):
            y = top + n * lh
            rect = pygame.Rect(x0 + 8, y, LIST_W - 16, lh)
            self._rows.append((rect, n))
            if n == self.water_sel:
                glow = pygame.Surface(rect.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 36))
                screen.blit(glow, rect)
                pygame.draw.rect(screen, (255, 240, 150), rect, 1)
            self._text(screen, page.name, (x0 + 24, y + 1))

        body, page = waters[self.water_sel]
        f = world.waters.facts(body)
        self._text(screen, page.name, (px, py), TEXT, self.title)
        kind = ("Lake" if page.kind == "lake" else "River system") + f", {f['size']} tiles of water"
        self._text(screen, kind, (px, py + 34), DIM)
        y = py + 60
        last = page.readings[-1][1]
        for line in wrap(self.font, verdict(last), pw):
            self._text(screen, line, (px, y), GOLD)
            y += lh
        # The readings, newest first.
        y += 6
        cols = [("Sampled", 0), ("Clarity", 150), ("Temp", 215), ("Nutrients", 265), ("Algae", 340), ("Oxygen", 395)]
        for label, dx in cols:
            self._text(screen, label, (px + dx, y), DIM, self.small)
        y += lh
        for date, r in list(reversed(page.readings))[:7]:
            wd = words(r)
            vals = [date.replace("Year ", "Y").replace(" day ", " "), wd["clarity"], wd["temp"], wd["nutrients"],
                    wd["algae"], wd["oxygen"]]
            for (label, dx), v in zip(cols, vals):
                self._text(screen, v, (px + dx, y), TEXT, self.small)
            y += lh - 2
        if len(page.readings) > 7:
            self._text(screen, f"...and {len(page.readings) - 7} older", (px, y), FAINT, self.small)
            y += lh - 2
        # What lives in it, and what's muddying it (as it is today).
        y += 8
        plants = sorted(f["plants"].items(), key=lambda kv: -kv[1])
        known = [world.species_list[world.sp_index[k]].name for k, _ in plants if journal.known(k)]
        unknown = sum(1 for k, _ in plants if not journal.known(k))
        names = known[:6] + ([f"{len(known) - 6} more"] if len(known) > 6 else [])
        if unknown:
            kinds = f"{unknown} kind{'s' if unknown != 1 else ''}"
            names.append(f"{kinds} you don't know yet" if names else f"{kinds}, none you know yet")
        grows = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1] if names else ""
        clues = []
        if f["fords"]:
            clues.append(f"{f['fords']} trail ford{'s' if f['fords'] != 1 else ''}"
                         + (f" ({f['stones']} with stepping stones)" if f["stones"] else " stirring up mud"))
        if f["bare"] > 0.25:
            clues.append(f"bare banks ({100 * f['bare']:.0f}% of the shore): cuttings would hold them")
        if f["burned"]:
            clues.append("fresh burns upstream washing ash and mud in")
        if f["jams"]:
            clues.append(f"{f['jams']} log jam{'s' if f['jams'] != 1 else ''} catching mud, with deep pools")
        facts = [("Water plants", grows or "none yet"), ("Affected by", "; ".join(clues) or "nothing much: it's left alone"),
                 ("First tested", page.first_date), ("Samples", str(len(page.readings)))]
        for label, value in facts:
            self._text(screen, label, (px, y), DIM)
            lines = wrap(self.font, value, pw - 120)
            for n, line in enumerate(lines):
                self._text(screen, line, (px + 120, y + n * lh))
            y += lh * max(1, len(lines)) + 2
        # Every reading so far, as a little chart: is it getting better or worse?
        if len(page.readings) >= 2:
            y += 10
            ch = min(100, y0 + H - 78 - y)
            if ch > 40:
                pygame.draw.rect(screen, FAINT, (px, y, pw, ch), 1)
                rs = [r for _, r in page.readings]
                n = len(rs)
                for label, color, vals, lx in (("clarity", (150, 200, 230), [1 - r["mud"] for r in rs], 0),
                                               ("oxygen", (140, 210, 140), [r["oxygen"] for r in rs], 70),
                                               ("algae", (200, 210, 90), [r["algae"] for r in rs], 140)):
                    pts = [(px + 4 + (pw - 8) * k / (n - 1), y + ch - 4 - (ch - 8) * v) for k, v in enumerate(vals)]
                    pygame.draw.lines(screen, color, False, pts, 2)
                    self._text(screen, label, (px + lx, y + ch + 4), color, self.small)
                note = "every sample, oldest to newest"
                self._text(screen, note, (px + pw - self.small.size(note)[0], y + ch + 4), FAINT, self.small)

    def _variety_facts(self, world, journal, sp):
        """The varieties of this species you've identified, and a hint of how many more are out there."""
        found = world.varieties.of_species(sp.key)
        known = [v for v in found if journal.knows_variety(v.key)]
        lines = [f"{v.name}" + (" (died out)" if v.gone(world.day) else "") for v in known]
        left = len(found) - len(known)
        if left:
            lines.append(f"{left} more you haven't found")
        return [("Varieties", "; ".join(lines))] if lines else []

    def _draw_plants(self, screen, journal, world, plant_art, x0, y0):
        species = self.order(world)
        found = sum(journal.known(sp.key) for sp in species)
        self._text(screen, "Plants", (x0 + 14, y0 + 12), GOLD, self.head)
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
            for line in wrap(self.font, sp.notes, tw):
                self._text(screen, line, (px, y))
                y += lh
            y = max(y + 12, py + PICTURE + 16)
            facts = [("Grows in", habitat_text(sp)), ("Light", light_text(sp)), ("Through the year", year_text(sp))]
            if "network" in sp.hosts:
                facts.append(("Lives on", "sugar stolen from the fungus threads under the trees"))
            elif sp.fungus:
                hosts = [SPECIAL_HOST_WORDS.get(k) or world.species_list[world.sp_index[k]].name for k in sp.hosts]
                facts.append(("Lives on", ", ".join(hosts)))
            facts += [("First sampled", f"{e.first_date}, {e.first_biome.lower()}"),
                      ("Found in", ", ".join(b.lower() for b in e.biomes)),
                      ("Identified", e.identified),
                      *self._variety_facts(world, journal, sp),
                      ("Samples studied", str(e.studied)),
                      ("In this world now", f"about {world.counts[sp.key]}")]
            for label, value in facts:
                self._text(screen, label, (px, y), DIM)
                for n, line in enumerate(wrap(self.font, value, pw - 140)):
                    self._text(screen, line, (px + 140, y + n * lh))
                y += lh * max(1, len(wrap(self.font, value, pw - 140))) + 2


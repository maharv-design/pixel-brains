"""The field journal (J): the one book you open. Its pages, each with a bookmark tab along the top:

  Plants          every species, grouped by kind. The ones you've identified get a page with a
                  picture, field notes and what you've learned; the rest are blank lines to fill.
                  A species that has varieties opens (+ / D, or click it again) into an indented
                  list of them, each with its own page.
  Animals         every kind of animal, named from your notebook (ui/animal_page.py).
  Field guide     the classifier you've trained from your samples (ui/guide_page.py).
  Waters          the lakes, rivers and sea you've tested: every reading, and the small life
                  in each jar under the microscope (ui/waters_page.py).
  Brains          the brain inspector: plant brains read at the lab (ui/brain_page.py), and
                  with G, animal brains worked out from what you watched (ui/animal_brain_page.py).
  Underground     the fungus network under the trees: clues, root samples, a map (ui/network_page.py).
  Populations     how many of each kind of plant, year by year (ui/graph.py).

Tab / Shift+Tab, the number keys 1-7 or a click on a bookmark turn to a page; W/S or the arrow
keys (or the mouse wheel, or a click) move through a list; A/D open and close a plant's
varieties, and change the situation on the Brains page; J or Esc closes the book.

What the lab just taught you (a species or variety identified, an animal named, a new water
reading) is marked "new" in its list, and its page's bookmark gets a dot, until you've looked.
"""
import pygame

import config
from sim import genes as G
from sim.journal import CAPACITY, CATEGORIES, NOTEBOOK, RootSample, WaterSample, category, unknown_name
from sim.varieties import NOTES as VARIETY_NOTES
from ui.animal_page import AnimalPage
from ui.brain_page import BrainPage
from ui.animal_brain_page import AnimalBrainPage
from ui.guide_page import GuidePage
from ui.inspector import SPECIAL_HOST_WORDS
from ui.marks import draw_new
from ui.network_page import NetworkPage
from ui.waters_page import WatersPage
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
SECTIONS = [("plants", "Plants"), ("animals", "Animals"), ("guide", "Field guide"), ("waters", "Waters"), ("brains", "Brains"), ("underground", "Underground"),
            ("populations", "Populations")]
FRESH = {"plants": ("species", "variety"), "animals": ("animal",), "waters": ("water",)}   # which "new" marks show on which page


class _Specimen:
    """A stand-in plant for drawing a page picture: grown, typical size (hue: G.WHITE for a white form)."""
    def __init__(self, sp, i, hue=0):
        self.species, self.stage, self.id, self.size, self.growth, self.hue = sp, "mature", i, 1, 1.0, hue


def day_text(day):
    seasons = ("spring", "summer", "autumn", "winter")
    q = config.DAYS_PER_YEAR // 4
    return f"Year {day // config.DAYS_PER_YEAR + 1}, {seasons[(day % config.DAYS_PER_YEAR) // q]}"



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
        self.selected = ("species", None)   # the plant list's row: ("species", key) or ("variety", vkey)
        self.opened = set()          # species keys whose varieties are showing
        self.scroll = 0
        self._looking = {}           # page -> the "new" thing being looked at (unmarked once you move on)
        self.font = pygame.font.Font(None, 19)
        self.small = pygame.font.Font(None, 17)
        self.head = pygame.font.Font(None, 22)
        self.title = pygame.font.Font(None, 34)
        self._pictures = {}
        self._rows = []              # (screen rect, species index) of the list, for clicks
        self._tabs = []              # (screen rect, section key) of the bookmarks
        self.populations = PopulationGraph()
        self.plant_brains = BrainPage(self.font, self.small, self.head, self.title)
        self.animal_brains = AnimalBrainPage(self.font, self.small, self.head, self.title)
        self.brains = self.plant_brains          # the one showing on the Brains page (G switches)
        self.underground = NetworkPage(self.font, self.small, self.head, self.title)
        self.guide = GuidePage(self.font, self.small, self.head, self.title)
        self.animals = AnimalPage(self.font, self.small, self.head, self.title)
        self.waters = WatersPage(self.font, self.small, self.head, self.title)

    def order(self, world):
        """Species in journal order: by category, then as listed in species.py."""
        return [sp for c in CATEGORIES for sp in world.species_list if category(sp) == c]

    def move(self, step, world, journal=None):
        """Up or down a list. False if this page has no list (nothing moved)."""
        if self.mode == "populations":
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
            return self.waters.move(step, journal, world)
        rows = [r for r in self._plant_lines(world, journal) if r[0] != "head"]
        at = next((n for n, r in enumerate(rows) if (r[0], r[1]) == self.selected), 0)
        self.selected = (rows[(at + step) % len(rows)][0], rows[(at + step) % len(rows)][1])
        return True

    def open_close(self, step, world, journal):
        """A/D on the Plants page: close (A) or open (D) the selected species' varieties (on a
        variety, A goes back up to its species). True if anything changed."""
        what, key = self.selected
        if what == "variety":
            if step < 0:
                self.selected = ("species", key[0])
                self.opened.discard(key[0])
                return True
            return False
        if key is None or not self._has_varieties(world, journal, key):
            return False
        if step > 0 and key not in self.opened:
            self.opened.add(key)
            return True
        if step < 0 and key in self.opened:
            self.opened.discard(key)
            return True
        return False

    def shut(self, journal):
        """The book is closed: whatever you were looking at isn't new any more."""
        for tag in self._looking.values():
            journal.fresh.discard(tag)
        self._looking = {}

    def look_at(self, journal, tag):
        """A page shows this now (called by the pages as they draw). Its "new" mark goes once
        you move on to something else (or close the book)."""
        old = self._looking.get(self.mode)
        if old is not None and old != tag:
            journal.fresh.discard(old)
        self._looking[self.mode] = tag if tag in journal.fresh else None

    def switch_brains(self):
        """G on the Brains page: plants or animals."""
        self.brains = self.animal_brains if self.brains is self.plant_brains else self.plant_brains

    def turn_to(self, mode):
        """Open to a page. True if that's a different page from the one showing."""
        if mode == self.mode:
            return False
        self.mode = mode
        self._rows = []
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
            return self.waters.click(ev.pos) if self.mode == "waters" else self.click(ev.pos, world, journal)
        return False

    def click(self, pos, world=None, journal=None):
        """A click on the plant list: select a row; on the selected species, or on its +/-,
        open or close its varieties."""
        for rect, row in self._rows:
            if rect.collidepoint(pos):
                what, key = row
                toggle = what == "species" and world is not None and self._has_varieties(world, journal, key) and (
                    row == self.selected or pos[0] < rect.x + 18)
                self.selected = row
                if toggle:
                    self.opened ^= {key}
                return True
        return False

    def _picture(self, plant_art, sp, i, hue=0):
        hit = self._pictures.get((sp.key, hue))
        if hit is None:
            look = "fruiting" if sp.fungus else "bloom" if sp.bloom == "autumn" or hue else "green"
            art = plant_art.get(_Specimen(sp, i, hue), 1.0, look)
            img = art.flat.copy()
            img.blit(art.upright, (0, 0))
            rect = img.get_bounding_rect()
            img = img.subsurface(rect).copy() if rect.w and rect.h else img
            w, h = img.get_size()
            scale = max(1, min(5, PICTURE // max(w, 1), PICTURE // max(h, 1)))
            hit = self._pictures[(sp.key, hue)] = pygame.transform.scale(img, (w * scale, h * scale))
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
        self._draw_tabs(screen, x0, y0, journal)
        page = pygame.Rect(x0 + 1, y0 + 1, W - 2, H - FOOT)
        if self.mode == "waters":
            self.waters.draw(screen, page, journal, world, LIST_W)
            waters = self.waters.waters(journal, world)
            self.look_at(journal, ("water", (world.seed, waters[self.waters.sel][0])) if waters else None)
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
            sel = self.animals.selected
            self.look_at(journal, ("animal", self.animals.order()[sel].key) if sel >= 0 else None)
        else:
            self._draw_plants(screen, journal, world, plant_art, x0, y0)
        self._footer(screen, journal, world, x0, y0)

    def _draw_tabs(self, screen, x0, y0, journal=None):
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
            kinds = FRESH.get(key, ())
            if journal is not None and any(tag[0] in kinds for tag in journal.fresh):   # something new on this page
                pygame.draw.circle(screen, GOLD, (rect.right - 8, rect.y + (9 if on else 7)), 3)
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
        hint = ("Tab pages   J close" if self.mode == "populations" else
                "W/S move   A/D close/open varieties   Tab pages   J close" if self.mode == "plants" else
                "W/S move   A/D situation   drag sliders   G plants/animals   Tab pages   J close" if self.mode == "brains" else
                "W/S water   A/D what's in the jar   Tab pages   J close" if self.mode == "waters" else
                "W/S move   Tab pages   J close")
        self._text(screen, hint, (x0 + W - 14 - self.small.size(hint)[0], y0 + H - 25), FAINT, self.small)

    # --- the Plants page ---

    def _varieties(self, world, sp_key):
        """The varieties of a species the world has grown so far, oldest first."""
        return sorted(world.varieties.of_species(sp_key), key=lambda v: v.first_day)

    def _has_varieties(self, world, journal, sp_key):
        return journal is not None and journal.known(sp_key) and bool(self._varieties(world, sp_key))

    def _plant_lines(self, world, journal):
        """The list: (kind, key, text) per line, kind "head", "species" or "variety"; a species'
        varieties under it, indented, when it's open."""
        species = self.order(world)
        counts = journal.counts(species)
        lines = []
        for c in CATEGORIES:
            k, n = counts[c]
            lines.append(("head", None, f"{c}  {k}/{n}"))
            for sp in species:
                if category(sp) != c:
                    continue
                lines.append(("species", sp.key, sp.name if journal.known(sp.key) else "? ? ?"))
                if sp.key in self.opened and self._has_varieties(world, journal, sp.key):
                    for v in self._varieties(world, sp.key):
                        lines.append(("variety", v.key, v.name if journal.knows_variety(v.key) else "? ? ?"))
        return lines

    def _variety_facts(self, world, journal, sp):
        """The varieties of this species you've identified, and a hint of how many more are out there."""
        found = self._varieties(world, sp.key)
        known = [v for v in found if journal.knows_variety(v.key)]
        if not found:
            return []
        left = len(found) - len(known)
        text = (f"{len(known)} identified" if known else "none identified yet") + (f", {left} more to find" if left else "")
        return [("Varieties", text + ("  (A to close the list)" if sp.key in self.opened else "  (D to open the list)"))]

    def _draw_plants(self, screen, journal, world, plant_art, x0, y0):
        species = self.order(world)
        found = sum(journal.known(sp.key) for sp in species)
        self._text(screen, "Plants", (x0 + 14, y0 + 12), GOLD, self.head)
        self._text(screen, f"{found} of {len(species)} species identified", (x0 + 14, y0 + 32), DIM, self.small)

        # --- the list, with category headers; scrolls to keep the selection in view ---
        lines = self._plant_lines(world, journal)
        rows = [(l[0], l[1]) for l in lines if l[0] != "head"]
        if self.selected not in rows:             # (first time, or its species was closed)
            what, key = self.selected
            self.selected = ("species", key[0]) if what == "variety" and ("species", key[0]) in rows else rows[0]
        lh = self.font.get_linesize()
        top, room = y0 + 54, (H - 54 - 44) // lh
        sel_line = next(n for n, l in enumerate(lines) if (l[0], l[1]) == self.selected)
        self.scroll = min(max(self.scroll, sel_line - room + 1), sel_line - 1 if sel_line > 0 else 0)
        self.scroll = max(0, min(self.scroll, len(lines) - room))
        self._rows = []
        for n, (kind, key, text) in enumerate(lines[self.scroll:self.scroll + room]):
            y = top + n * lh
            if kind == "head":
                self._text(screen, text, (x0 + 14, y + 2), GOLD, self.small)
                continue
            rect = pygame.Rect(x0 + 8, y, LIST_W - 16, lh)
            self._rows.append((rect, (kind, key)))
            if (kind, key) == self.selected:
                glow = pygame.Surface(rect.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 36))
                screen.blit(glow, rect)
                pygame.draw.rect(screen, (255, 240, 150), rect, 1)
            if kind == "species":
                known = journal.known(key)
                if self._has_varieties(world, journal, key):
                    self._text(screen, "-" if key in self.opened else "+", (x0 + 13, y + 1), GOLD)
                self._text(screen, text, (x0 + 24, y + 1), TEXT if known else FAINT)
            else:                                     # a variety: indented under its species
                known = journal.knows_variety(key)
                pygame.draw.line(screen, FAINT, (x0 + 28, y), (x0 + 28, y + lh // 2))
                pygame.draw.line(screen, FAINT, (x0 + 28, y + lh // 2), (x0 + 35, y + lh // 2))
                name = text if self.small.size(text)[0] < LIST_W - 90 else text[:28] + "..."
                self._text(screen, name, (x0 + 40, y + 2), TEXT if known else FAINT, self.small)
            if (kind, key) in journal.fresh:
                draw_new(screen, self.small, rect)

        # --- the page ---
        self.look_at(journal, self.selected)
        px, py, pw = x0 + LIST_W + 20, y0 + 16, W - LIST_W - 40
        if self.selected[0] == "variety":
            self._draw_variety(screen, journal, world, plant_art, self.selected[1], px, py, pw, lh)
            return
        i = next(n for n, sp in enumerate(species) if sp.key == self.selected[1])
        sp = species[i]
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
            pic = self._picture(plant_art, sp, i)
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
            self._facts(screen, facts, px, y, pw, lh)

    def _facts(self, screen, facts, px, y, pw, lh):
        for label, value in facts:
            self._text(screen, label, (px, y), DIM)
            for n, line in enumerate(wrap(self.font, value, pw - 140)):
                self._text(screen, line, (px + 140, y + n * lh))
            y += lh * max(1, len(wrap(self.font, value, pw - 140))) + 2
        return y

    def _draw_variety(self, screen, journal, world, plant_art, vkey, px, py, pw, lh):
        """A variety's own page: what makes it different, where and when it turned up, how it's doing."""
        v = world.varieties.found[vkey]
        sp = world.species_list[world.sp_index[vkey[0]]]
        white = v.trait == "white"
        if not journal.knows_variety(vkey):
            self._text(screen, "? ? ?", (px, py), FAINT, self.title)
            self._text(screen, f"A variety of {sp.name}", (px, py + 34), DIM)
            hint = (f"Somewhere out there a patch of {sp.name} has grown different from the rest. "
                    "Find it, take a sample (E) and study it at the lab.")
            for n, line in enumerate(wrap(self.font, hint, pw)):
                self._text(screen, line, (px, py + 70 + n * lh), DIM)
            return
        pic = self._picture(plant_art, sp, 0, G.WHITE if white else 0)
        box = pygame.Rect(px + pw - PICTURE, py, PICTURE, PICTURE)
        screen.blit(pic, (box.centerx - pic.get_width() // 2, box.bottom - pic.get_height()))
        tw = pw - PICTURE - 12
        for n, line in enumerate(wrap(self.title, v.name, tw)):
            self._text(screen, line, (px, py + n * 30), TEXT, self.title)
        y = py + 34 + 30 * (len(wrap(self.title, v.name, tw)) - 1)
        self._text(screen, ("A form (a rare sport) of " if white else "A local variety of ") + sp.name, (px, y), DIM)
        y += 28
        note = VARIETY_NOTES[v.trait]
        for line in wrap(self.font, note[0].upper() + note[1:] + ".", tw):
            self._text(screen, line, (px, y))
            y += lh
        if not white:
            y += 4
            for line in wrap(self.font, "Its seeds carry the difference: plants that grew up where this suits them "
                                        "passed it on, and over the years their patch became its own kind.", tw):
                self._text(screen, line, (px, y), DIM)
                y += lh
        y = max(y + 12, py + PICTURE + 16)
        e = journal.entries[vkey[0]]
        now = ("died out" if v.gone(world.day) else "waiting as seed in the soil" if v.count == 0
               else f"about {v.count} (the most there have been: {v.peak})")
        self._facts(screen, [("First seen", f"{day_text(v.first_day)}, {world.terrain.biome_name(*v.where).lower()}"),
                             ("Identified", e.varieties[vkey]),
                             ("In this world now", now)], px, y, pw, lh)

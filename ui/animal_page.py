"""The journal's Animals page (PLAN.md 19b): every kind of animal, birds then mammals.

At the top of the list, your notebook: the pages waiting for the lab, and every call you've
recorded (C), to click and hear again.

The ones the lab has named (from your notebook: animals watched, calls recorded, signs taken)
get a page: picture, field notes, where and when you've found it, what it eats (from its signs),
its calls and signs, and its behaviors to witness, filled in as you see them; a map of where
you've found it, and your counts of it along your routes over the years (V, sim/fieldwork.py),
beside the real numbers. The rest are blank lines, with the records the lab has so far.
"""
import numpy as np
import pygame

from ui.marks import draw_new

from sim.critters import CALLS, FOODS, KINDS, behaviors
from sim.journal import NAME_AFTER, NOTEBOOK
from sim.signs import TYPES

TEXT = (235, 235, 220)
DIM = (150, 150, 138)
FAINT = (95, 95, 88)
GOLD = (255, 236, 160)
GREEN = (150, 210, 140)
PICTURE = 150
MAP = 132                     # the range map, pixels a side
CHART_H = 104
ROUTE_COLORS = ((255, 214, 120), (140, 200, 255), (230, 140, 200), (150, 220, 150), (240, 160, 110))
GROUPS = (("bird", "Birds"), ("mammal", "Mammals"), ("shore", "Shore life"))
GROUP_WORD = {"bird": "Bird", "mammal": "Mammal", "shore": "Shore life"}
BOOK = -1                     # the list's first line: your notebook and recordings
HOW_WORDS = {"watch": "watched", "call": "recorded", "sign": "took"}
ACTIVE_WORDS = {"day": "by day", "dusk": "at dawn, dusk and through the night", "night": "at night"}
FOOD_WORDS = {"bugs": "bugs and worms", "berries": "berries", "seeds": "seeds", "nuts": "acorns", "cones": "conifer cones",
              "fungi": "mushrooms", "grass": "grass and flowers", "browse": "twigs and buds", "grubs": "beetle grubs",
              "fish": "fish", "weed": "water plants"}
BLANK = ("Not named yet. Watch animals (point and hold Q), record the calls you hear (C), or take "
         f"the signs they leave (E on tracks, droppings, feathers). Study your notebook at the lab: "
         f"{NAME_AFTER} records of one kind and the lab can name it.")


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


def _event_of(rec):
    """The sound a recorded call was (sim/events.py), worked out for ones kept before it was saved."""
    if rec.event:
        return rec.event
    k = KINDS[rec.key]
    call = next((c for c, words in (k.calls or {}).items() if words == rec.what), "song")
    evs = CALLS.get(call, ("bird_song",))
    return next((e for e in evs if e.startswith(k.group)), evs[0])


def _join(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


class AnimalPage:
    def __init__(self, font, small, head, title):
        self.font, self.small, self.head, self.title = font, small, head, title
        self.selected = 0
        self.scroll = 0
        self._rows = []
        self._pictures = {}
        self._art = None
        self._maps = {}
        self._recs = []               # (rect, record): the recordings on screen, to click
        self._play = None             # (event, kind key): a recording clicked, for main.py to play
        self.rec_scroll = 0

    def take_play(self):
        """The recording just clicked, as (event, kind key) for the sound board, once."""
        play, self._play = self._play, None
        return play

    def order(self):
        return [k for g, _ in GROUPS for k in KINDS.values() if k.group == g]

    def move(self, step, journal):
        n = len(self.order()) + 1                              # (and the notebook, at the top)
        self.selected = (self.selected + 1 + step) % n - 1
        return True

    def wheel(self, step, pos, journal):
        """The mouse wheel: over the recordings, scroll them; elsewhere, move down the list."""
        if self.selected == BOOK and self._recs and pos[0] > self._recs[0][0].x:
            self.rec_scroll = max(0, self.rec_scroll + step)
            return True
        return self.move(step, journal)

    def click(self, pos):
        for rect, rec in self._recs:
            if rect.collidepoint(pos):
                self._play = (_event_of(rec), rec.key)
                return True
        for rect, i in self._rows:
            if rect.collidepoint(pos):
                self.selected = i
                return True
        return False

    def _text(self, screen, text, pos, color=TEXT, font=None):
        screen.blit((font or self.font).render(text, True, color), pos)

    def _para(self, screen, text, x, y, width, color=TEXT, font=None):
        font = font or self.font
        for line in _wrap(font, text, width):
            self._text(screen, line, (x, y), color, font)
            y += font.get_linesize()
        return y

    def _picture(self, k):
        hit = self._pictures.get(k.key)
        if hit is None:
            if self._art is None:
                from render.critter_art import CritterArt
                self._art = CritterArt()
            img, _ = self._art.get(k, "sit", 1)
            rect = img.get_bounding_rect()
            img = img.subsurface(rect).copy() if rect.w and rect.h else img
            w, h = img.get_size()
            scale = max(1, min(12, PICTURE // max(w, 1), PICTURE // max(h, 1)))
            hit = self._pictures[k.key] = pygame.transform.scale(img, (w * scale, h * scale))
        return hit

    def _map(self, world):
        """A small top-down map of the world (water, land by height, the lab), made once."""
        hit = self._maps.get(world.seed)
        if hit is None:
            t = world.terrain
            step = max(1, max(world.width, world.height) // MAP)
            elev = t.elevation[::step, ::step].astype(np.float32)
            water = t.is_water[::step, ::step]
            lo, hi = float(elev.min()), float(max(elev.max(), 1))
            u = np.clip((elev - lo) / max(1.0, hi - lo), 0, 1)[..., None]
            land = (1 - u) * np.array([70, 104, 58]) + u * np.array([150, 140, 120])
            rgb = np.where(water[..., None], np.array([46, 78, 120]), land)
            rgb = np.where(t.wall[::step, ::step][..., None], np.array([120, 118, 116]), rgb)
            img = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)).astype(np.uint8))
            hit = self._maps[world.seed] = (pygame.transform.scale(img, (MAP, MAP)), step)
        return hit

    def _draw_range(self, screen, e, world, x, y):
        img, step = self._map(world)
        screen.blit(img, (x, y))
        pygame.draw.rect(screen, DIM, (x - 1, y - 1, MAP + 2, MAP + 2), 1)
        sx, sy = MAP / world.width, MAP / world.height
        lx, ly = world.lab.center
        pygame.draw.line(screen, TEXT, (x + lx * sx - 3, y + ly * sy - 3), (x + lx * sx + 3, y + ly * sy + 3))
        pygame.draw.line(screen, TEXT, (x + lx * sx - 3, y + ly * sy + 3), (x + lx * sx + 3, y + ly * sy - 3))
        for (tx, ty), _ in e.sightings:
            pygame.draw.rect(screen, (255, 120, 90), (round(x + tx * sx) - 1, round(y + ty * sy) - 1, 3, 3))
        self._text(screen, f"Where you've found it ({len(e.sightings)})", (x, y + MAP + 4), DIM, self.small)
        self._text(screen, "x: the lab", (x, y + MAP + 4 + self.small.get_linesize()), FAINT, self.small)

    def _draw_counts(self, screen, k, journal, world, x, y, w):
        """Your counts of it along your routes (per 100 tiles walked), and faintly, the real
        number living here."""
        self._text(screen, "Your counts", (x, y), GOLD, self.small)
        top = y + self.small.get_linesize() + 2
        counts = journal.route_counts
        if not counts:
            self._para(screen, "None yet. Out on a trail, press V, walk a route (at least 40 tiles) and press V "
                               "again: every animal you see or hear is tallied. Walk the same route through the "
                               "seasons and years and watch the numbers change.", x, top, w, FAINT, self.small)
            return
        h = CHART_H
        box = pygame.Rect(x, top, w, h)
        pygame.draw.rect(screen, (40, 40, 36), box)
        now = float(world.time)
        d0 = min(min(c.day for c in counts), now - 120)
        span = max(1.0, now - d0)
        X = lambda d: box.x + 4 + (d - d0) / span * (box.w - 8)
        hist = [(d, n[world.critters.kind_index[k.key]]) for d, n in world.critters.history if d >= d0]
        if len(hist) > 1:
            peak = max(1, max(n for _, n in hist))
            pts = [(X(d), box.bottom - 4 - n / peak * (h - 12)) for d, n in hist]
            pygame.draw.lines(screen, (90, 92, 84), False, pts)
        vals = [(c.day, c.per_100(k.key), c.route) for c in counts]
        top_v = max(1.0, max(v for _, v, _ in vals))
        by_route = {}
        for d, v, r in vals:
            by_route.setdefault(r, []).append((X(d), box.bottom - 4 - v / top_v * (h - 12)))
        for r, pts in by_route.items():
            col = ROUTE_COLORS[r % len(ROUTE_COLORS)]
            if len(pts) > 1:
                pygame.draw.lines(screen, col, False, pts)
            for p in pts:
                pygame.draw.rect(screen, col, (round(p[0]) - 1, round(p[1]) - 1, 3, 3))
        last = counts[-1]
        ly = box.bottom + 3
        self._text(screen, f"{len(counts)} count{'s' if len(counts) != 1 else ''} on "
                           f"{len(journal.routes)} route{'s' if len(journal.routes) != 1 else ''}; the last: "
                           f"{last.total(k.key)} ({last.per_100(k.key):.1f} per 100 tiles)", (x, ly), DIM, self.small)
        self._text(screen, "dots: yours, by route;  gray: how many really live here", (x, ly + self.small.get_linesize()),
                   FAINT, self.small)

    def _draw_book(self, screen, rect, journal, px, py, pw):
        """Your notebook: the pages waiting for the lab, then every call you've recorded."""
        self._text(screen, "Your notebook", (px, py), TEXT, self.title)
        y = self._para(screen, "Pages stay here until you study them at the lab (E at its door). Every call "
                               "you record (C) is also kept below: click one to hear it again.",
                       px, py + 40, min(pw, 640), DIM, self.small) + 10
        waiting = journal.notebook
        self._text(screen, f"Waiting for the lab  ({len(waiting)} of {NOTEBOOK} pages)", (px, y), GOLD, self.small)
        y += self.small.get_linesize() + 2
        if not waiting:
            self._text(screen, "Nothing yet: watch animals (Q), record calls (C) or take signs (E).", (px + 8, y),
                       FAINT, self.small)
            y += self.small.get_linesize()
        for r in waiting[-6:]:
            y = self._para(screen, f"- {r.line()}, {r.date}, {r.biome.lower()}", px + 8, y, pw - 8, TEXT, self.small)
        if len(waiting) > 6:
            self._text(screen, f"  ...and {len(waiting) - 6} earlier", (px + 8, y), FAINT, self.small)
            y += self.small.get_linesize()
        y += 12
        recs = journal.recordings[::-1]                          # newest first
        self._text(screen, f"Recordings  ({len(recs)})", (px, y), GOLD, self.small)
        y += self.small.get_linesize() + 4
        if not recs:
            self._para(screen, "None yet. When you hear a bird or an animal call, press C straight away.",
                       px + 8, y, min(pw, 600), FAINT, self.small)
            return
        lh = self.small.get_linesize() + 4
        room = max(1, (rect.bottom - y - 8) // lh)
        self.rec_scroll = min(self.rec_scroll, max(0, len(recs) - room))
        mouse = pygame.mouse.get_pos()
        for n, rec in enumerate(recs[self.rec_scroll:self.rec_scroll + room]):
            r = pygame.Rect(px, y + n * lh, pw, lh)
            if r.collidepoint(mouse):
                glow = pygame.Surface(r.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 30))
                screen.blit(glow, r)
            self._recs.append((r, rec))
            who = KINDS[rec.key].name if journal.knows_animal(rec.key) else "? ? ?"
            pending = any(p is rec for p in journal.notebook)
            self._text(screen, ">", (px + 4, r.y + 2), GOLD, self.small)
            self._text(screen, rec.what, (px + 20, r.y + 2), TEXT, self.small)
            tail = f"{who}   {rec.date}, {rec.biome.lower()}" + ("   (not studied yet)" if pending else "")
            self._text(screen, tail, (px + max(260, pw // 2), r.y + 2), DIM, self.small)
        if len(recs) > room:
            self._text(screen, f"{self.rec_scroll + 1}-{min(len(recs), self.rec_scroll + room)} of {len(recs)}: "
                               "scroll for more", (px, rect.bottom - self.small.get_linesize() - 2), FAINT, self.small)

    def draw(self, screen, rect, journal, world, list_w):
        x0, y0 = rect.x - 1, rect.y - 1
        kinds = self.order()
        named = sum(journal.knows_animal(k.key) for k in kinds)
        self._text(screen, "Animals", (x0 + 14, y0 + 12), GOLD, self.head)
        self._text(screen, f"{named} of {len(kinds)} named   notebook: {len(journal.notebook)} to study",
                   (x0 + 14, y0 + 32), DIM, self.small)

        # --- the list ---
        lines = [("row", f"Your notebook  ({len(journal.notebook)})", BOOK)]
        for g, label in GROUPS:
            sel = [i for i, k in enumerate(kinds) if k.group == g]
            lines.append(("head", f"{label}  {sum(journal.knows_animal(kinds[i].key) for i in sel)}/{len(sel)}", None))
            for i in sel:
                k = kinds[i]
                if journal.knows_animal(k.key):
                    text = k.name
                else:
                    n = len(journal.pending.get(k.key, []))
                    text = f"? ? ?   ({n} of {NAME_AFTER} records)" if n else "? ? ?"
                lines.append(("row", text, i))
        lh = self.font.get_linesize()
        top, room = y0 + 54, (rect.h - 60) // lh
        sel_line = next(n for n, l in enumerate(lines) if l[2] == self.selected)
        self.scroll = max(0, min(self.scroll, sel_line - 1), sel_line - room + 1)
        self._rows = []
        for n, (kind, text, i) in enumerate(lines[self.scroll:self.scroll + room]):
            y = top + n * lh
            if kind == "head":
                self._text(screen, text, (x0 + 14, y + 2), GOLD, self.small)
                continue
            r = pygame.Rect(x0 + 8, y, list_w - 16, lh)
            self._rows.append((r, i))
            if i == self.selected:
                glow = pygame.Surface(r.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 36))
                screen.blit(glow, r)
                pygame.draw.rect(screen, (255, 240, 150), r, 1)
            known = i == BOOK or journal.knows_animal(kinds[i].key)
            self._text(screen, text, (x0 + 24, y + 1), GOLD if i == BOOK else TEXT if known else FAINT)
            if i != BOOK and ("animal", kinds[i].key) in journal.fresh:
                draw_new(screen, self.small, r)

        # --- the page ---
        self._recs = []
        if self.selected == BOOK:
            self._draw_book(screen, rect, journal, x0 + list_w + 20, y0 + 16, rect.w - list_w - 40)
            return
        k = kinds[self.selected]
        px, py, pw = x0 + list_w + 20, y0 + 16, rect.w - list_w - 40
        e = journal.animals.get(k.key)
        if e is None:
            self._text(screen, "? ? ?", (px, py), FAINT, self.title)
            self._text(screen, GROUP_WORD[k.group], (px, py + 34), DIM)
            y = py + 66
            waiting = journal.pending.get(k.key, [])
            if waiting:
                y = self._para(screen, f"The lab has {len(waiting)} record{'s' if len(waiting) != 1 else ''} of "
                                       f"this one, and needs {NAME_AFTER} to name it:", px, y, pw, TEXT) + 4
                for r in waiting[-6:]:
                    y = self._para(screen, f"- {r.line()}, {r.date}, {r.biome.lower()}", px + 8, y, pw - 8, DIM,
                                   self.small)
                y += 8
            self._para(screen, BLANK, px, y, min(pw, 560), DIM)
            return

        pic = self._picture(k)
        box = pygame.Rect(px + pw - PICTURE, py, PICTURE, PICTURE)
        screen.blit(pic, (box.centerx - pic.get_width() // 2, box.bottom - pic.get_height()))
        tw = pw - PICTURE - 12
        self._text(screen, k.name, (px, py), TEXT, self.title)
        self._text(screen, GROUP_WORD[k.group] + ": " + k.looks, (px, py + 34), DIM)
        y = self._para(screen, " ".join(k.notes.split()), px, py + 60, tw, TEXT, self.small)
        y = max(y + 10, py + PICTURE + 10)

        # Facts, left column; behaviors, right column.
        cw = pw // 2 + 30
        ate = []
        for a in e.ate:
            if a in FOODS:
                ate.append(FOOD_WORDS.get(a, a))
            elif a in KINDS:
                ate.append(KINDS[a].name if journal.knows_animal(a) else "an animal you haven't named")
        ate = list(dict.fromkeys(ate))
        signs = [f"{TYPES[t][1].lower()}" + (f" ({n})" if n > 1 else "") for t, n in e.signs.items()]
        calls = [b[len("heard: "):] for b in e.behaviors if b.startswith("heard: ")]
        facts = [("Lives in", _join(b.lower() for b in k.habitat)),
                 ("Active", ACTIVE_WORDS.get(k.active, k.active)),
                 ("Eats", _join(ate) if ate else "its signs will tell you (droppings, pellets, kills)"),
                 ("Calls", "; ".join(calls) if calls else "none recorded yet (C)"),
                 ("Signs found", _join(signs) if signs else "none yet"),
                 ("Found", f"{_join(b.lower() for b in e.biomes)}; {_join(e.seasons)}"
                           + (f"; {_join(e.times)}" if e.times else "")),
                 ("Records", f"{e.records} ({e.watched} watched)"),
                 ("Identified", e.identified),
                 ("In this world now", f"about {world.critters.count(k.key)}")]
        fy = y
        for label, value in facts:
            self._text(screen, label, (px, fy), DIM, self.small)
            for n, line in enumerate(_wrap(self.small, value, cw - 120)):
                self._text(screen, line, (px + 110, fy + n * self.small.get_linesize()), TEXT, self.small)
            fy += self.small.get_linesize() * max(1, len(_wrap(self.small, value, cw - 120))) + 2
        my = fy + 10
        if my + MAP + 40 <= rect.bottom:
            self._draw_range(screen, e, world, px + 1, my)
            self._draw_counts(screen, k, journal, world, px + MAP + 16, my, cw - MAP - 26)

        bx, bw = px + cw + 10, pw - cw - 10
        every = [b for b in behaviors(k) if not b.startswith("heard: ")]
        seen = [b for b in e.behaviors if not b.startswith("heard: ")]
        extra = [b for b in seen if b not in every]
        total = len(every) + len(extra)
        got = len([b for b in every if b in e.behaviors]) + len(extra)
        self._text(screen, f"Seen it doing ({got} of {total})", (bx, y), GOLD, self.small)
        by = y + self.small.get_linesize() + 2
        for b in every + extra:
            if b in e.behaviors:
                self._text(screen, "+ " + b, (bx, by), GREEN, self.small)
            else:
                self._text(screen, "- . . .", (bx, by), FAINT, self.small)
            by += self.small.get_linesize()
        if got < total:
            self._para(screen, "Watch it (hold Q) at different times of day and through the seasons.",
                       bx, by + 4, bw, FAINT, self.small)

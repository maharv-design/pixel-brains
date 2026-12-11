"""The journal's Waters page: every lake, river and stretch of sea you've tested.

Left: the waters, lakes and rivers first, then the sea. Right, for the one picked:
  Lakes and rivers - how it was each time (clarity, warmth, nutrients, algae, oxygen), what
                     grows in it and what's muddying it, and a chart of every reading.
  The sea          - how it was each time (warmth, saltiness, clarity, nutrients, oxygen, pH,
                     plankton), the currents when you filled the jar (along the coast, and the
                     tide in or out), upwelling, and a chart of the seasons.
  Both             - "Under the microscope": the small life the lab counted in the latest jar
                     (sim/plankton.py), with a little drawing of each. A/D (or a click) picks one
                     to read about. Fresh water gets a score from the animals off the bed (how
                     clean it has been for months); sea water a word on which plankton lead, and
                     a warning if there are toxin-makers in numbers that matter.
"""
import zlib

import pygame

from ui.marks import draw_new

from sim import plankton
from sim.ocean import current_words, sea_verdict, sea_words
from sim.plankton import ORGANISMS
from sim.waters import verdict, words

TEXT = (235, 235, 220)
DIM = (150, 150, 138)
FAINT = (95, 95, 88)
GOLD = (255, 236, 160)
WARN = (240, 150, 120)
COL_A = 430                   # the readings column; the microscope column takes the rest


def _wrap(font, text, width):
    out, line = [], ""
    for w in text.split():
        trial = f"{line} {w}".strip()
        if font.size(trial)[0] > width and line:
            out.append(line)
            line = w
        else:
            line = trial
    if line:
        out.append(line)
    return out


def _short(date):
    return date.replace("Year ", "Y").replace(" day ", " ")


# --- little drawings of the organisms (14 x 14 pixels, as under a microscope) ---

def _icon(o):
    s = pygame.Surface((14, 14), pygame.SRCALPHA)
    g, k = o.group, o.key
    gold, green, clear = (196, 168, 90), (110, 170, 80), (200, 220, 225)
    if g == "diatom":
        if k in ("asterionella",):
            for a, b in (((7, 7), (2, 2)), ((7, 7), (12, 2)), ((7, 7), (2, 12)), ((7, 7), (12, 12))):
                pygame.draw.line(s, gold, a, b, 2)
        elif k in ("chaetoceros", "thalassiosira"):
            for x in (1, 5, 9):
                pygame.draw.rect(s, gold, (x, 5, 4, 4))
                if k == "chaetoceros":
                    pygame.draw.line(s, (220, 200, 140), (x + 1, 5), (x - 1, 1))
                    pygame.draw.line(s, (220, 200, 140), (x + 2, 8), (x + 4, 12))
        elif k == "pseudonitzschia":
            for i in range(3):
                pygame.draw.line(s, gold, (1 + i * 3, 10 - i * 3), (6 + i * 3, 9 - i * 3), 1)
        else:
            pygame.draw.ellipse(s, gold, (1, 4, 12, 6))
            pygame.draw.line(s, (120, 100, 50), (3, 7), (10, 7))
    elif g == "green alga":
        if k == "volvox":
            pygame.draw.circle(s, green, (7, 7), 6, 1)
            for p in ((5, 5), (8, 6), (6, 9), (9, 9)):
                s.set_at(p, (150, 210, 110))
        else:
            pygame.draw.rect(s, (90, 150, 70), (0, 5, 14, 4))
            for x in range(0, 14, 3):
                pygame.draw.line(s, (170, 220, 120), (x, 5), (x + 2, 8))
    elif g == "cyanobacterium":
        for p in ((4, 4), (7, 5), (10, 4), (5, 8), (8, 8), (6, 11), (10, 9), (3, 7)):
            pygame.draw.circle(s, (70, 160, 150), p, 1)
    elif g == "protozoan":
        if k == "vorticella":
            pygame.draw.line(s, clear, (7, 13), (7, 7))
            pygame.draw.polygon(s, clear, [(3, 2), (11, 2), (7, 7)])
        else:
            pygame.draw.ellipse(s, clear, (1, 4, 12, 6))
            pygame.draw.circle(s, (150, 170, 170), (8, 7), 1)
    elif g == "rotifer":
        pygame.draw.polygon(s, (210, 190, 150), [(3, 3), (11, 3), (9, 11), (5, 11)])
        pygame.draw.line(s, (240, 230, 200), (3, 2), (11, 2))
    elif g == "water flea":
        pygame.draw.ellipse(s, (190, 200, 190), (2, 2, 10, 10), 1)
        s.set_at((4, 5), (30, 30, 30))
        pygame.draw.line(s, (190, 200, 190), (3, 4), (1, 1))
    elif g == "copepod":
        pygame.draw.ellipse(s, (210, 190, 150) if o.water == "sea" else (190, 180, 150), (4, 3, 6, 8))
        pygame.draw.line(s, (210, 200, 170), (6, 3), (1, 1))
        pygame.draw.line(s, (210, 200, 170), (8, 3), (13, 1))
        pygame.draw.line(s, (210, 200, 170), (7, 11), (7, 13))
        s.set_at((7, 4), (220, 50, 40))
    elif g == "insect larva":
        col = (150, 120, 80) if o.score >= 5 else (190, 80, 60) if k == "midge_larva" else (120, 110, 90)
        for i in range(5):
            pygame.draw.circle(s, col, (2 + i * 2, 7 + (i % 2)), 2)
        if k in ("mayfly_nymph", "stonefly_nymph"):
            pygame.draw.line(s, col, (11, 7), (13, 4))
            pygame.draw.line(s, col, (11, 8), (13, 11))
    elif g == "worm":
        pts = [(x, 7 + (2 if x % 4 < 2 else -2)) for x in range(0, 14, 2)]
        pygame.draw.lines(s, (190, 60, 60), False, pts, 1)
    elif g == "dinoflagellate":
        col = (190, 90, 60) if k == "alexandrium" else (150, 190, 220) if k == "noctiluca" else (170, 120, 70)
        if k == "noctiluca":
            pygame.draw.circle(s, col, (7, 7), 6, 1)
            pygame.draw.circle(s, (120, 200, 255), (7, 7), 2)
        else:
            pygame.draw.polygon(s, col, [(7, 3), (11, 7), (7, 11), (3, 7)])
            if k == "ceratium":
                pygame.draw.line(s, col, (7, 3), (7, 0))
                pygame.draw.line(s, col, (5, 10), (2, 13))
                pygame.draw.line(s, col, (9, 10), (12, 13))
    elif g == "krill":
        pygame.draw.arc(s, (230, 140, 130), (1, 2, 12, 10), 0.3, 3.0, 3)
        s.set_at((11, 5), (30, 30, 30))
    elif g == "larva":
        pygame.draw.circle(s, clear, (7, 8), 4, 1)
        if k == "crab_zoea":
            pygame.draw.line(s, clear, (7, 4), (7, 0))
            s.set_at((6, 7), (30, 30, 30))
        elif k == "fish_eggs":
            pygame.draw.circle(s, (230, 200, 90), (8, 7), 1)
        elif k == "barnacle_nauplius":
            pygame.draw.polygon(s, clear, [(2, 4), (12, 4), (7, 12)], 1)
    elif g == "jelly":
        pygame.draw.circle(s, clear, (7, 6), 5, 1)
        for x, c in ((5, (240, 120, 120)), (7, (120, 240, 140)), (9, (120, 160, 250))):
            pygame.draw.line(s, c, (x, 3), (x, 9))
        pygame.draw.line(s, clear, (6, 11), (4, 13))
    return s


class WatersPage:
    def __init__(self, font, small, head, title):
        self.font, self.small, self.head, self.title = font, small, head, title
        self.sel = 0                 # which water
        self.org = 0                 # which organism in its latest jar
        self._rows = []              # (rect, ("water", i) or ("org", i))
        self._icons = {}

    # --- moving about ---

    @staticmethod
    def waters(journal, world):
        """[(body, page)]: lakes and rivers in the order you first tested them, then the sea."""
        got = journal.world_waters(world) if journal else []
        return [w for w in got if w[0][0] != "sea"] + [w for w in got if w[0][0] == "sea"]

    def move(self, step, journal, world):
        n = len(self.waters(journal, world))
        if not n:
            return False
        self.sel, self.org = (self.sel + step) % n, 0
        return True

    def cycle(self, step):
        self.org += step
        return True

    def click(self, pos):
        for rect, (what, i) in self._rows:
            if rect.collidepoint(pos):
                if what == "water":
                    self.sel, self.org = i, 0
                else:
                    self.org = i
                return True
        return False

    def _t(self, screen, text, pos, color=TEXT, font=None):
        screen.blit((font or self.font).render(text, True, color), pos)

    def _para(self, screen, text, x, y, w, color=TEXT, font=None):
        font = font or self.font
        for line in _wrap(font, text, w):
            self._t(screen, line, (x, y), color, font)
            y += font.get_linesize()
        return y

    # --- drawing ---

    def draw(self, screen, page, journal, world, list_w):
        waters = self.waters(journal, world)
        x0, y0 = page.x - 1, page.y - 1
        self._t(screen, "Waters", (x0 + 14, y0 + 12), GOLD, self.head)
        self._t(screen, f"{len(waters)} tested in this world", (x0 + 14, y0 + 32), DIM, self.small)
        lh = self.font.get_linesize()
        px, py, pw = x0 + list_w + 20, y0 + 16, page.w - list_w - 38
        self._rows = []
        if not waters:
            hint = ("No water tested yet. Point at a lake, a river or the sea and press E to fill a sample jar, "
                    "then study it at the lab: you'll learn the water's name, start its record, and see "
                    "what's living in it under the microscope.")
            self._para(screen, hint, px, py + 40, pw, DIM)
            return
        self.sel = min(self.sel, len(waters) - 1)
        y = y0 + 54
        last_kind = None
        for n, (body, pg) in enumerate(waters):
            kind = "sea" if body[0] == "sea" else "fresh"
            if kind != last_kind:
                self._t(screen, "The sea" if kind == "sea" else "Lakes & rivers", (x0 + 14, y + 2), GOLD, self.small)
                y += lh
                last_kind = kind
            if y > y0 + page.h - 30:
                break
            rect = pygame.Rect(x0 + 8, y, list_w - 16, lh)
            self._rows.append((rect, ("water", n)))
            if n == self.sel:
                glow = pygame.Surface(rect.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 36))
                screen.blit(glow, rect)
                pygame.draw.rect(screen, (255, 240, 150), rect, 1)
            self._t(screen, pg.name, (x0 + 24, y + 1))
            if ("water", (world.seed, body)) in journal.fresh:
                draw_new(screen, self.small, rect)
            y += lh
        body, pg = waters[self.sel]
        date, r = pg.readings[-1]
        sea = body[0] == "sea"
        life = plankton.life_of(r, sea, zlib.crc32(repr((body, date)).encode()))
        bottom = y0 + page.h - 8
        if sea:
            self._sea(screen, world, body, pg, r, life, px, py, COL_A, bottom)
        else:
            self._fresh(screen, journal, world, body, pg, r, life, px, py, COL_A, bottom)
        self._microscope(screen, date, life, sea, px + COL_A + 20, py, pw - COL_A - 20, bottom)

    def _table(self, screen, cols, rows, x, y):
        lh = self.font.get_linesize()
        for label, dx in cols:
            self._t(screen, label, (x + dx, y), DIM, self.small)
        y += lh
        for vals in rows[:5]:
            for (label, dx), v in zip(cols, vals):
                self._t(screen, v, (x + dx, y), TEXT, self.small)
            y += lh - 3
        if len(rows) > 5:
            self._t(screen, f"...and {len(rows) - 5} older", (x, y), FAINT, self.small)
            y += lh - 3
        return y

    def _facts(self, screen, facts, x, y, w):
        lh = self.font.get_linesize()
        for label, value in facts:
            self._t(screen, label, (x, y), DIM)
            lines = _wrap(self.font, value, w - 112)
            for n, line in enumerate(lines):
                self._t(screen, line, (x + 112, y + n * lh))
            y += lh * max(1, len(lines)) + 2
        return y

    def _chart(self, screen, lines, x, y, w, bottom, n):
        ch = min(90, bottom - 22 - y)
        if n < 2 or ch < 40:
            return
        pygame.draw.rect(screen, FAINT, (x, y, w, ch), 1)
        lx = 0
        for label, color, vals in lines:
            pts = [(x + 4 + (w - 8) * k / (n - 1), y + ch - 4 - (ch - 8) * max(0.0, min(1.0, v))) for k, v in enumerate(vals)]
            pygame.draw.lines(screen, color, False, pts, 2)
            self._t(screen, label, (x + lx, y + ch + 4), color, self.small)
            lx += self.small.size(label)[0] + 14
        note = "every sample, oldest to newest"
        self._t(screen, note, (x + w - self.small.size(note)[0], y + ch + 4), FAINT, self.small)

    def _fresh(self, screen, journal, world, body, pg, r, life, px, py, w, bottom):
        f = world.waters.facts(body)
        lh = self.font.get_linesize()
        self._t(screen, pg.name, (px, py), TEXT, self.title)
        self._t(screen, ("Lake" if pg.kind == "lake" else "River system") + f", {f['size']} tiles of water", (px, py + 34), DIM)
        y = self._para(screen, verdict(r), px, py + 60, w, GOLD) + 6
        cols = [("Sampled", 0), ("Clarity", 110), ("Temp", 175), ("Nutrients", 225), ("Algae", 300), ("Oxygen", 355)]
        rows = []
        for date, rr in reversed(pg.readings):
            wd = words(rr)
            rows.append([_short(date), wd["clarity"], wd["temp"], wd["nutrients"], wd["algae"], wd["oxygen"]])
        y = self._table(screen, cols, rows, px, y) + 8
        plants = sorted(f["plants"].items(), key=lambda kv: -kv[1])
        known = [world.species_list[world.sp_index[k]].name for k, _ in plants if journal.known(k)]
        unknown = sum(1 for k, _ in plants if not journal.known(k))
        names = known[:5] + ([f"{len(known) - 5} more"] if len(known) > 5 else [])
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
        y = self._facts(screen, [("Water plants", grows or "none yet"),
                                 ("Affected by", "; ".join(clues) or "nothing much: it's left alone"),
                                 ("First tested", pg.first_date), ("Samples", str(len(pg.readings)))], px, y, w) + 10
        rs = [rr for _, rr in pg.readings]
        self._chart(screen, [("clarity", (150, 200, 230), [1 - q["mud"] for q in rs]),
                             ("oxygen", (140, 210, 140), [q["oxygen"] for q in rs]),
                             ("algae", (200, 210, 90), [q["algae"] for q in rs])], px, y, w, bottom, len(rs))

    def _sea(self, screen, world, body, pg, r, life, px, py, w, bottom):
        ocean = world.ocean
        k = body[1]
        self._t(screen, f"The sea off {pg.name}", (px, py), TEXT, self.title)
        shore = "Rocky shore" if ocean.rocky[k] > 0.45 else "Sandy shore" if ocean.rocky[k] < 0.15 else "Sand and rock"
        river = any(ocean.stretch_at(int(mx), int(my)) == k for mx, my, _ in ocean.mouths)
        self._t(screen, f"{shore}, a stretch of coast" + (", with a river running out" if river else ""), (px, py + 34), DIM)
        y = self._para(screen, sea_verdict(r, life), px, py + 60, w, GOLD) + 6
        cols = [("Sampled", 0), ("Temp", 80), ("Salt", 125), ("Clarity", 175), ("Nutrients", 228),
                ("O2", 296), ("pH", 334), ("Plankton", 366)]
        rows = []
        for date, rr in reversed(pg.readings):
            wd = sea_words(rr)
            rows.append([_short(date), wd["temp"], wd["salt"], wd["clarity"], wd["nutrients"], wd["oxygen"],
                         wd["ph"], wd["plankton"]])
        y = self._table(screen, cols, rows, px, y) + 8
        along, tidal = current_words(r)
        up = r["upwell"]
        upw = ("strong: cold, rich water rising from the deep" if up > 0.45 else "some" if up > 0.15
               else "none: the deep water stays down")
        tide_to = "" if r["tide_way"] == "slack" else f", toward the {r['tide_to']}"
        y = self._facts(screen, [("Coastal current", along + ("" if r["along"] < 0.05 else
                                                                " (the summer current)" if r["along_to"] in ("south", "south-east", "south-west") else
                                                                " (the winter current)")),
                                 ("Tidal current", tidal + tide_to),
                                 ("Upwelling", upw),
                                 ("Saltiness", f"{r['salt']:.1f} parts per thousand (open ocean: about 33)"),
                                 ("River water", f"{100 * r['plume']:.0f}% fresh water from a river" if r["plume"] > 0.05 else "none"),
                                 ("First tested", pg.first_date), ("Samples", str(len(pg.readings)))], px, y, w) + 10
        rs = [rr for _, rr in pg.readings]
        self._chart(screen, [("warmth", (230, 160, 120), [(q["temp"] - 5) / 13 for q in rs]),
                             ("plankton", (150, 210, 120), [max(q["chl"], q["redtide"]) for q in rs]),
                             ("upwelling", (130, 170, 240), [q["upwell"] for q in rs]),
                             ("salt", (220, 220, 220), [(q["salt"] - 20) / 15 for q in rs])], px, y, w, bottom, len(rs))

    def _microscope(self, screen, date, life, sea, x, y, w, bottom):
        lh = self.small.get_linesize()
        self._t(screen, "Under the microscope", (x, y + 6), GOLD, self.head)
        self._t(screen, f"the latest jar, {_short(date)}", (x, y + 28), DIM, self.small)
        y += 48
        found = sorted(life.items(), key=lambda kv: (not ORGANISMS[kv[0]].plant, ORGANISMS[kv[0]].unit == "L",
                                                     -kv[1]))
        if not found:
            self._para(screen, "Hardly anything living in this jar.", x, y, w, DIM, self.small)
            return
        self.org %= len(found)
        rowh = max(lh, 16)
        for i, (key, n) in enumerate(found):
            o = ORGANISMS[key]
            rect = pygame.Rect(x - 4, y - 1, w + 4, rowh)
            self._rows.append((rect, ("org", i)))
            if i == self.org:
                glow = pygame.Surface(rect.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 30))
                screen.blit(glow, rect)
            icon = self._icons.get(key)
            if icon is None:
                icon = self._icons[key] = _icon(o)
            screen.blit(icon, (x, y))
            color = WARN if (key in plankton.HARMFUL and n >= plankton.HARMFUL[key]) else TEXT
            self._t(screen, o.name, (x + 20, y + 1), color, self.small)
            amount = f"{n:,} /{o.unit}"
            self._t(screen, amount, (x + w - self.small.size(amount)[0], y + 1), DIM, self.small)
            y += rowh
        y += 8
        # The one picked: what it is, and what it tells you.
        o = ORGANISMS[found[self.org][0]]
        self._t(screen, f"{o.name}, {o.common}" if o.common.lower() != o.name.lower() else o.name, (x, y), GOLD, self.small)
        y += lh
        y = self._para(screen, o.about, x, y, w, TEXT, self.small)
        if o.harm:
            y = self._para(screen, o.harm, x, y + 2, w, WARN, self.small)
        y += 8
        if y > bottom - 3 * lh:
            return
        if sea:
            self._t(screen, "Plankton: mostly " + plankton.community(life), (x, y), DIM, self.small)
            y += lh
            bad = plankton.harmful(life)
            if bad:
                self._para(screen, "Toxin-makers in numbers that matter: " + ", ".join(b[0].name for b in bad)
                           + ". Shellfish here aren't safe to eat.", x, y, w, WARN, self.small)
        else:
            score = plankton.biotic_score(life)
            self._t(screen, "Bed animals: " + plankton.score_words(score), (x, y), DIM, self.small)
            y += lh
            self._para(screen, "Mayflies and stoneflies only live in clean water; bloodworms and sludge worms "
                       "put up with almost anything. Which ones are there tells you how the water has "
                       "been for months.", x, y, w, FAINT, self.small)
